//! The `!all` regions of a program and the LDS accesses in each.

use super::addr::AddrCtx;
use super::disjoint::{has_provable_shared_waw, region_disjoint_ranges};
use super::lane_private::region_lane_private;
use super::{Access, Kind, Refusal, lds_write_only_ok};
use crate::gfx10::Fields;
use crate::io::Io;
use crate::ir::{Inst, Program};
use crate::native::ComputeIo;
use crate::resource::Resources;
use crate::structure::{LaneExit, Structured};

/// Computes per-block `(meet_before, meet_before_exit)` barrier placements for LDS regions in a
/// `WaveSize(64)` shader lowered to 32-lane waves, or returns the specific [`Refusal`] reason
/// explaining why a `!all` region kept Wave64.
pub(in crate::emit) fn analyze(
    p: &Program,
    st: &Structured,
    io: &Io,
    res: &Resources,
    cs: ComputeIo,
    all: &[bool],
) -> Result<Vec<(bool, bool)>, Refusal> {
    let n = st.exits.len();
    let succ = |b: usize| -> Vec<usize> {
        match st.exits[b] {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch {
                taken, not_taken, ..
            } => vec![taken, not_taken],
            LaneExit::End | LaneExit::Indirect => Vec::new(),
        }
    };

    let mut region: Vec<usize> = (0..n).collect();
    fn find(region: &mut [usize], mut b: usize) -> usize {
        while region[b] != b {
            region[b] = region[region[b]];
            b = region[b];
        }
        b
    }
    for b in 0..n {
        for t in succ(b) {
            if !all[b] && !all[t] {
                let (x, y) = (find(&mut region, b), find(&mut region, t));
                region[x] = y;
            }
        }
    }

    let mut region_has_cycle = vec![false; n];
    // Detect internal cycles strictly within `!all` blocks (`!all[b] && !all[t]`).
    let mut color = vec![0u8; n];
    for start in 0..n {
        if all[start] || color[start] != 0 {
            continue;
        }
        let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
        color[start] = 1;
        while let Some((u, idx)) = stack.pop() {
            let nexts = succ(u);
            if idx < nexts.len() {
                stack.push((u, idx + 1));
                let t = nexts[idx];
                if !all[t] {
                    if color[t] == 1 {
                        let r = find(&mut region, u);
                        region_has_cycle[r] = true;
                    } else if color[t] == 0 {
                        color[t] = 1;
                        stack.push((t, 0));
                    }
                }
            } else {
                color[u] = 2;
            }
        }
    }

    let ctx = AddrCtx::new(p, st, io, res, cs, all);
    let mut region_accesses: Vec<Vec<Access>> = vec![Vec::new(); n];
    let mut reads = vec![false; n];
    let mut writes = vec![false; n];
    let mut has_plain_read = vec![false; n];
    let mut has_rmw = vec![false; n];
    let mut has_unknown = vec![false; n];
    let mut has_barrier = vec![false; n];

    for (b, block) in p.blocks.iter().enumerate().take(n) {
        if all[b] {
            continue;
        }
        let r = find(&mut region, b);
        for inst in &block.insts {
            if inst.name() == "s_barrier" {
                has_barrier[r] = true;
                continue;
            }
            if !matches!(inst.fields, Fields::Ds { .. }) {
                continue;
            }
            match classify_ds(inst) {
                DsClass::Skip => continue,
                DsClass::Unknown => {
                    has_unknown[r] = true;
                    writes[r] = true;
                    reads[r] = true;
                }
                DsClass::One { kind, off, width } => {
                    record_kind(
                        &mut reads[r],
                        &mut writes[r],
                        &mut has_plain_read[r],
                        &mut has_rmw[r],
                        kind,
                    );
                    let expr = ctx.resolve_ds_addr(inst, b, off, width);
                    let uniform_data =
                        kind != Kind::Write || ctx.is_ds_write_data_uniform(inst, b, 0);
                    region_accesses[r].push(Access {
                        kind,
                        width,
                        expr,
                        uniform_data,
                    });
                }
                DsClass::Two {
                    kind,
                    off0,
                    off1,
                    width,
                } => {
                    record_kind(
                        &mut reads[r],
                        &mut writes[r],
                        &mut has_plain_read[r],
                        &mut has_rmw[r],
                        kind,
                    );
                    let e0 = ctx.resolve_ds_addr(inst, b, off0, width);
                    let e1 = ctx.resolve_ds_addr(inst, b, off1, width);
                    let u0 = kind != Kind::Write || ctx.is_ds_write_data_uniform(inst, b, 0);
                    let u1 = kind != Kind::Write || ctx.is_ds_write_data_uniform(inst, b, 1);
                    region_accesses[r].push(Access {
                        kind,
                        width,
                        expr: e0,
                        uniform_data: u0,
                    });
                    region_accesses[r].push(Access {
                        kind,
                        width,
                        expr: e1,
                        uniform_data: u1,
                    });
                }
            }
        }
    }

    let write_only_ok = lds_write_only_ok();
    for r in 0..n {
        if region[r] != r {
            continue;
        }
        if has_barrier[r] {
            return Err(Refusal::DivergentBarrier);
        }
        if has_unknown[r] {
            return Err(Refusal::UnknownDs);
        }
        if reads[r] && writes[r] {
            // Cyclic `!all` regions lack an in-loop barrier, so Refinement A cannot prevent
            // cross-iteration RAW/WAR/WAW between host halves; only lane-private slots are safe.
            let disjoint_ok = !region_has_cycle[r] && region_disjoint_ranges(&region_accesses[r]);
            let safe = disjoint_ok || region_lane_private(&region_accesses[r], cs.threads);
            if !safe {
                if write_only_ok && !has_plain_read[r] {
                    continue;
                }
                return Err(if has_plain_read[r] {
                    Refusal::ReadWriteOverlap
                } else {
                    Refusal::AtomicWithoutPlainRead
                });
            }
        } else if writes[r] && !has_rmw[r] && !write_only_ok {
            // Without VICTORY_LDS_WRITE_ONLY_OK=1, write-only regions must still
            // prove that writes cannot reorder visibly between the two host halves:
            // unresolved addresses (for example `lds[(tid & 31) * 4] = 1;
            // lds[((tid + 1) & 31) * 4] = 2`) or lane-varying data stored to a
            // shared uniform slot can let the upper half overwrite the lower half
            // out of lockstep order.
            let disjoint_ok = !region_has_cycle[r] && region_disjoint_ranges(&region_accesses[r]);
            let safe = disjoint_ok || region_lane_private(&region_accesses[r], cs.threads);
            if !safe {
                if has_provable_shared_waw(&region_accesses[r]) {
                    return Err(Refusal::WriteWriteOverlap);
                }
                if region_has_cycle[r] {
                    return Err(Refusal::CyclicSharedWrite);
                }
                return Err(Refusal::UnresolvedWrite);
            }
        }
    }

    let mut meet = vec![(false, false); n];
    for b in 0..n {
        for t in succ(b) {
            if all[b] && !all[t] {
                let r = find(&mut region, t);
                meet[b].1 |= reads[r] || writes[r];
            } else if !all[b] && all[t] {
                let r = find(&mut region, b);
                meet[t].0 |= reads[r] || writes[r];
            }
        }
    }
    Ok(meet)
}

#[derive(Debug, Clone, Copy)]
enum DsClass {
    /// Register-only cross-lane shuffle (`ds_swizzle`, `ds_permute`, `ds_bpermute`), no LDS access.
    Skip,
    /// One LDS access at `(addr + off, width)` in bytes.
    One { kind: Kind, off: u64, width: u64 },
    /// Two LDS accesses from `ds_read2*` / `ds_write2*` / `ds_wrxchg2*`.
    Two {
        kind: Kind,
        off0: u64,
        off1: u64,
        width: u64,
    },
    /// Unhandled or non-addressable DS opcode; forces conservative refusal of the region.
    Unknown,
}

fn record_kind(
    reads: &mut bool,
    writes: &mut bool,
    has_plain_read: &mut bool,
    has_rmw: &mut bool,
    kind: Kind,
) {
    match kind {
        Kind::Read => {
            *reads = true;
            *has_plain_read = true;
        }
        Kind::Write => *writes = true,
        Kind::Rmw => {
            *reads = true;
            *writes = true;
            *has_rmw = true;
        }
    }
}

fn classify_ds(inst: &Inst) -> DsClass {
    let Fields::Ds {
        addr,
        offset0,
        offset1,
        gds,
        ..
    } = &inst.fields
    else {
        return DsClass::Skip;
    };
    let name = inst.name();
    if name.starts_with("ds_swizzle") || name.contains("permute") {
        return DsClass::Skip;
    }
    if *gds
        || addr.is_none()
        || matches!(
            name,
            "ds_nop" | "ds_append" | "ds_consume" | "ds_ordered_count"
        )
        || name.starts_with("ds_gws")
        || name.contains("addtid")
        || name.contains("src2")
    {
        return DsClass::Unknown;
    }

    if let Some((kind, width, st64)) = match name {
        "ds_read2_b32" => Some((Kind::Read, 4, false)),
        "ds_read2st64_b32" => Some((Kind::Read, 4, true)),
        "ds_read2_b64" => Some((Kind::Read, 8, false)),
        "ds_read2st64_b64" => Some((Kind::Read, 8, true)),
        "ds_write2_b32" => Some((Kind::Write, 4, false)),
        "ds_write2st64_b32" => Some((Kind::Write, 4, true)),
        "ds_write2_b64" => Some((Kind::Write, 8, false)),
        "ds_write2st64_b64" => Some((Kind::Write, 8, true)),
        "ds_wrxchg2_rtn_b32" => Some((Kind::Rmw, 4, false)),
        "ds_wrxchg2st64_rtn_b32" => Some((Kind::Rmw, 4, true)),
        "ds_wrxchg2_rtn_b64" => Some((Kind::Rmw, 8, false)),
        "ds_wrxchg2st64_rtn_b64" => Some((Kind::Rmw, 8, true)),
        _ => None,
    } {
        let scale = width * if st64 { 64 } else { 1 };
        return DsClass::Two {
            kind,
            off0: u64::from(*offset0) * scale,
            off1: u64::from(*offset1) * scale,
            width,
        };
    }

    let off = u64::from(*offset0) | (u64::from(*offset1) << 8);
    if let Some(width) = match name {
        "ds_read_i8" | "ds_read_u8" | "ds_read_u8_d16" | "ds_read_u8_d16_hi" | "ds_read_i8_d16"
        | "ds_read_i8_d16_hi" => Some(1),
        "ds_read_i16" | "ds_read_u16" | "ds_read_u16_d16" | "ds_read_u16_d16_hi" => Some(2),
        "ds_read_b32" => Some(4),
        "ds_read_b64" => Some(8),
        "ds_read_b96" => Some(12),
        "ds_read_b128" => Some(16),
        _ => None,
    } {
        return DsClass::One {
            kind: Kind::Read,
            off,
            width,
        };
    }

    if let Some(width) = match name {
        "ds_write_b8" | "ds_write_b8_d16_hi" => Some(1),
        "ds_write_b16" | "ds_write_b16_d16_hi" => Some(2),
        "ds_write_b32" => Some(4),
        "ds_write_b64" => Some(8),
        "ds_write_b96" => Some(12),
        "ds_write_b128" => Some(16),
        _ => None,
    } {
        return DsClass::One {
            kind: Kind::Write,
            off,
            width,
        };
    }

    if let Some(rest) = name.strip_prefix("ds_") {
        let stem = rest.replace("_rtn", "");
        let width = match stem.as_str() {
            "add_u32" | "sub_u32" | "rsub_u32" | "inc_u32" | "dec_u32" | "min_i32" | "max_i32"
            | "min_u32" | "max_u32" | "and_b32" | "or_b32" | "xor_b32" | "mskor_b32"
            | "wrxchg_b32" | "cmpst_b32" | "cmpst_f32" | "cmpswap_b32" | "cmpswap_f32"
            | "min_f32" | "max_f32" | "add_f32" | "wrap_b32" => Some(4),
            "add_u64" | "sub_u64" | "rsub_u64" | "inc_u64" | "dec_u64" | "min_i64" | "max_i64"
            | "min_u64" | "max_u64" | "and_b64" | "or_b64" | "xor_b64" | "mskor_b64"
            | "wrxchg_b64" | "cmpst_b64" | "cmpst_f64" | "cmpswap_b64" | "cmpswap_f64"
            | "min_f64" | "max_f64" | "condxchg32_b64" => Some(8),
            _ => None,
        };
        if let Some(width) = width {
            return DsClass::One {
                kind: Kind::Rmw,
                off,
                width,
            };
        }
    }

    DsClass::Unknown
}
