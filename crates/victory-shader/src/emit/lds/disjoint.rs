//! Refinement A: constant byte ranges on one group-uniform base that never
//! overlap, with group-uniform write data.

use super::{Access, Kind};

/// Refinement A: accepts when every access resolves to a constant offset on one shared
/// group-uniform base, with zero RMWs (multi-lane same-address RMWs conflict across halves),
/// zero RAW/WAR overlaps, and zero distinct-write WAW overlaps.
pub(super) fn region_disjoint_ranges(accesses: &[Access]) -> bool {
    let Some(first) = accesses.first().and_then(|a| a.expr.as_ref()) else {
        return false;
    };
    if first.tid != [0, 0, 0] || first.console_lane != 0 {
        return false;
    }
    let shared_uniforms = &first.uniforms;
    let align4 = first.uniform_tz >= 2;

    for a in accesses {
        if a.kind == Kind::Rmw {
            return false;
        }
        // A shared group-uniform write with lane-dependent data races across the
        // two host halves on which lane's value survives, even when no other
        // access overlaps that offset.
        if a.kind == Kind::Write && !a.uniform_data {
            return false;
        }
        let Some(e) = &a.expr else {
            return false;
        };
        if e.tid != [0, 0, 0] || e.console_lane != 0 || &e.uniforms != shared_uniforms {
            return false;
        }
    }

    for (i, a) in accesses.iter().enumerate() {
        for b in accesses.iter().skip(i + 1) {
            if !matches!((a.kind, b.kind), (Kind::Write, _) | (_, Kind::Write)) {
                continue;
            }
            let (Some(ea), Some(eb)) = (&a.expr, &b.expr) else {
                return false;
            };
            if ranges_may_overlap(ea.off, a.width, eb.off, b.width, align4) {
                return false;
            }
        }
    }
    true
}

/// Conservative overlap test for constant offsets relative to a shared uniform base.
/// When `align4` is false, a `>=4`-byte dword-indexed access may share an enclosing dword with
/// a `<4`-byte access up to 3 bytes below `off`.
fn ranges_may_overlap(off_a: u64, w_a: u64, off_b: u64, w_b: u64, align4: bool) -> bool {
    let range_for = |off: u64, w: u64, peer_w: u64| -> (u64, u64) {
        if w >= 4 {
            if align4 {
                let lo = off & !3;
                let hi = ((off + w - 4) & !3) + 4;
                (lo, hi)
            } else if peer_w < 4 {
                (off.saturating_sub(3), off + w)
            } else {
                (off, off + w)
            }
        } else {
            (off, off + w)
        }
    };
    let (a0, a1) = range_for(off_a, w_a, w_b);
    let (b0, b1) = range_for(off_b, w_b, w_a);
    a0 < b1 && b0 < a1
}

/// Checks if a write-only region contains two distinct writes that provably resolve to
/// overlapping byte ranges on a shared group-uniform base.
pub(super) fn has_provable_shared_waw(accesses: &[Access]) -> bool {
    for (i, a) in accesses.iter().enumerate() {
        let Some(ea) = &a.expr else { continue };
        if ea.tid != [0, 0, 0] || ea.console_lane != 0 {
            continue;
        }
        for b in accesses.iter().skip(i + 1) {
            let Some(eb) = &b.expr else { continue };
            if eb.tid != [0, 0, 0] || eb.console_lane != 0 || ea.uniforms != eb.uniforms {
                continue;
            }
            if ranges_may_overlap(ea.off, a.width, eb.off, b.width, ea.uniform_tz >= 2) {
                return true;
            }
        }
    }
    false
}
