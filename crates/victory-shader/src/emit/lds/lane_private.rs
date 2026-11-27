//! Refinement B: writes and atomics at per-thread slots no other lane
//! touches.

use super::addr::MAX_OFFSET;
use super::{Access, Kind, ResolvedAddr};
use crate::ir::Value;

/// Refinement B: accepts when every access in the region resolves cleanly and every writing/RMW
/// cluster proves exclusive per-thread slots whose cross-cluster footprints do not alias.
pub(super) fn region_lane_private(accesses: &[Access], threads: [u32; 3]) -> bool {
    if accesses.is_empty() || threads.contains(&0) {
        return false;
    }
    let nx = u64::from(threads[0]);
    let ny = u64::from(threads[1]);
    let nz = u64::from(threads[2]);
    let Some(group) = nx.checked_mul(ny).and_then(|v| v.checked_mul(nz)) else {
        return false;
    };
    if group == 0 {
        return false;
    }

    #[derive(Clone, PartialEq, Eq)]
    struct ClusterKey {
        uniforms: Vec<(Value, u32)>,
        tid: [u64; 3],
        console_lane: u64,
    }

    struct Cluster<'a> {
        key: ClusterKey,
        uniform_tz: u32,
        items: Vec<(&'a Access, &'a ResolvedAddr)>,
    }

    let mut clusters: Vec<Cluster<'_>> = Vec::new();
    for a in accesses {
        let Some(e) = &a.expr else {
            return false;
        };
        let mut tid = e.tid;
        let mut cl = e.console_lane;
        // On 1D groups up to 64 threads, console_lane equals ThreadIdInGroup(0).
        if ny == 1 && nz == 1 && group <= 64 && cl != 0 {
            let Some(sum) = tid[0].checked_add(cl) else {
                return false;
            };
            tid[0] = sum;
            cl = 0;
        }
        let key = ClusterKey {
            uniforms: e.uniforms.clone(),
            tid,
            console_lane: cl,
        };
        if let Some(c) = clusters.iter_mut().find(|c| c.key == key) {
            c.items.push((a, e));
        } else {
            clusters.push(Cluster {
                key,
                uniform_tz: e.uniform_tz,
                items: vec![(a, e)],
            });
        }
    }

    struct Footprint {
        uniforms: Vec<(Value, u32)>,
        uniform_tz: u32,
        has_write: bool,
        min_lo: u64,
        max_hi: u64,
        max_width: u64,
    }

    let mut footprints = Vec::with_capacity(clusters.len());
    for c in &clusters {
        let cluster_has_write = c.items.iter().any(|(a, _)| a.kind != Kind::Read);
        let max_width = c.items.iter().map(|(a, _)| a.width).max().unwrap_or(0);
        let need_align4 = max_width >= 4;
        let need_align2 = !need_align4 && c.items.iter().any(|(a, _)| a.width == 2);

        if need_align4 && c.uniform_tz < 2 {
            return false;
        }
        if need_align2 && c.uniform_tz < 1 {
            return false;
        }

        let unit_disp = if c.key.tid == [0, 0, 0] && c.key.console_lane == 0 {
            if cluster_has_write {
                return false;
            }
            0
        } else {
            let Some(d) = injective_lane_disp(
                c.key.tid,
                c.key.console_lane,
                [nx, ny, nz],
                group,
                1,
                need_align4,
                need_align2,
            ) else {
                return false;
            };
            d
        };

        let mut spans: Vec<(u64, u64, bool, u64)> = Vec::with_capacity(c.items.len());
        for (a, e) in &c.items {
            let (lo, hi) = if need_align4 {
                if a.width >= 4 && (!e.off.is_multiple_of(4) || !a.width.is_multiple_of(4)) {
                    return false;
                }
                (e.off & !3, (e.off + a.width).next_multiple_of(4))
            } else if need_align2 {
                if a.width == 2 && !e.off.is_multiple_of(2) {
                    return false;
                }
                (e.off & !1, (e.off + a.width).next_multiple_of(2))
            } else {
                (e.off, e.off + a.width)
            };
            spans.push((lo, hi, a.kind != Kind::Read, a.width));
        }
        spans.sort_unstable_by_key(|&(lo, hi, _, _)| (lo, hi));

        // Split non-overlapping sub-arrays that share the same `(base, tid_stride)` when a
        // subsequent offset begins at or past the end of the prior array's full group footprint.
        let mut sub_start = 0usize;
        while sub_start < spans.len() {
            let min_slot = spans[sub_start].0;
            let mut max_slot = spans[sub_start].1;
            let mut sub_write = spans[sub_start].2;
            let mut sub_max_w = spans[sub_start].3;
            let mut sub_end = sub_start + 1;
            while sub_end < spans.len() {
                let (lo, hi, is_w, w) = spans[sub_end];
                let Some(reach) = unit_disp.checked_add(max_slot) else {
                    return false;
                };
                if lo >= reach {
                    break;
                }
                max_slot = max_slot.max(hi);
                sub_write |= is_w;
                sub_max_w = sub_max_w.max(w);
                sub_end += 1;
            }

            let slot_span = max_slot.saturating_sub(min_slot);
            if slot_span == 0 {
                return false;
            }
            if (sub_write || !(c.key.tid == [0, 0, 0] && c.key.console_lane == 0))
                && injective_lane_disp(
                    c.key.tid,
                    c.key.console_lane,
                    [nx, ny, nz],
                    group,
                    slot_span,
                    need_align4,
                    need_align2,
                )
                .is_none()
            {
                return false;
            }
            let Some(max_hi) = unit_disp.checked_add(max_slot) else {
                return false;
            };
            if max_hi > MAX_OFFSET {
                return false;
            }
            footprints.push(Footprint {
                uniforms: c.key.uniforms.clone(),
                uniform_tz: c.uniform_tz,
                has_write: sub_write,
                min_lo: min_slot,
                max_hi,
                max_width: sub_max_w,
            });
            sub_start = sub_end;
        }
    }

    for (i, a) in footprints.iter().enumerate() {
        for b in footprints.iter().skip(i + 1) {
            if !a.has_write && !b.has_write {
                continue;
            }
            if a.uniforms != b.uniforms {
                return false;
            }
            // Compare the already-computed half-open footprint intervals `[min_lo, max_hi)`
            // directly: `ranges_may_overlap` expects single-instruction widths and truncates
            // non-4-multiple aggregate widths (e.g. `n = 33`) down to a multiple of 4 on the
            // aligned path.
            let align4 = a.uniform_tz >= 2 && b.uniform_tz >= 2;
            if (a.min_lo < b.max_hi && b.min_lo < a.max_hi)
                || ((a.max_width >= 4 || b.max_width >= 4) && !align4)
            {
                return false;
            }
        }
    }
    true
}

/// Verifies that `(tid[0..3], console_lane)` maps every thread in `threads` injectively with
/// spacing at least `slot_span` and required byte alignment, returning the maximum byte
/// displacement across all threads in the workgroup.
fn injective_lane_disp(
    tid: [u64; 3],
    console_lane: u64,
    threads: [u64; 3],
    group: u64,
    slot_span: u64,
    need_align4: bool,
    need_align2: bool,
) -> Option<u64> {
    let check_align = |stride: u64| -> bool {
        (!need_align4 || stride.is_multiple_of(4)) && (!need_align2 || stride.is_multiple_of(2))
    };

    if console_lane != 0 {
        if group > 64 || tid != [0, 0, 0] || !check_align(console_lane) || slot_span > console_lane
        {
            return None;
        }
        return (group - 1).checked_mul(console_lane);
    }

    let mut axes: Vec<(u64, u64)> = Vec::new();
    for d in 0..3 {
        if threads[d] > 1 {
            if tid[d] == 0 || !check_align(tid[d]) {
                return None;
            }
            axes.push((tid[d], threads[d]));
        }
    }
    if axes.is_empty() {
        return None;
    }
    axes.sort_unstable_by_key(|&(c, _)| c);

    let mut running_disp = 0u64;
    for &(stride, count) in &axes {
        let min_next = running_disp.checked_add(slot_span)?;
        if stride < min_next {
            return None;
        }
        running_disp = running_disp.checked_add((count - 1).checked_mul(stride)?)?;
    }
    Some(running_disp)
}
