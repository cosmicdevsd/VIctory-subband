//! [`BARRIERS`](super::BARRIERS): the state of one block's walk that finds
//! redundant barriers.

use super::loads::PtrRoot;

/// Intra-block `dx.op.barrier` tracking for [`BARRIERS`]: eliminates both
/// immediately adjacent covered barriers and read-after-read barriers between
/// non-escaping LDS (`space == 3`) loads when bounded on the left by a covering
/// group+TGSM barrier (`mode & 9 == 9`) and on the right by either a covering
/// group+TGSM barrier or `Term::Ret` (when `mid_mode` has no UAV fence bits),
/// with no intervening stores, atomics, resource/wave calls, or branches.
#[derive(Default)]
pub(super) struct BarrierState {
    /// Mode of the last barrier when no memory or lane op has run since it.
    adj: Option<u64>,
    rar: RarState,
}

#[derive(Default, Clone, Copy)]
enum RarState {
    #[default]
    None,
    /// Saw `B_anchor(anchor_mode)` with `(anchor_mode & 9) == 9`.
    AfterAnchor {
        anchor_mode: u64,
        saw_lds_load: bool,
    },
    /// Saw `B_anchor -> [>=1 LDS load] -> B_mid(mid_mode)` at `kept[mid_pos]`.
    AfterMid {
        anchor_mode: u64,
        mid_mode: u64,
        mid_pos: usize,
        saw_lds_load: bool,
    },
    /// Saw `B_anchor -> [>=1 LDS load] -> B_mid -> [>=1 LDS load]` where
    /// `(mid_mode & 1) != 0` and `mid_mode` has no UAV fence bits, followed
    /// only by non-atomic UAV or stage-output stores; drops `B_mid` if the
    /// block terminates in `Term::Ret`.
    TailBeforeRet { mid_pos: usize },
}

impl BarrierState {
    pub(super) fn reset(&mut self) {
        self.adj = None;
        self.rar = RarState::None;
    }

    pub(super) fn on_load(&mut self, root: PtrRoot) {
        self.adj = None;
        match root {
            PtrRoot::ConstGlobal(_) | PtrRoot::PrivateGlobal(_) => {}
            PtrRoot::SharedGlobal(_) => match &mut self.rar {
                RarState::AfterAnchor { saw_lds_load, .. }
                | RarState::AfterMid { saw_lds_load, .. } => *saw_lds_load = true,
                RarState::TailBeforeRet { .. } | RarState::None => {}
            },
            PtrRoot::Unknown => self.rar = RarState::None,
        }
    }

    pub(super) fn on_non_lds_sink_store(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterMid {
                mid_mode,
                mid_pos,
                saw_lds_load: true,
                ..
            } if (mid_mode & 1) != 0 && mid_mode & !(1 | 8) == 0 => {
                RarState::TailBeforeRet { mid_pos }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }

    /// Processes a void `dx.op.barrier` call with optional constant `mode`.
    /// Returns `true` if this barrier itself is redundant (adjacent covered)
    /// and should be skipped; marks any dropped earlier read-after-read
    /// barrier in `kept` as `u32::MAX`.
    pub(super) fn on_barrier(
        &mut self,
        mode: Option<u64>,
        kept: &mut [u32],
        dropped_kept: &mut bool,
        changed: &mut bool,
    ) -> bool {
        if let (Some(prev), Some(m)) = (self.adj, mode)
            && (prev & m) == m
        {
            *changed = true;
            return true;
        }
        if let Some(m) = mode {
            let next_pos = kept.len();
            self.rar = match self.rar {
                RarState::AfterAnchor {
                    anchor_mode,
                    saw_lds_load: true,
                } if (m & 9) != 0 && (anchor_mode & m) == m => RarState::AfterMid {
                    anchor_mode,
                    mid_mode: m,
                    mid_pos: next_pos,
                    saw_lds_load: false,
                },
                RarState::AfterMid {
                    anchor_mode,
                    mid_mode,
                    mid_pos,
                    saw_lds_load: true,
                } => {
                    if (m & 9) == 9 && (m & mid_mode) == mid_mode {
                        kept[mid_pos] = u32::MAX;
                        *dropped_kept = true;
                        *changed = true;
                        if (anchor_mode & m) == m {
                            RarState::AfterMid {
                                anchor_mode,
                                mid_mode: m,
                                mid_pos: next_pos,
                                saw_lds_load: false,
                            }
                        } else {
                            RarState::AfterAnchor {
                                anchor_mode: m,
                                saw_lds_load: false,
                            }
                        }
                    } else if (mid_mode & 9) == 9 && (m & 9) != 0 && (mid_mode & m) == m {
                        RarState::AfterMid {
                            anchor_mode: mid_mode,
                            mid_mode: m,
                            mid_pos: next_pos,
                            saw_lds_load: false,
                        }
                    } else if (m & 9) == 9 {
                        RarState::AfterAnchor {
                            anchor_mode: m,
                            saw_lds_load: false,
                        }
                    } else {
                        RarState::None
                    }
                }
                _ if (m & 9) == 9 => RarState::AfterAnchor {
                    anchor_mode: m,
                    saw_lds_load: false,
                },
                _ => RarState::None,
            };
            self.adj = Some(m);
        } else {
            self.reset();
        }
        false
    }

    pub(super) fn on_ret(&self, kept: &mut [u32], dropped_kept: &mut bool, changed: &mut bool) {
        match self.rar {
            RarState::AfterMid {
                mid_mode,
                mid_pos,
                saw_lds_load: true,
                ..
            } if (mid_mode & 1) != 0 && mid_mode & !(1 | 8) == 0 => {
                kept[mid_pos] = u32::MAX;
                *dropped_kept = true;
                *changed = true;
            }
            RarState::TailBeforeRet { mid_pos } => {
                kept[mid_pos] = u32::MAX;
                *dropped_kept = true;
                *changed = true;
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::testkit::kit;
    use super::super::{ALL, BARRIERS, DEFAULT};
    use crate::emit::bitcode::{Attr, Bin, Module, Op, Term, pred};

    #[test]
    fn adjacent_redundant_barrier_elimination_and_negative_controls() {
        let mut k = kit();
        let (i32t, void) = (k.m.int(32), k.m.void());
        let bty = k.m.func_ty(void, vec![i32t, i32t]);
        k.m.ptr(bty);
        let barrier =
            k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
        let arr = k.m.array(4, i32t);
        let lds = k.m.global("lds", arr, 3);
        let (k0, k1, k8, k9, k11, k80) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(8),
            k.m.i32(9),
            k.m.i32(11),
            k.m.i32(80),
        );
        let x = k.m.call(k.b, k.reads, vec![k0, k1]);
        // 1) barrier(11) then pure arithmetic then barrier(9): 11 covers 9 -> drop second.
        k.m.call(k.b, barrier, vec![k80, k11]);
        let pure_sum = k.m.bin(k.b, Bin::Add, x, k1);
        k.m.call(k.b, barrier, vec![k80, k9]);
        // 2) LDS load resets adjacency -> next barrier(9) MUST stay.
        let p0 = k.m.element(k.b, lds, k0);
        let lv = k.m.load(k.b, p0);
        k.m.call(k.b, barrier, vec![k80, k9]);
        // 3) barrier(9) then barrier(11): 9 does NOT cover bit 2 -> keep barrier(11).
        k.m.call(k.b, barrier, vec![k80, k11]);
        // 4) barrier(11) again immediately -> dropped.
        k.m.call(k.b, barrier, vec![k80, k11]);
        // 5) Negative control: fence-only (8) then sync-only (1) does NOT cover (9).
        k.m.store(k.b, p0, pure_sum);
        k.m.call(k.b, barrier, vec![k80, k8]);
        k.m.call(k.b, barrier, vec![k80, k1]);
        k.m.call(k.b, barrier, vec![k80, k9]);
        k.m.call(k.b, k.writes, vec![lv, pure_sum]);
        let next = k.m.new_block();
        k.m.terminate(k.b, Term::Br(next));
        // 6) Barrier in a different block MUST stay even with no ops between.
        k.m.call(next, barrier, vec![k80, k9]);
        k.m.terminate(next, Term::Ret);

        k.m.optimise(BARRIERS);
        let barrier_modes = |b: usize| -> Vec<u64> {
            k.m.blocks[b]
                .body
                .iter()
                .filter_map(|&id| match &k.m.insts[id as usize].op {
                    Op::Call(f, args) if k.m.funcs[*f as usize].name == "dx.op.barrier" => {
                        k.m.int_k(args[1]).map(|(_, m)| m)
                    }
                    _ => None,
                })
                .collect()
        };
        assert_eq!(
            barrier_modes(k.b),
            vec![11, 9, 11, 8, 1, 9],
            "only strictly covered adjacent barriers should drop"
        );
        assert_eq!(
            barrier_modes(next),
            vec![9],
            "cross-block barrier must stay"
        );
        k.m.write();
    }

    #[test]
    fn read_after_read_barrier_coalescing_and_soundness_negatives() {
        let trace_lds_ops = |m: &Module, b: usize| -> String {
            m.blocks[b]
                .body
                .iter()
                .filter_map(|&id| match &m.insts[id as usize].op {
                    Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.barrier" => Some('B'),
                    Op::Load(_) => Some('R'),
                    Op::Store(..) => Some('W'),
                    Op::AtomicRmw(..) | Op::CmpXchg(..) => Some('A'),
                    _ => None,
                })
                .collect()
        };

        // 1) Positive: `write -> read -> read -> overwrite -> read` cuts 5 -> 4 barriers
        //    under `BARRIERS`, `DEFAULT | BARRIERS`, and `ALL` (`BWBRBRBWBR` -> `BWBRRBWBR`).
        for passes in [BARRIERS, DEFAULT | BARRIERS, ALL] {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier =
                k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(8, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k9, k80) = (k.m.i32(0), k.m.i32(1), k.m.i32(9), k.m.i32(80));
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);

            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p0);
            let next_v = k.m.bin(k.b, Bin::Add, r1, k1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, next_v);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r3 = k.m.load(k.b, p1);
            k.m.call(k.b, k.writes, vec![r1, r2]);
            k.m.call(k.b, k.writes, vec![r3, k0]);
            k.m.terminate(k.b, Term::Ret);

            assert_eq!(trace_lds_ops(&k.m, k.b), "BWBRBRBWBR");
            k.m.optimise(passes);
            assert_eq!(
                trace_lds_ops(&k.m, k.b),
                "BWBRRBWBR",
                "middle read-after-read barrier must drop while write barriers stay (passes={passes})"
            );
            k.m.write();
        }

        // 2) Positive: 3 consecutive reads separated by pure ALU, `ReadNone` call,
        //    and non-escaping `PrivateGlobal` load coalesce 5 -> 3 barriers.
        {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier =
                k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(8, i32t);
            let lds = k.m.global("lds", arr, 3);
            let priv_g = k.m.global("priv_g", arr, 0);
            let (k0, k1, k2, k9, k80) =
                (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(9), k.m.i32(80));
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);
            let p2 = k.m.element(k.b, lds, k2);
            let priv0 = k.m.element(k.b, priv_g, k0);
            k.m.store(k.b, priv0, v0);

            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p0);
            let alu = k.m.bin(k.b, Bin::Xor, r1, k2);
            let pure_c = k.m.call(k.b, k.pure, vec![alu, k1]);
            let priv_ld = k.m.load(k.b, priv0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p1);
            let alu2 = k.m.bin(k.b, Bin::Add, pure_c, priv_ld);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r3 = k.m.load(k.b, p2);
            let sum = k.m.bin(k.b, Bin::Add, r2, r3);
            let sum = k.m.bin(k.b, Bin::Add, sum, alu2);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, sum);
            k.m.terminate(k.b, Term::Ret);

            k.m.optimise(BARRIERS);
            assert_eq!(trace_lds_ops(&k.m, k.b), "WBWBRRRRBW");
            k.m.write();
        }

        // 3) Positive: end-of-shader `write -> read -> read -> bufferStore -> Ret`
        //    (no trailing LDS overwrite) drops the middle barrier (`3 -> 2`, `BWBRR`).
        {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier =
                k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(4, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k9, k80) = (k.m.i32(0), k.m.i32(1), k.m.i32(9), k.m.i32(80));
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);

            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p1);
            k.m.call(k.b, k.writes, vec![r1, r2]);
            k.m.terminate(k.b, Term::Ret);

            assert_eq!(trace_lds_ops(&k.m, k.b), "BWBRBR");
            k.m.optimise(BARRIERS);
            assert_eq!(trace_lds_ops(&k.m, k.b), "BWBRR");
            k.m.write();
        }

        // 4) Negative: `write -> read -> write -> read` MUST keep all 4 barriers (`BWBRBWBR`).
        {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier =
                k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(4, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k9, k80) = (k.m.i32(0), k.m.i32(1), k.m.i32(9), k.m.i32(80));
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);

            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, r1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p1);
            k.m.call(k.b, k.writes, vec![r1, r2]);
            k.m.terminate(k.b, Term::Ret);

            k.m.optimise(ALL);
            assert_eq!(trace_lds_ops(&k.m, k.b), "BWBRBWBR");
            k.m.write();
        }

        // 5) Negative: intervening LDS `AtomicRmw`, `CmpXchg`, UAV `atomicBinOp`,
        //    `bufferLoad`, `bufferStore`, or `waveReadLaneFirst` between reads MUST keep barriers.
        for kind in 0..6 {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier =
                k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let fty_i32 = k.m.func_ty(i32t, vec![i32t, i32t]);
            k.m.ptr(fty_i32);
            let uav_atomic = k.m.function(
                "dx.op.atomicBinOp.i32",
                fty_i32,
                Some(Attr::NoUnwind),
                false,
            );
            let wave_op = k.m.function(
                "dx.op.waveReadLaneFirst.i32",
                fty_i32,
                Some(Attr::NoUnwind),
                false,
            );
            let arr = k.m.array(4, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k2, k9, k80) =
                (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(9), k.m.i32(80));
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);
            let p2 = k.m.element(k.b, lds, k2);

            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p1);
            let side = match kind {
                0 => k.m.atomic(k.b, crate::emit::bitcode::Rmw::Add, p2, k1),
                1 => k.m.cmpxchg(k.b, p2, k0, k1),
                2 => k.m.call(k.b, uav_atomic, vec![r1, k1]),
                3 => k.m.call(k.b, k.reads, vec![r1, k2]),
                4 => {
                    k.m.call(k.b, k.writes, vec![r1, k2]);
                    r1
                }
                _ => k.m.call(k.b, wave_op, vec![r1, k0]),
            };
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, side);
            k.m.call(k.b, k.writes, vec![r1, r2]);
            k.m.terminate(k.b, Term::Ret);

            let count_barriers = |m: &Module| -> usize {
                m.blocks[k.b]
                    .body
                    .iter()
                    .filter(|&&id| {
                        matches!(
                            &m.insts[id as usize].op,
                            Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.barrier"
                        )
                    })
                    .count()
            };
            assert_eq!(count_barriers(&k.m), 4);
            k.m.optimise(ALL);
            assert_eq!(
                count_barriers(&k.m),
                4,
                "intervening side-effect/lane op kind={kind} must preserve all 4 barriers"
            );
            k.m.write();
        }

        // 6) Negative: WAR hazard across a branch MUST keep `B2(9)`.
        //    Also verifies cross-block reads (`Br`) and fence-only `barrier(8)` keep barriers.
        {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier =
                k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(4, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k8, k9, k80) =
                (k.m.i32(0), k.m.i32(1), k.m.i32(8), k.m.i32(9), k.m.i32(80));
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let cond = k.m.cmp(k.b, pred::EQ, v0, k1);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);

            // Fence-only mode 8 without thread-group sync bit 1: must keep all three `barrier(8)`.
            k.m.call(k.b, barrier, vec![k80, k8]);
            let f1 = k.m.load(k.b, p0);
            k.m.call(k.b, barrier, vec![k80, k8]);
            let f2 = k.m.load(k.b, p1);
            k.m.call(k.b, barrier, vec![k80, k8]);

            // WAR across branch: B2 protects R1(p0) from the un-barriered store to p0 in `then_blk`.
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p1);
            let (then_blk, exit_blk) = (k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::CondBr(cond, then_blk, exit_blk));

            let sum = k.m.bin(then_blk, Bin::Add, r1, r2);
            k.m.store(then_blk, p0, sum);
            k.m.terminate(then_blk, Term::Br(exit_blk));

            let out_f = k.m.bin(exit_blk, Bin::Add, f1, f2);
            k.m.call(exit_blk, k.writes, vec![out_f, r2]);
            k.m.terminate(exit_blk, Term::Ret);

            k.m.optimise(ALL);
            assert_eq!(
                trace_lds_ops(&k.m, k.b),
                "BRBRBWBRBR",
                "fence-only barriers and branch-exiting WAR barrier must stay intact"
            );
            k.m.write();
        }
    }
}
