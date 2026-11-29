//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`EXT_FOLD`]: opt-in extended algebraic, bitwise, shift, power-of-two
//!   strength reduction, comparison/select folds, and canonical comparison
//!   reuse and branch facts.
//! - [`MEM_FWD`]: opt-in alias-aware forwarding and overwritten-store
//!   elimination for non-escaping private globals, plus non-aliasing shared
//!   (LDS) load reuse without store-to-load forwarding across lanes.
//! - [`LICM`]: opt-in pure loop-invariant code motion hoisting non-trapping
//!   invariants out of guaranteed loop blocks (plus in-bounds constant-table
//!   loads) to dominating preheaders.
//! - [`BARRIERS`]: opt-in adjacent covered and bounded read-after-read
//!   `dx.op.barrier` elimination within a block.
//! - [`SPEC_LICM`]: opt-in speculative hoisting of non-trapping ALU and pure
//!   math intrinsics out of conditional (non-guaranteed) loop blocks, kept
//!   separate from [`LICM`] because hoisting out of cold branches can raise
//!   register pressure and lower occupancy.
//!
//! Which passes run is `emit::shader_opt()` (`VICTORY_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

mod barriers;
mod dead;
mod facts;
mod fold;
mod licm;
mod loads;
mod reuse;
mod util;

#[cfg(test)]
mod interp_tests;
#[cfg(test)]
mod testkit;

#[cfg(all(test, windows))]
mod hw_tests;

use super::{Attr, Const, Func, Module, Op, Ty, TypeDef, V, for_each_operand, successors};

pub(super) use util::map_operands;

/// Dead-code elimination.
pub const DEAD: u32 = 1;

/// Constants folded, identities removed.
pub const FOLD: u32 = 2;

/// One instruction for one value.
pub const REUSE: u32 = 4;

/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;

/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;

/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;

/// Not a pass over the module either: the lowering reads the dwords of one
/// console load (`s_buffer_load_dwordx2` to `x16` from an SRV, a
/// `global_load_dwordx2` to `x4`) by one call for every four of them, not
/// by a call each (`lower.rs`, `raw_dwords`). The same bytes are read.
/// From fxceless/victory-fork c36971b2. On an RX 7900 XTX it is worth nothing:
/// the yard's frame replayed turn by turn, dispatches and draws 18.47 -> 18.45
/// ms (12 loops) and 18.23 -> 18.16 (5 loops): the driver joins the loads.
pub const WIDE: u32 = 64;

/// Opt-in extended algebraic, bitwise, shift, compare/select folds, and
/// canonical comparison reuse and branch facts.
pub const EXT_FOLD: u32 = 128;

/// Opt-in alias-aware private-global forwarding, shared-memory load reuse,
/// and overwritten-store elimination.
pub const MEM_FWD: u32 = 256;

/// Opt-in pure loop-invariant code motion.
pub const LICM: u32 = 512;

/// Opt-in adjacent and read-after-read redundant barrier elimination.
pub const BARRIERS: u32 = 1024;

/// Opt-in speculative loop-invariant hoisting of non-trapping ALU and pure
/// math intrinsics out of conditional (non-guaranteed) loop blocks.
///
/// Hoisting out of a branch inside a loop runs the expression once per loop
/// entry even when the branch is not taken and keeps its result live across
/// the whole loop, which adds register pressure and can hurt occupancy on
/// register-limited GPUs. Kept separate from [`LICM`] so both can be measured
/// independently.
pub const SPEC_LICM: u32 = 2048;

/// The passes over the module.
pub const MODULE: u32 =
    DEAD | FOLD | REUSE | FACTS | LOADS | EXT_FOLD | MEM_FWD | LICM | BARRIERS | SPEC_LICM;

/// Every pass.
pub const ALL: u32 = MODULE | FIRST | WIDE;

/// The passes that run when nothing says which: the original default passes
/// (`63`), keeping default output bit-identical unless opt-in bits are set.
pub const DEFAULT: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIRST;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A rasterizer ordered view.
    pub rovs: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        if passes
            & (FOLD | REUSE | FACTS | LOADS | EXT_FOLD | MEM_FWD | LICM | BARRIERS | SPEC_LICM)
            != 0
        {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), a branch
            // that goes one way leaves blocks with one way in, and LICM
            // exposes hoisted pure values to REUSE/FOLD outside the loop.
            for _ in 0..4 {
                let mut changed = false;
                if passes & (FOLD | REUSE | FACTS | LOADS | EXT_FOLD | MEM_FWD | BARRIERS) != 0 {
                    changed |= self.merge(passes);
                }
                if passes & (FOLD | EXT_FOLD) != 0 {
                    changed |= self.prune();
                }
                if passes & (LICM | SPEC_LICM) != 0 {
                    changed |= self.licm(passes & LICM != 0, passes & SPEC_LICM != 0);
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                for_each_operand(&inst.op, |v| u.int64 |= wide(self.type_of(v)));
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("wave") || name.starts_with("quad") {
                    u.wave_ops = true;
                } else if name == "createHandleFromHeap" {
                    match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    }
                } else if name == "annotateHandle" {
                    u.rovs |= annotation(V::Inst(i)).is_some_and(|(kind, _)| kind & 0x2000 != 0);
                } else if name.starts_with("atomic") && name.ends_with(".i64") {
                    u.atomic64 = true;
                } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                    u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                        |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                    );
                }
            }
        }
        u
    }
}

#[cfg(test)]
mod tests {
    use super::testkit::kit;
    use super::*;
    use crate::emit::bitcode::{Bin, Op, Term, V, pred};

    #[test]
    fn default_63_leaves_all_opt_in_passes_off() {
        assert_eq!(DEFAULT, 63);
        let opt_all = ALL & !WIDE;
        assert_eq!(opt_all, 4031);

        // Single module combining triggers for EXT_FOLD, MEM_FWD, LICM, BARRIERS, and SPEC_LICM:
        // `DEFAULT = 63` must leave all four untouched while `ALL & !WIDE` (1983)
        // triggers all four.
        let build = || {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier =
                k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(4, i32t);
            let priv_g = k.m.global("p_g", arr, 0);
            let lds = k.m.global("s_g", arr, 3);
            let (k0, k1, k4, k8, k9, k80) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(4),
                k.m.i32(8),
                k.m.i32(9),
                k.m.i32(80),
            );
            let x = k.m.call(k.b, k.reads, vec![k0, k1]);
            // EXT_FOLD trigger: `mul x, 8` -> `shl x, 3`.
            let mul8 = k.m.bin(k.b, Bin::Mul, x, k8);
            // MEM_FWD trigger: private store -> barrier -> private load (forwarded only under MEM_FWD).
            let p0 = k.m.element(k.b, priv_g, k0);
            k.m.store(k.b, p0, mul8);
            // BARRIERS trigger: duplicate adjacent `barrier(9)` calls.
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let p0_after_bar = k.m.load(k.b, p0);
            let lds0 = k.m.element(k.b, lds, k0);
            k.m.store(k.b, lds0, p0_after_bar);
            // LICM trigger: pure invariant `x + 4` inside loop header, plus
            // SPEC_LICM trigger: pure invariant `x ^ 4` inside a conditional
            // loop block.
            let (head, guarded, latch, exit) = (
                k.m.new_block(),
                k.m.new_block(),
                k.m.new_block(),
                k.m.new_block(),
            );
            k.m.terminate(k.b, Term::Br(head));
            let idx = k.m.phi(head, i32t);
            let inv = k.m.bin(head, Bin::Add, x, k4);
            let cond = k.m.cmp(head, pred::NE, x, k0);
            k.m.terminate(head, Term::CondBr(cond, guarded, latch));
            let spec_inv = k.m.bin(guarded, Bin::Xor, x, k4);
            let sum = k.m.bin(guarded, Bin::Add, inv, spec_inv);
            let sum = k.m.bin(guarded, Bin::Add, sum, idx);
            k.m.call(guarded, k.writes, vec![p0_after_bar, sum]);
            k.m.terminate(guarded, Term::Br(latch));
            let next = k.m.bin(latch, Bin::Add, idx, k1);
            let more = k.m.cmp(latch, pred::IULT, next, k4);
            k.m.terminate(latch, Term::CondBr(more, head, exit));
            k.m.set_phi(idx, vec![(k0, k.b), (next, latch)]);
            k.m.terminate(exit, Term::Ret);
            (k.m, k.b, head, guarded, mul8, p0_after_bar, inv, spec_inv)
        };

        let inst_id = |v: V| match v {
            V::Inst(id) => id,
            other => panic!("expected V::Inst, got {other:?}"),
        };
        let count_barriers = |m: &Module, b: usize| {
            m.blocks[b]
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

        let (mut m_def, entry, head, guarded, mul8, p0_ld, inv, spec_inv) = build();
        m_def.optimise(DEFAULT);
        assert!(
            matches!(
                m_def.insts[inst_id(mul8) as usize].op,
                Op::Bin(Bin::Mul, ..)
            ),
            "DEFAULT=63 must leave EXT_FOLD off"
        );
        assert!(
            m_def.blocks[entry].body.contains(&inst_id(p0_ld)),
            "DEFAULT=63 must leave MEM_FWD off"
        );
        assert!(
            m_def.blocks[head].body.contains(&inst_id(inv)),
            "DEFAULT=63 must leave LICM off"
        );
        assert!(
            m_def.blocks[guarded].body.contains(&inst_id(spec_inv)),
            "DEFAULT=63 must leave SPEC_LICM off"
        );
        assert_eq!(
            count_barriers(&m_def, entry),
            2,
            "DEFAULT=63 must leave BARRIERS off"
        );

        let (mut m_all, entry, head, guarded, mul8, p0_ld, inv, spec_inv) = build();
        m_all.optimise(opt_all);
        assert!(
            matches!(
                m_all.insts[inst_id(mul8) as usize].op,
                Op::Bin(Bin::Shl, ..)
            ),
            "ALL&!WIDE must enable EXT_FOLD"
        );
        assert!(
            !m_all.blocks[entry].body.contains(&inst_id(p0_ld)),
            "ALL&!WIDE must enable MEM_FWD"
        );
        assert!(
            m_all.blocks[entry].body.contains(&inst_id(inv))
                && !m_all.blocks[head].body.contains(&inst_id(inv)),
            "ALL&!WIDE must enable LICM"
        );
        assert!(
            m_all.blocks[entry].body.contains(&inst_id(spec_inv))
                && !m_all.blocks[guarded].body.contains(&inst_id(spec_inv)),
            "ALL&!WIDE must enable SPEC_LICM"
        );
        assert_eq!(
            count_barriers(&m_all, entry),
            1,
            "ALL&!WIDE must enable BARRIERS"
        );
    }
}
