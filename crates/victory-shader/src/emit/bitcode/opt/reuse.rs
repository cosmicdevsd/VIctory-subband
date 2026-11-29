//! [`REUSE`](super::REUSE): one instruction for one value, and the walk
//! over the dominator tree that runs the passes of one round.

use std::collections::HashMap;

use super::super::{Attr, Bin, Module, Op, Term, Ty, V};
use super::barriers::BarrierState;
use super::facts::{Facts, Learned};
use super::loads::{PrivateVals, PtrPath, PtrRoot, WriteKind, write_kind};
use super::util::{canonical_cmp, map_operands, resolve};
use super::{BARRIERS, EXT_FOLD, Effect, FACTS, FOLD, LICM, LOADS, MEM_FWD, REUSE, SPEC_LICM};

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    Bin(u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    Gep(Ty, V, Vec<V>),
    Load(V),
}

impl Module {
    /// What kind of instruction `i` is for merging.
    pub(super) fn class(&self, effects: &[Effect], i: u32, deep_gep: bool) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                if deep_gep {
                    let mut cur = *p;
                    for _ in 0..=self.insts.len() {
                        match cur {
                            V::Global(g) if self.globals[g as usize].init.is_some() => {
                                return Effect::Pure;
                            }
                            V::Inst(g) => match &self.insts[g as usize].op {
                                Op::Gep(_, base, _) => cur = *base,
                                _ => break,
                            },
                            _ => break,
                        }
                    }
                    Effect::Reads
                } else {
                    let base = match *p {
                        V::Inst(g) => match &self.insts[g as usize].op {
                            Op::Gep(_, base, _) => *base,
                            _ => *p,
                        },
                        _ => *p,
                    };
                    match base {
                        V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                        _ => Effect::Reads,
                    }
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    fn key(&self, i: u32, ext_fold: bool) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones as written (which NaN an operation of
                // two NaNs gives is the hardware's choice by operand).
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => {
                if ext_fold {
                    let (cp, ca, cb) = canonical_cmp(*p, *a, *b);
                    Key::Cmp(cp, ca, cb)
                } else {
                    Key::Cmp(*p, *a, *b)
                }
            }
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            Op::Call(f, args) => Key::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// [`FOLD`], [`EXT_FOLD`], [`REUSE`], [`FACTS`], [`LOADS`], [`MEM_FWD`]
    /// and [`BARRIERS`]: one walk over the dominator tree. Returns whether
    /// anything changed.
    pub(super) fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let ext_fold = passes & EXT_FOLD != 0;
        let mem_fwd = passes & MEM_FWD != 0;
        let barriers_on = passes & BARRIERS != 0;
        let effects = self.effects();
        let tree = self.dominator_tree();
        let escaped = if mem_fwd || barriers_on {
            self.escaped_globals(&tree.order)
        } else {
            Vec::new()
        };
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & (FOLD | EXT_FOLD) != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known: HashMap<Key, V> = HashMap::new();
        // Base `LOADS` path (when `MEM_FWD` is off): block reads since last store.
        let mut read: HashMap<Key, V> = HashMap::new();
        // `MEM_FWD` alias-aware per-block memory tracking.
        let mut read_mem: HashMap<Key, V> = HashMap::new();
        let mut read_lanes: HashMap<Key, V> = HashMap::new();
        let mut shared_const: HashMap<(u32, Vec<u64>), V> = HashMap::new();
        let mut shared_dyn: HashMap<(u32, V, Ty), V> = HashMap::new();
        let mut unknown_loads: HashMap<V, V> = HashMap::new();
        let mut pending_const_stores: HashMap<(u32, Vec<u64>), usize> = HashMap::new();
        let mut pending_dyn_stores: HashMap<(u32, V, Ty), usize> = HashMap::new();
        let mut exit_private: Vec<Option<PrivateVals>> = if mem_fwd {
            vec![None; self.blocks.len()]
        } else {
            Vec::new()
        };
        let mut facts = Facts::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(usize, Vec<Key>, Learned),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(b, keys, learned) => {
                    for k in keys {
                        known.remove(&k);
                    }
                    for v in learned.bits {
                        facts.bits.remove(&v);
                    }
                    for k in learned.compares {
                        facts.compares.remove(&k);
                    }
                    if mem_fwd {
                        exit_private[b] = None;
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            let mut learned = Learned::default();
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(
                    &repl,
                    resolve(&repl, c),
                    b == t,
                    &mut facts,
                    &mut learned,
                    8,
                    ext_fold,
                );
            }
            let known_bit = |facts: &Facts, v: V| match facts.bits.get(&v) {
                Some(true) => yes,
                Some(false) => no,
                None => v,
            };
            read.clear();
            let mut priv_vals = if mem_fwd {
                read_mem.clear();
                read_lanes.clear();
                shared_const.clear();
                shared_dyn.clear();
                unknown_loads.clear();
                pending_const_stores.clear();
                pending_dyn_stores.clear();
                if let [p] = tree.preds[b][..] {
                    exit_private[p].clone().unwrap_or_default()
                } else {
                    PrivateVals::default()
                }
            } else {
                PrivateVals::default()
            };
            let mut barriers = BarrierState::default();
            let mut dropped_kept = false;
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                let mut joins: HashMap<Vec<(usize, V)>, V> = HashMap::new();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = incoming
                        .iter()
                        .map(|&(v, from)| (from, resolve(&repl, v)))
                        .collect();
                    key.sort();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    let bit = known_bit(&facts, v);
                    changed |= bit != v;
                    bit
                });
                if let Op::Cmp(p, x, y) = self.insts[i as usize].op {
                    let lookup = if ext_fold {
                        canonical_cmp(p, x, y)
                    } else {
                        (p, x, y)
                    };
                    if let Some(&holds) = facts.compares.get(&lookup) {
                        repl[i as usize] = Some(if holds { yes } else { no });
                        changed = true;
                        continue;
                    }
                }
                if passes & (FOLD | EXT_FOLD) != 0
                    && let Some(v) = self.simplify(i, ext_fold, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if ext_fold
                    && passes & FACTS != 0
                    && let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&canonical_cmp(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i, passes & (MEM_FWD | LICM | SPEC_LICM) != 0);
                if passes & REUSE != 0
                    && class == Effect::Pure
                    && let Some(key) = self.key(i, ext_fold)
                {
                    if let Some(&first) = known.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    known.insert(key.clone(), V::Inst(i));
                    added.push(key);
                }
                if !mem_fwd {
                    // Base `LOADS` path (identical to `DEFAULT = 63`): reads of
                    // memory and wave operations reuse the block's earlier one
                    // until any `Effect::Writes`.
                    if passes & LOADS != 0
                        && matches!(class, Effect::Reads | Effect::Lanes)
                        && let Some(key) = self.key(i, ext_fold)
                    {
                        if let Some(&first) = read.get(&key) {
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        read.insert(key, V::Inst(i));
                    }
                    if class == Effect::Writes {
                        read.clear();
                    }
                    if barriers_on {
                        match self.insts[i as usize].op.clone() {
                            Op::Load(_) if class == Effect::Pure => {
                                barriers.on_load(PtrRoot::ConstGlobal(0));
                            }
                            Op::Load(ptr) => {
                                let (root, _) = self.trace_ptr(ptr, &escaped);
                                barriers.on_load(root);
                            }
                            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Phi(_) => {
                                barriers.reset()
                            }
                            Op::Call(f, args) => match class {
                                Effect::Reads | Effect::Lanes => barriers.reset(),
                                Effect::Pure => {
                                    if self.funcs[f as usize].attr != Some(Attr::ReadNone) {
                                        barriers.reset();
                                    }
                                }
                                Effect::Writes => match write_kind(&self.funcs[f as usize]) {
                                    WriteKind::Barrier => {
                                        let mode = if args.len() == 2
                                            && self.int_k(args[0]).is_some_and(|(_, op)| op == 80)
                                        {
                                            self.int_k(args[1]).map(|(_, m)| m)
                                        } else {
                                            None
                                        };
                                        if self.is_void(self.insts[i as usize].ty) {
                                            if barriers.on_barrier(
                                                mode,
                                                &mut kept,
                                                &mut dropped_kept,
                                                &mut changed,
                                            ) {
                                                continue;
                                            }
                                        } else {
                                            barriers.reset();
                                        }
                                    }
                                    WriteKind::OutputOnly => barriers.on_non_lds_sink_store(),
                                    WriteKind::ResourceMemory => {
                                        let name = self.funcs[f as usize]
                                            .name
                                            .strip_prefix("dx.op.")
                                            .unwrap_or(&self.funcs[f as usize].name);
                                        if name.starts_with("atomic") {
                                            barriers.reset();
                                        } else {
                                            barriers.on_non_lds_sink_store();
                                        }
                                    }
                                    WriteKind::All => barriers.reset(),
                                },
                            },
                            _ => {}
                        }
                    }
                } else {
                    match self.insts[i as usize].op.clone() {
                        Op::Load(_) if class == Effect::Pure => {
                            barriers.on_load(PtrRoot::ConstGlobal(0));
                        }
                        Op::Load(ptr) => {
                            let val_ty = self.insts[i as usize].ty;
                            let (root, raw_path) = self.trace_ptr(ptr, &escaped);
                            let path = match raw_path {
                                PtrPath::Const(leaf_ty, cp) if leaf_ty == val_ty => {
                                    PtrPath::Const(leaf_ty, cp)
                                }
                                _ => PtrPath::Dynamic,
                            };
                            match root {
                                PtrRoot::PrivateGlobal(g) => {
                                    let hit = match &path {
                                        PtrPath::Const(_, cp) => {
                                            priv_vals.const_vals.get(&(g, cp.clone())).copied()
                                        }
                                        PtrPath::Dynamic => {
                                            priv_vals.dyn_vals.get(&(g, ptr, val_ty)).copied()
                                        }
                                    };
                                    if let Some(v) = hit {
                                        repl[i as usize] = Some(v);
                                        changed = true;
                                        continue;
                                    }
                                    match path {
                                        PtrPath::Const(_, cp) => {
                                            pending_const_stores
                                                .retain(|(pg, pp), _| !(*pg == g && *pp == cp));
                                            pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                            priv_vals.const_vals.insert((g, cp), V::Inst(i));
                                        }
                                        PtrPath::Dynamic => {
                                            pending_const_stores.retain(|(pg, _), _| *pg != g);
                                            pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                            priv_vals.dyn_vals.insert((g, ptr, val_ty), V::Inst(i));
                                        }
                                    }
                                }
                                PtrRoot::SharedGlobal(g) => {
                                    let hit = match &path {
                                        PtrPath::Const(_, cp) => {
                                            shared_const.get(&(g, cp.clone())).copied()
                                        }
                                        PtrPath::Dynamic => {
                                            shared_dyn.get(&(g, ptr, val_ty)).copied()
                                        }
                                    };
                                    if let Some(v) = hit {
                                        repl[i as usize] = Some(v);
                                        changed = true;
                                        continue;
                                    }
                                    match path {
                                        PtrPath::Const(_, cp) => {
                                            pending_const_stores
                                                .retain(|(pg, pp), _| !(*pg == g && *pp == cp));
                                            pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                            shared_const.insert((g, cp), V::Inst(i));
                                        }
                                        PtrPath::Dynamic => {
                                            pending_const_stores.retain(|(pg, _), _| *pg != g);
                                            pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                            shared_dyn.insert((g, ptr, val_ty), V::Inst(i));
                                        }
                                    }
                                }
                                PtrRoot::Unknown => {
                                    if let Some(&first) = unknown_loads.get(&ptr)
                                        && self.type_of(first) == val_ty
                                    {
                                        repl[i as usize] = Some(first);
                                        changed = true;
                                        continue;
                                    }
                                    unknown_loads.insert(ptr, V::Inst(i));
                                }
                                PtrRoot::ConstGlobal(_) => {}
                            }
                            barriers.on_load(root);
                        }
                        Op::Store(ptr, val) => {
                            let val_ty = self.type_of(val);
                            let (root, raw_path) = self.trace_ptr(ptr, &escaped);
                            let path = match raw_path {
                                PtrPath::Const(leaf_ty, cp) if leaf_ty == val_ty => {
                                    PtrPath::Const(leaf_ty, cp)
                                }
                                _ => PtrPath::Dynamic,
                            };
                            match root {
                                PtrRoot::PrivateGlobal(g) => match path {
                                    PtrPath::Const(_, cp) => {
                                        let slot = (g, cp);
                                        if priv_vals.const_vals.get(&slot) == Some(&val) {
                                            changed = true;
                                            continue;
                                        }
                                        if let Some(prev) = pending_const_stores.remove(&slot) {
                                            kept[prev] = u32::MAX;
                                            dropped_kept = true;
                                            changed = true;
                                        }
                                        priv_vals.dyn_vals.retain(|(pg, _, _), _| *pg != g);
                                        pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                        priv_vals.const_vals.insert(slot.clone(), val);
                                        let pos = kept.len();
                                        kept.push(i);
                                        pending_const_stores.insert(slot, pos);
                                        barriers.reset();
                                        continue;
                                    }
                                    PtrPath::Dynamic => {
                                        let slot = (g, ptr, val_ty);
                                        if priv_vals.dyn_vals.get(&slot) == Some(&val) {
                                            changed = true;
                                            continue;
                                        }
                                        if let Some(prev) = pending_dyn_stores.remove(&slot) {
                                            kept[prev] = u32::MAX;
                                            dropped_kept = true;
                                            changed = true;
                                        }
                                        pending_const_stores.retain(|(pg, _), _| *pg != g);
                                        pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                        priv_vals.const_vals.retain(|(pg, _), _| *pg != g);
                                        priv_vals.dyn_vals.retain(|(pg, _, _), _| *pg != g);
                                        priv_vals.dyn_vals.insert(slot, val);
                                        let pos = kept.len();
                                        kept.push(i);
                                        pending_dyn_stores.insert(slot, pos);
                                        barriers.reset();
                                        continue;
                                    }
                                },
                                PtrRoot::SharedGlobal(g) => match path {
                                    PtrPath::Const(_, cp) => {
                                        let slot = (g, cp);
                                        if let Some(prev) = pending_const_stores.remove(&slot) {
                                            kept[prev] = u32::MAX;
                                            dropped_kept = true;
                                            changed = true;
                                        }
                                        // Never forward space-3 stores to later loads:
                                        // single-wave programs (group <= 32 or native wave64)
                                        // rely on wave-ordered LDS exchange without barriers.
                                        shared_const.remove(&slot);
                                        shared_dyn.retain(|(pg, _, _), _| *pg != g);
                                        pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                        let pos = kept.len();
                                        kept.push(i);
                                        pending_const_stores.insert(slot, pos);
                                        barriers.reset();
                                        continue;
                                    }
                                    PtrPath::Dynamic => {
                                        let slot = (g, ptr, val_ty);
                                        if let Some(prev) = pending_dyn_stores.remove(&slot) {
                                            kept[prev] = u32::MAX;
                                            dropped_kept = true;
                                            changed = true;
                                        }
                                        pending_const_stores.retain(|(pg, _), _| *pg != g);
                                        pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                        shared_const.retain(|(pg, _), _| *pg != g);
                                        shared_dyn.retain(|(pg, _, _), _| *pg != g);
                                        let pos = kept.len();
                                        kept.push(i);
                                        pending_dyn_stores.insert(slot, pos);
                                        barriers.reset();
                                        continue;
                                    }
                                },
                                PtrRoot::Unknown | PtrRoot::ConstGlobal(_) => {
                                    unknown_loads.clear();
                                }
                            }
                            barriers.reset();
                        }
                        Op::AtomicRmw(_, ptr, _) | Op::CmpXchg(ptr, _, _) => {
                            let (root, _) = self.trace_ptr(ptr, &escaped);
                            match root {
                                PtrRoot::PrivateGlobal(g) => {
                                    priv_vals.const_vals.retain(|(pg, _), _| *pg != g);
                                    priv_vals.dyn_vals.retain(|(pg, _, _), _| *pg != g);
                                    pending_const_stores.retain(|(pg, _), _| *pg != g);
                                    pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                }
                                PtrRoot::SharedGlobal(g) => {
                                    shared_const.retain(|(pg, _), _| *pg != g);
                                    shared_dyn.retain(|(pg, _, _), _| *pg != g);
                                    pending_const_stores.retain(|(pg, _), _| *pg != g);
                                    pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                }
                                PtrRoot::Unknown | PtrRoot::ConstGlobal(_) => {
                                    unknown_loads.clear();
                                }
                            }
                            barriers.reset();
                        }
                        Op::Call(f, args) => match class {
                            Effect::Reads => {
                                if let Some(key) = self.key(i, ext_fold) {
                                    if let Some(&first) = read_mem.get(&key) {
                                        repl[i as usize] = Some(first);
                                        changed = true;
                                        continue;
                                    }
                                    read_mem.insert(key, V::Inst(i));
                                }
                                barriers.reset();
                            }
                            Effect::Lanes => {
                                if let Some(key) = self.key(i, ext_fold) {
                                    if let Some(&first) = read_lanes.get(&key) {
                                        repl[i as usize] = Some(first);
                                        changed = true;
                                        continue;
                                    }
                                    read_lanes.insert(key, V::Inst(i));
                                }
                                barriers.reset();
                            }
                            Effect::Writes => match write_kind(&self.funcs[f as usize]) {
                                WriteKind::Barrier => {
                                    let mode = if args.len() == 2
                                        && self.int_k(args[0]).is_some_and(|(_, op)| op == 80)
                                    {
                                        self.int_k(args[1]).map(|(_, m)| m)
                                    } else {
                                        None
                                    };
                                    if barriers_on && self.is_void(self.insts[i as usize].ty) {
                                        if barriers.on_barrier(
                                            mode,
                                            &mut kept,
                                            &mut dropped_kept,
                                            &mut changed,
                                        ) {
                                            continue;
                                        }
                                    } else {
                                        barriers.reset();
                                    }
                                    let touches_lds = mode.is_none_or(|m| m & (1 | 8) != 0);
                                    let touches_uav = mode.is_none_or(|m| m & (1 | 2 | 4) != 0);
                                    if touches_lds {
                                        shared_const.clear();
                                        shared_dyn.clear();
                                        unknown_loads.clear();
                                        pending_const_stores.retain(|(pg, _), _| {
                                            self.globals[*pg as usize].space == 0
                                        });
                                        pending_dyn_stores.retain(|(pg, _, _), _| {
                                            self.globals[*pg as usize].space == 0
                                        });
                                    }
                                    if touches_uav {
                                        read_mem.clear();
                                    }
                                }
                                WriteKind::OutputOnly => barriers.on_non_lds_sink_store(),
                                WriteKind::ResourceMemory => {
                                    read_mem.clear();
                                    let name = self.funcs[f as usize]
                                        .name
                                        .strip_prefix("dx.op.")
                                        .unwrap_or(&self.funcs[f as usize].name);
                                    if name.starts_with("atomic") {
                                        barriers.reset();
                                    } else {
                                        barriers.on_non_lds_sink_store();
                                    }
                                }
                                WriteKind::All => {
                                    let is_discard = self.funcs[f as usize]
                                        .name
                                        .strip_prefix("dx.op.")
                                        .unwrap_or(&self.funcs[f as usize].name)
                                        == "discard";
                                    read_mem.clear();
                                    read_lanes.clear();
                                    shared_const.clear();
                                    shared_dyn.clear();
                                    unknown_loads.clear();
                                    pending_const_stores.clear();
                                    pending_dyn_stores.clear();
                                    if !is_discard {
                                        priv_vals = PrivateVals::default();
                                    }
                                    barriers.reset();
                                }
                            },
                            Effect::Pure => {
                                if self.funcs[f as usize].attr != Some(Attr::ReadNone) {
                                    barriers.reset();
                                }
                            }
                        },
                        Op::Phi(_) => barriers.reset(),
                        _ => {}
                    }
                }
                kept.push(i);
            }
            if barriers_on && matches!(self.blocks[b].term, Some(Term::Ret)) {
                barriers.on_ret(&mut kept, &mut dropped_kept, &mut changed);
            }
            if dropped_kept {
                kept.retain(|&id| id != u32::MAX);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = known_bit(&facts, resolve(&repl, c));
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            if mem_fwd
                && (!priv_vals.const_vals.is_empty() || !priv_vals.dyn_vals.is_empty())
                && tree.children[b].iter().any(|&c| tree.preds[c].len() == 1)
            {
                exit_private[b] = Some(priv_vals);
            }
            steps.push(Step::Leave(b, added, learned));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::super::testkit::{Diamond, Kit, body, diamond, stores};
    use super::super::{FOLD, REUSE};
    use super::*;

    #[test]
    fn a_value_is_reused_below_its_block_and_not_beside_it() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    pure,
                    writes,
                    ..
                },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        // The entry's value again in a branch; a branch's value again in
        // the other branch and in the join (neither is on every path).
        let top = m.call(b, pure, vec![x, y]);
        m.call(b, writes, vec![top, top]);
        let again = m.call(then, pure, vec![x, y]);
        let side = m.bin(then, Bin::Add, y, x);
        m.call(then, writes, vec![again, side]);
        let beside = m.bin(other, Bin::Add, x, y);
        m.call(other, writes, vec![beside, beside]);
        let after = m.bin(join, Bin::Add, x, y);
        m.call(join, writes, vec![after, after]);
        m.optimise(REUSE);
        assert_eq!(stores(&m, then), [[top, side]]);
        assert_eq!(body(&m, then), 2);
        assert_eq!(body(&m, other), 2);
        assert_eq!(body(&m, join), 2);
        m.write();
    }

    #[test]
    fn a_join_of_one_value_and_two_equal_joins() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        let i32t = m.int(32);
        let one = m.phi(join, i32t);
        m.set_phi(one, vec![(x, then), (x, other)]);
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (y, other)]);
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(y, other), (x, then)]);
        m.call(join, writes, vec![one, p]);
        let sum = m.bin(join, Bin::Add, p, q);
        m.call(join, writes, vec![sum, q]);
        m.optimise(FOLD | REUSE);
        assert_eq!(
            m.blocks[join].phis,
            [match p {
                V::Inst(i) => i,
                _ => unreachable!(),
            }]
        );
        let stores = stores(&m, join);
        assert_eq!(stores[0], [x, p]);
        assert_eq!(stores[1][1], p);
        m.write();
    }
}
