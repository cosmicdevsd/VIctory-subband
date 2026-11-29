//! Symbolic evaluation of LDS addresses (`AddrCtx`, `eval_val`).

use std::collections::{HashMap, HashSet};

use super::ResolvedAddr;
use super::sym::{
    console_lane_sym, has_valu_modifiers, sym_add, sym_and, sym_mul, sym_mul24, sym_or, sym_shl,
    uniform_unit,
};
use super::uniform::{compute_uniform_cfg, is_group_uniform_val, uniform_result_tz};
use crate::gfx10::{Fields, NULL, Operand};
use crate::io::{Input, Io};
use crate::ir::{Inst, PARKED, Program, Reg, Value, idoms, reverse_postorder};
use crate::native::ComputeIo;
use crate::resource::{Address, Resources, inline};
use crate::structure::Structured;

/// Upper bound (1 MiB) on symbolic byte offsets and per-group lane footprints so 32-bit
/// address addition cannot wrap modulo 2^32.
pub(super) const MAX_OFFSET: u64 = 1 << 20;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct AddrExpr {
    pub(super) offset: u64,
    pub(super) uniforms: Vec<(Value, u32)>,
    pub(super) uniform_tz: u32,
    pub(super) tid: [u64; 3],
    pub(super) console_lane: u64,
    pub(super) known_zero: u32,
    pub(super) max_val: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum SymVal {
    Const(u32),
    Linear(AddrExpr),
    /// `v_mbcnt_lo_u32_b32(-1, 0)` holds `min(lane, 32)`; requires pairing with `hi(-1, lo)`.
    MbcntLoZero,
    /// `v_mbcnt_hi_u32_b32(-1, 0)` holds `lane.saturating_sub(32)`; pairs with `lo(-1, hi)`.
    MbcntHiZero,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum InputKind {
    Tid(usize),
    GroupUniform,
    NonUniform,
}

pub(super) struct AddrCtx<'a> {
    p: &'a Program,
    st: &'a Structured,
    all: &'a [bool],
    cs: ComputeIo,
    idom: Vec<usize>,
    uniform_cfg: Vec<bool>,
    def_inst: HashMap<Value, (usize, usize)>,
    def_phi: HashMap<Value, (usize, usize)>,
    waterfall_loads: HashSet<(usize, usize)>,
    scalar: HashMap<(usize, usize), Address>,
    writes_memory: bool,
    reg_inputs: HashMap<Value, InputKind>,
    /// Per-SSA-value memo table for `eval_val`, keeping shared DAGs (`x = x + x`) linear.
    eval_memo: std::cell::RefCell<HashMap<Value, Option<SymVal>>>,
}

impl<'a> AddrCtx<'a> {
    pub(super) fn new(
        p: &'a Program,
        st: &'a Structured,
        io: &'a Io,
        res: &'a Resources,
        cs: ComputeIo,
        all: &'a [bool],
    ) -> Self {
        let n = p.blocks.len();
        let order = reverse_postorder(&p.blocks);
        let mut rpo_index = vec![usize::MAX; n];
        for (idx, &b) in order.iter().enumerate() {
            rpo_index[b] = idx;
        }
        let idom = idoms(&p.blocks, &order, &rpo_index);

        let mut def_inst = HashMap::new();
        let mut def_phi = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (pi, phi) in block.phis.iter().enumerate() {
                def_phi.insert(phi.value, (b, pi));
            }
            for (ii, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    def_inst.insert(v, (b, ii));
                }
            }
        }

        let writes_memory = p.blocks.iter().flat_map(|b| &b.insts).any(|inst| {
            let n = inst.name();
            match inst.fields {
                Fields::Buffer { .. } | Fields::Image { .. } => {
                    n.contains("store") || n.contains("atomic")
                }
                Fields::Flat { .. } => !n.starts_with("global_load_"),
                Fields::Smem { .. } => n.contains("store") || n.contains("atomic"),
                _ => false,
            }
        });

        let io_map: HashMap<Value, Input> = io.inputs.iter().copied().collect();
        let user_sgprs = cs.user_sgprs();
        let mut reg_inputs = HashMap::new();
        for &(reg, val) in &p.inputs {
            let kind = match io_map.get(&val).copied() {
                Some(Input::ThreadIdInGroup(c)) if c < 3 => InputKind::Tid(usize::from(c)),
                Some(Input::GroupId(_)) => InputKind::GroupUniform,
                Some(_) => InputKind::NonUniform,
                None => match reg {
                    Reg::S(c) if c < user_sgprs => InputKind::GroupUniform,
                    _ => InputKind::NonUniform,
                },
            };
            reg_inputs.insert(val, kind);
        }

        let waterfall_loads: HashSet<(usize, usize)> =
            res.waterfall.loads.iter().copied().collect();
        let scalar: HashMap<(usize, usize), Address> = res.scalar.iter().copied().collect();
        let uniform_cfg = compute_uniform_cfg(
            p,
            st,
            all,
            &def_inst,
            &reg_inputs,
            &waterfall_loads,
            &scalar,
            writes_memory,
        );

        Self {
            p,
            st,
            all,
            cs,
            idom,
            uniform_cfg,
            def_inst,
            def_phi,
            waterfall_loads,
            scalar,
            writes_memory,
            reg_inputs,
            eval_memo: std::cell::RefCell::new(HashMap::new()),
        }
    }

    fn dominates(&self, a: usize, mut b: usize) -> bool {
        if self.idom.get(b).copied().unwrap_or(usize::MAX) == usize::MAX {
            return false;
        }
        loop {
            if a == b {
                return true;
            }
            let d = self.idom.get(b).copied().unwrap_or(usize::MAX);
            if d == b || d == usize::MAX {
                return false;
            }
            b = d;
        }
    }

    pub(super) fn resolve_ds_addr(
        &self,
        inst: &Inst,
        use_block: usize,
        ds_off: u64,
        width: u64,
    ) -> Option<ResolvedAddr> {
        let Fields::Ds { addr: Some(op), .. } = &inst.fields else {
            return None;
        };
        let mut visiting = HashSet::new();
        let mut hit_cycle = false;
        let sym = self.eval_operand(inst, op, use_block, &mut visiting, &mut hit_cycle)?;
        match sym {
            SymVal::Const(c) => {
                let off = u64::from(c).checked_add(ds_off)?;
                if off.checked_add(width)? > MAX_OFFSET {
                    return None;
                }
                Some(ResolvedAddr {
                    uniforms: Vec::new(),
                    uniform_tz: 32,
                    tid: [0; 3],
                    console_lane: 0,
                    off,
                })
            }
            SymVal::Linear(e) => {
                let off = e.offset.checked_add(ds_off)?;
                if off.checked_add(width)? > MAX_OFFSET {
                    return None;
                }
                Some(ResolvedAddr {
                    uniforms: e.uniforms,
                    uniform_tz: e.uniform_tz,
                    tid: e.tid,
                    console_lane: e.console_lane,
                    off,
                })
            }
            SymVal::MbcntLoZero | SymVal::MbcntHiZero => None,
        }
    }

    /// Whether every dword of `ds_write*`'s `data[data_idx]` operand evaluates
    /// to a group-uniform value (so every active lane writes identical bits).
    pub(super) fn is_ds_write_data_uniform(
        &self,
        inst: &Inst,
        use_block: usize,
        data_idx: usize,
    ) -> bool {
        let Fields::Ds { data, .. } = &inst.fields else {
            return false;
        };
        let Some(&op) = data.get(data_idx) else {
            return false;
        };
        let Operand::Vector { reg, dwords } = op else {
            return false;
        };
        (0..dwords).all(|k| {
            let Some(rv) = inst.read(Reg::V(reg + k)) else {
                return false;
            };
            let mut visiting = HashSet::new();
            let mut hit_cycle = false;
            if let Some(sym) = self.eval_val(rv, use_block, &mut visiting, &mut hit_cycle) {
                match sym {
                    SymVal::Const(_) => return true,
                    SymVal::Linear(e) if e.tid == [0, 0, 0] && e.console_lane == 0 => {
                        return true;
                    }
                    _ => {}
                }
            }
            let mut seen = HashSet::new();
            is_group_uniform_val(
                self.p,
                self.st,
                self.all,
                &self.uniform_cfg,
                &self.def_inst,
                &self.def_phi,
                &self.waterfall_loads,
                &self.scalar,
                self.writes_memory,
                &self.reg_inputs,
                rv,
                &mut seen,
            )
        })
    }

    fn eval_operand(
        &self,
        inst: &Inst,
        op: &Operand,
        use_block: usize,
        visiting: &mut HashSet<Value>,
        hit_cycle: &mut bool,
    ) -> Option<SymVal> {
        match *op {
            Operand::Const(c) => inline(c).map(SymVal::Const),
            Operand::Literal(x) => Some(SymVal::Const(x)),
            Operand::Scalar { code, .. } if code == NULL => Some(SymVal::Const(0)),
            Operand::Scalar { code, dwords: 1 } if !(106..PARKED).contains(&code) => {
                let v = inst.read(Reg::S(code))?;
                self.eval_val(v, use_block, visiting, hit_cycle)
            }
            Operand::Vector { reg, dwords: 1 } => {
                let v = inst.read(Reg::V(reg))?;
                self.eval_val(v, use_block, visiting, hit_cycle)
            }
            _ => None,
        }
    }

    fn eval_val(
        &self,
        v: Value,
        use_block: usize,
        visiting: &mut HashSet<Value>,
        hit_cycle: &mut bool,
    ) -> Option<SymVal> {
        if let Some(&kind) = self.reg_inputs.get(&v) {
            return match kind {
                InputKind::Tid(c) => Some(self.tid_sym(c)),
                InputKind::GroupUniform => Some(SymVal::Linear(uniform_unit(v, 0))),
                InputKind::NonUniform => None,
            };
        }

        if let Some(&(def_b, pi)) = self.def_phi.get(&v) {
            if !self.uniform_block(def_b) || !self.dominates(def_b, use_block) {
                return None;
            }
            if let Some(cached) = self.eval_memo.borrow().get(&v) {
                return cached.clone();
            }
            let phi = &self.p.blocks[def_b].phis[pi];
            if !self.p.blocks[def_b]
                .preds
                .iter()
                .all(|&q| self.uniform_block(q))
            {
                self.eval_memo.borrow_mut().insert(v, None);
                return None;
            }
            let mut seen = HashSet::new();
            let uniform_ok = phi.args.iter().all(|&a| {
                is_group_uniform_val(
                    self.p,
                    self.st,
                    self.all,
                    &self.uniform_cfg,
                    &self.def_inst,
                    &self.def_phi,
                    &self.waterfall_loads,
                    &self.scalar,
                    self.writes_memory,
                    &self.reg_inputs,
                    a,
                    &mut seen,
                )
            });
            let res = uniform_ok.then(|| SymVal::Linear(uniform_unit(v, 0)));
            self.eval_memo.borrow_mut().insert(v, res.clone());
            return res;
        }

        let &(def_b, def_i) = self.def_inst.get(&v)?;
        if !self.dominates(def_b, use_block)
            || self.st.guards[def_b][def_i].is_some()
            || self.waterfall_loads.contains(&(def_b, def_i))
        {
            return None;
        }
        if let Some(cached) = self.eval_memo.borrow().get(&v) {
            return cached.clone();
        }
        if !visiting.insert(v) {
            *hit_cycle = true;
            return None;
        }

        let inst = &self.p.blocks[def_b].insts[def_i];
        let mut sub_cycle = false;
        let folded = self.eval_inst(inst, def_b, v, visiting, &mut sub_cycle);
        visiting.remove(&v);
        if sub_cycle {
            *hit_cycle = true;
        }
        let res = if folded.is_some() {
            folded
        } else if self.uniform_block(def_b) {
            let mut seen = HashSet::new();
            if is_group_uniform_val(
                self.p,
                self.st,
                self.all,
                &self.uniform_cfg,
                &self.def_inst,
                &self.def_phi,
                &self.waterfall_loads,
                &self.scalar,
                self.writes_memory,
                &self.reg_inputs,
                v,
                &mut seen,
            ) {
                let tz = uniform_result_tz(inst, v);
                Some(SymVal::Linear(uniform_unit(v, tz)))
            } else {
                None
            }
        } else {
            None
        };
        if !sub_cycle {
            self.eval_memo.borrow_mut().insert(v, res.clone());
        }
        res
    }

    fn uniform_block(&self, b: usize) -> bool {
        self.all.get(b).copied().unwrap_or(false)
            && self.uniform_cfg.get(b).copied().unwrap_or(false)
    }

    fn tid_sym(&self, c: usize) -> SymVal {
        let count = u64::from(self.cs.threads[c]);
        if count <= 1 {
            return SymVal::Const(0);
        }
        let max_tid = self.cs.threads[c] - 1;
        let active_bits = u32::BITS - max_tid.leading_zeros();
        let active_mask = if active_bits == 32 {
            u32::MAX
        } else {
            (1u32 << active_bits) - 1
        };
        let mut tid = [0u64; 3];
        tid[c] = 1;
        SymVal::Linear(AddrExpr {
            offset: 0,
            uniforms: Vec::new(),
            uniform_tz: 32,
            tid,
            console_lane: 0,
            known_zero: !active_mask,
            max_val: Some(u64::from(max_tid)),
        })
    }

    fn eval_inst(
        &self,
        inst: &Inst,
        def_b: usize,
        val: Value,
        visiting: &mut HashSet<Value>,
        hit_cycle: &mut bool,
    ) -> Option<SymVal> {
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { dst, src, imm } => {
                if !matches!(
                    dst,
                    Some(Operand::Scalar { code, dwords: 1 })
                        if inst.write(Reg::S(*code)) == Some(val)
                ) {
                    return None;
                }
                let mut sop = |k: usize| {
                    src.get(k)
                        .and_then(|op| self.eval_operand(inst, op, def_b, visiting, hit_cycle))
                };
                match name {
                    "s_mov_b32" => sop(0),
                    "s_movk_i32" => Some(SymVal::Const(i32::from(imm.unwrap_or(0) as i16) as u32)),
                    "s_add_u32" | "s_add_i32" => sym_add(sop(0)?, sop(1)?),
                    "s_addk_i32" => {
                        let a =
                            self.eval_operand(inst, dst.as_ref()?, def_b, visiting, hit_cycle)?;
                        let b = SymVal::Const(i32::from(imm.unwrap_or(0) as i16) as u32);
                        sym_add(a, b)
                    }
                    "s_mul_i32" => sym_mul(sop(0)?, sop(1)?),
                    "s_mulk_i32" => {
                        let a =
                            self.eval_operand(inst, dst.as_ref()?, def_b, visiting, hit_cycle)?;
                        let b = SymVal::Const(i32::from(imm.unwrap_or(0) as i16) as u32);
                        sym_mul(a, b)
                    }
                    "s_lshl_b32" => sym_shl(sop(0)?, sop(1)?),
                    "s_lshl1_add_u32" => sym_add(sym_shl(sop(0)?, SymVal::Const(1))?, sop(1)?),
                    "s_lshl2_add_u32" => sym_add(sym_shl(sop(0)?, SymVal::Const(2))?, sop(1)?),
                    "s_lshl3_add_u32" => sym_add(sym_shl(sop(0)?, SymVal::Const(3))?, sop(1)?),
                    "s_lshl4_add_u32" => sym_add(sym_shl(sop(0)?, SymVal::Const(4))?, sop(1)?),
                    "s_and_b32" => sym_and(sop(0)?, sop(1)?),
                    "s_or_b32" => sym_or(sop(0)?, sop(1)?),
                    _ => None,
                }
            }
            Fields::Valu(v) => {
                if has_valu_modifiers(v)
                    || !matches!(
                        v.dst,
                        Some(Operand::Vector { reg, dwords: 1 })
                            if inst.write(Reg::V(reg)) == Some(val)
                    )
                {
                    return None;
                }
                let mut src = |k: usize| {
                    v.src
                        .get(k)
                        .and_then(|op| self.eval_operand(inst, op, def_b, visiting, hit_cycle))
                };
                match name {
                    "v_mov_b32" => src(0),
                    "v_add_nc_u32" | "v_add_u32" | "v_add_co_u32" => sym_add(src(0)?, src(1)?),
                    "v_add3_u32" => sym_add(sym_add(src(0)?, src(1)?)?, src(2)?),
                    "v_mul_lo_u32" => sym_mul(src(0)?, src(1)?),
                    "v_mul_u32_u24" | "v_mul_i32_i24" => {
                        let signed = name.ends_with("i24");
                        sym_mul24(src(0)?, src(1)?, signed)
                    }
                    "v_mad_u32_u24" | "v_mad_i32_i24" => {
                        let signed = name.ends_with("i24");
                        let prod = sym_mul24(src(0)?, src(1)?, signed)?;
                        sym_add(prod, src(2)?)
                    }
                    "v_lshlrev_b32" => sym_shl(src(1)?, src(0)?),
                    "v_lshl_add_u32" => sym_add(sym_shl(src(0)?, src(1)?)?, src(2)?),
                    "v_add_lshl_u32" => sym_shl(sym_add(src(0)?, src(1)?)?, src(2)?),
                    "v_lshl_or_b32" => sym_or(sym_shl(src(0)?, src(1)?)?, src(2)?),
                    "v_and_b32" => sym_and(src(0)?, src(1)?),
                    "v_or_b32" => sym_or(src(0)?, src(1)?),
                    "v_bfe_u32" => match (src(0)?, src(1)?, src(2)?) {
                        (x, SymVal::Const(0), SymVal::Const(w)) => {
                            let w = w & 31;
                            if w == 0 {
                                Some(SymVal::Const(0))
                            } else {
                                let mask = (1u32 << w) - 1;
                                sym_and(x, SymVal::Const(mask))
                            }
                        }
                        _ => None,
                    },
                    "v_mbcnt_lo_u32_b32" => match (src(0)?, src(1)?) {
                        (SymVal::Const(u32::MAX), SymVal::Const(0)) => Some(SymVal::MbcntLoZero),
                        (SymVal::Const(u32::MAX), SymVal::MbcntHiZero) => Some(console_lane_sym()),
                        _ => None,
                    },
                    "v_mbcnt_hi_u32_b32" => match (src(0)?, src(1)?) {
                        (SymVal::Const(u32::MAX), SymVal::Const(0)) => Some(SymVal::MbcntHiZero),
                        (SymVal::Const(u32::MAX), SymVal::MbcntLoZero) => Some(console_lane_sym()),
                        _ => None,
                    },
                    _ => None,
                }
            }
            _ => None,
        }
    }
}
