//! Which blocks and values are the same for every lane of the group.

use std::collections::{HashMap, HashSet, VecDeque};

use super::addr::InputKind;
use super::sym::has_valu_modifiers;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Block, EXEC, Inst, PARKED, Program, Reg, Value};
use crate::resource::{Address, CODE, MEMORY, inline};
use crate::structure::{Atom, LaneExit, Structured};

/// Computes blocks reachable from entry using only group-uniform scalar branches and `all` blocks.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_uniform_cfg(
    p: &Program,
    st: &Structured,
    all: &[bool],
    def_inst: &HashMap<Value, (usize, usize)>,
    reg_inputs: &HashMap<Value, InputKind>,
    waterfall_loads: &HashSet<(usize, usize)>,
    scalar: &HashMap<(usize, usize), Address>,
    writes_memory: bool,
) -> Vec<bool> {
    let n = p.blocks.len();
    let mut bad_branch = vec![false; n];
    for (b, block) in p.blocks.iter().enumerate().take(st.exits.len()) {
        if !all[b] {
            continue;
        }
        if let LaneExit::Branch {
            taken,
            not_taken,
            when,
        } = st.exits[b]
        {
            let scalar_or_wide = st.wide.contains(&b)
                || st
                    .bools
                    .support(when)
                    .iter()
                    .all(|a| matches!(a, Atom::Uniform(_)))
                || (all[taken] && all[not_taken]);
            if scalar_or_wide {
                bad_branch[b] = !is_uniform_branch(
                    p,
                    st,
                    all,
                    def_inst,
                    reg_inputs,
                    waterfall_loads,
                    scalar,
                    writes_memory,
                    block,
                );
            }
        }
    }

    // Propagate conservatively: any block downstream of a non-group-uniform scalar/wide branch
    // is marked non-uniform.
    let mut non_uniform = vec![false; n];
    let mut queue = VecDeque::new();
    for b in 0..n {
        if bad_branch[b]
            && let LaneExit::Branch {
                taken, not_taken, ..
            } = st.exits[b]
        {
            for t in [taken, not_taken] {
                if !non_uniform[t] {
                    non_uniform[t] = true;
                    queue.push_back(t);
                }
            }
        }
    }
    while let Some(b) = queue.pop_front() {
        for t in p.blocks[b].exit.successors() {
            if !non_uniform[t] {
                non_uniform[t] = true;
                queue.push_back(t);
            }
        }
    }
    all.iter()
        .enumerate()
        .map(|(b, &a)| a && !non_uniform[b])
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn is_uniform_branch(
    p: &Program,
    st: &Structured,
    all: &[bool],
    def_inst: &HashMap<Value, (usize, usize)>,
    reg_inputs: &HashMap<Value, InputKind>,
    waterfall_loads: &HashSet<(usize, usize)>,
    scalar: &HashMap<(usize, usize), Address>,
    writes_memory: bool,
    block: &Block,
) -> bool {
    let Some(last) = block.insts.last() else {
        return false;
    };
    if !last.name().starts_with("s_cbranch_scc") {
        return false;
    }
    let Some(scc) = last.read(Reg::Scc) else {
        return false;
    };
    let all_true = vec![true; p.blocks.len()];
    let def_phi = HashMap::new();
    let mut seen = HashSet::new();
    is_group_uniform_val(
        p,
        st,
        all,
        &all_true,
        def_inst,
        &def_phi,
        waterfall_loads,
        scalar,
        writes_memory,
        reg_inputs,
        scc,
        &mut seen,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn is_group_uniform_val(
    p: &Program,
    st: &Structured,
    all: &[bool],
    uniform_cfg: &[bool],
    def_inst: &HashMap<Value, (usize, usize)>,
    def_phi: &HashMap<Value, (usize, usize)>,
    waterfall_loads: &HashSet<(usize, usize)>,
    scalar: &HashMap<(usize, usize), Address>,
    writes_memory: bool,
    reg_inputs: &HashMap<Value, InputKind>,
    v: Value,
    seen: &mut HashSet<Value>,
) -> bool {
    if let Some(&kind) = reg_inputs.get(&v) {
        return kind == InputKind::GroupUniform;
    }
    if !seen.insert(v) {
        return true;
    }

    if let Some(&(b, pi)) = def_phi.get(&v) {
        if !all[b] || !uniform_cfg[b] {
            return false;
        }
        if !p.blocks[b].preds.iter().all(|&q| all[q] && uniform_cfg[q]) {
            return false;
        }
        return p.blocks[b].phis[pi].args.iter().all(|&a| {
            is_group_uniform_val(
                p,
                st,
                all,
                uniform_cfg,
                def_inst,
                def_phi,
                waterfall_loads,
                scalar,
                writes_memory,
                reg_inputs,
                a,
                seen,
            )
        });
    }

    let Some(&(b, i)) = def_inst.get(&v) else {
        return false;
    };
    if !all[b] || !uniform_cfg[b] || st.guards[b][i].is_some() || waterfall_loads.contains(&(b, i))
    {
        return false;
    }
    let inst = &p.blocks[b].insts[i];
    let name = inst.name();
    let check_op = |op: &Operand, seen: &mut HashSet<Value>| -> bool {
        match *op {
            Operand::Const(c) => inline(c).is_some(),
            Operand::Literal(_) => true,
            Operand::Scalar { code, .. } if code == NULL => true,
            Operand::Scalar { code, dwords } => {
                if (106..PARKED).contains(&code) {
                    return false;
                }
                (0..dwords).all(|k| {
                    inst.read(Reg::S(code + k)).is_some_and(|rv| {
                        is_group_uniform_val(
                            p,
                            st,
                            all,
                            uniform_cfg,
                            def_inst,
                            def_phi,
                            waterfall_loads,
                            scalar,
                            writes_memory,
                            reg_inputs,
                            rv,
                            seen,
                        )
                    })
                })
            }
            Operand::Vector { reg, dwords } => (0..dwords).all(|k| {
                inst.read(Reg::V(reg + k)).is_some_and(|rv| {
                    is_group_uniform_val(
                        p,
                        st,
                        all,
                        uniform_cfg,
                        def_inst,
                        def_phi,
                        waterfall_loads,
                        scalar,
                        writes_memory,
                        reg_inputs,
                        rv,
                        seen,
                    )
                })
            }),
            Operand::Attr { .. } => false,
        }
    };

    match &inst.fields {
        Fields::Sop { src, .. } => {
            if matches!(
                name,
                "s_memtime" | "s_memrealtime" | "s_getreg_b32" | "s_getpc_b64" | "s_sendmsg"
            ) || name.contains("readfirstlane")
                || name.contains("readlane")
            {
                return false;
            }
            if src.iter().any(|op| {
                matches!(*op, Operand::Attr { .. })
                    || matches!(*op, Operand::Const(c) if inline(c).is_none() && c != 253)
            }) {
                return false;
            }
            inst.reads.iter().all(|&(r, rv)| match r {
                Reg::S(c) if (106..PARKED).contains(&c) => false,
                Reg::Scc | Reg::S(_) | Reg::V(_) => is_group_uniform_val(
                    p,
                    st,
                    all,
                    uniform_cfg,
                    def_inst,
                    def_phi,
                    waterfall_loads,
                    scalar,
                    writes_memory,
                    reg_inputs,
                    rv,
                    seen,
                ),
            })
        }
        Fields::Smem {
            base,
            soffset,
            cache,
            ..
        } => {
            let immutable_source = scalar.get(&(b, i)).is_some_and(|a| {
                a.param == CODE || (a.param != MEMORY && a.dynamic.is_none() && !writes_memory)
            });
            name.starts_with("s_load_dword")
                && !cache.glc
                && !cache.slc
                && immutable_source
                && check_op(base, seen)
                && check_op(soffset, seen)
        }
        Fields::Valu(valu) => {
            let is_primary_dst = match valu.dst {
                Some(Operand::Vector { reg, dwords }) => {
                    (0..dwords).any(|k| inst.write(Reg::V(reg + k)) == Some(v))
                }
                Some(Operand::Scalar { code, dwords }) => {
                    (0..dwords).any(|k| inst.write(Reg::S(code + k)) == Some(v))
                }
                _ => false,
            };
            let safe_valu = matches!(
                name,
                "v_mov_b32"
                    | "v_add_nc_u32"
                    | "v_add_u32"
                    | "v_add_co_u32"
                    | "v_add3_u32"
                    | "v_sub_nc_u32"
                    | "v_subrev_nc_u32"
                    | "v_sub_co_u32"
                    | "v_subrev_co_u32"
                    | "v_mul_lo_u32"
                    | "v_mul_hi_u32"
                    | "v_mul_hi_i32"
                    | "v_mul_u32_u24"
                    | "v_mul_i32_i24"
                    | "v_mad_u32_u24"
                    | "v_mad_i32_i24"
                    | "v_lshlrev_b32"
                    | "v_lshrrev_b32"
                    | "v_ashrrev_i32"
                    | "v_lshl_add_u32"
                    | "v_add_lshl_u32"
                    | "v_lshl_or_b32"
                    | "v_and_b32"
                    | "v_or_b32"
                    | "v_xor_b32"
                    | "v_and_or_b32"
                    | "v_or3_b32"
                    | "v_xor3_b32"
                    | "v_xad_u32"
                    | "v_bfe_u32"
                    | "v_bfe_i32"
                    | "v_bfi_b32"
                    | "v_bfrev_b32"
                    | "v_bcnt_u32_b32"
                    | "v_min_u32"
                    | "v_max_u32"
                    | "v_min_i32"
                    | "v_max_i32"
                    | "v_min3_u32"
                    | "v_max3_u32"
                    | "v_min3_i32"
                    | "v_max3_i32"
                    | "v_med3_u32"
                    | "v_med3_i32"
                    | "v_alignbit_b32"
                    | "v_alignbyte_b32"
            );
            if has_valu_modifiers(valu) || !safe_valu || !is_primary_dst {
                return false;
            }
            let bad_read = inst.reads.iter().any(|&(r, _)| match r {
                Reg::Scc => true,
                Reg::S(c) => (106..PARKED).contains(&c) && c != EXEC && c != EXEC + 1,
                _ => false,
            });
            !bad_read && valu.src.iter().all(|op| check_op(op, seen))
        }
        _ => false,
    }
}

pub(super) fn uniform_result_tz(inst: &Inst, v: Value) -> u32 {
    let const_op = |op: &Operand| match *op {
        Operand::Const(c) => inline(c),
        Operand::Literal(x) => Some(x),
        Operand::Scalar { code, .. } if code == NULL => Some(0),
        _ => None,
    };
    match (inst.name(), &inst.fields) {
        (
            "s_and_b32",
            Fields::Sop {
                dst: Some(Operand::Scalar { code, dwords: 1 }),
                src,
                ..
            },
        ) if inst.write(Reg::S(*code)) == Some(v) => src
            .iter()
            .filter_map(const_op)
            .map(u32::trailing_zeros)
            .max()
            .unwrap_or(0),
        ("v_and_b32", Fields::Valu(valu))
            if matches!(
                valu.dst,
                Some(Operand::Vector { reg, dwords: 1 }) if inst.write(Reg::V(reg)) == Some(v)
            ) =>
        {
            valu.src
                .iter()
                .filter_map(const_op)
                .map(u32::trailing_zeros)
                .max()
                .unwrap_or(0)
        }
        (
            "s_lshl_b32",
            Fields::Sop {
                dst: Some(Operand::Scalar { code, dwords: 1 }),
                src,
                ..
            },
        ) if inst.write(Reg::S(*code)) == Some(v) => {
            src.get(1).and_then(const_op).map_or(0, |s| s & 31)
        }
        ("v_lshlrev_b32", Fields::Valu(valu))
            if matches!(
                valu.dst,
                Some(Operand::Vector { reg, dwords: 1 }) if inst.write(Reg::V(reg)) == Some(v)
            ) =>
        {
            valu.src.first().and_then(const_op).map_or(0, |s| s & 31)
        }
        _ => 0,
    }
}
