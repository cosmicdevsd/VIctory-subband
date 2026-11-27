//! Arithmetic on symbolic address values.

use super::addr::{AddrExpr, MAX_OFFSET, SymVal};
use crate::ir::Value;

pub(super) fn has_valu_modifiers(v: &crate::gfx10::Valu) -> bool {
    v.neg != 0
        || v.abs != 0
        || v.neg_hi != 0
        || v.opsel != 0
        || v.opsel_hi != 0
        || v.clamp
        || v.omod != 0
        || v.sdwa.is_some()
        || v.dpp.is_some()
}

pub(super) fn uniform_unit(val: Value, tz: u32) -> AddrExpr {
    let known_zero = if tz >= 32 {
        u32::MAX
    } else if tz == 0 {
        0
    } else {
        (1u32 << tz) - 1
    };
    AddrExpr {
        offset: 0,
        uniforms: vec![(val, 1)],
        uniform_tz: tz,
        tid: [0; 3],
        console_lane: 0,
        known_zero,
        max_val: None,
    }
}

pub(super) fn console_lane_sym() -> SymVal {
    SymVal::Linear(AddrExpr {
        offset: 0,
        uniforms: Vec::new(),
        uniform_tz: 32,
        tid: [0; 3],
        console_lane: 1,
        known_zero: !63,
        max_val: Some(63),
    })
}

fn known_zero_of(s: &SymVal) -> u32 {
    match s {
        SymVal::Const(c) => !c,
        SymVal::Linear(e) => e.known_zero,
        SymVal::MbcntLoZero | SymVal::MbcntHiZero => !63,
    }
}

fn max_u24_bound(s: &SymVal, signed: bool) -> Option<u64> {
    let limit = if signed { 1u64 << 23 } else { 1u64 << 24 };
    let v = match s {
        SymVal::Const(c) => u64::from(*c),
        SymVal::Linear(e) => e.max_val?,
        SymVal::MbcntLoZero | SymVal::MbcntHiZero => 63,
    };
    (v < limit).then_some(v)
}

fn merge_uniforms(a: &[(Value, u32)], b: &[(Value, u32)]) -> Option<Vec<(Value, u32)>> {
    let mut out: Vec<(Value, u32)> = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].0.0.cmp(&b[j].0.0) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                let sum = a[i].1.checked_add(b[j].1)?;
                out.push((a[i].0, sum));
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    Some(out)
}

fn tz_mask(tz: u32) -> u32 {
    if tz >= 32 {
        u32::MAX
    } else if tz == 0 {
        0
    } else {
        (1u32 << tz) - 1
    }
}

pub(super) fn sym_add(a: SymVal, b: SymVal) -> Option<SymVal> {
    match (a, b) {
        (SymVal::Const(x), SymVal::Const(y)) => Some(SymVal::Const(x.wrapping_add(y))),
        (SymVal::Linear(mut e), SymVal::Const(c)) | (SymVal::Const(c), SymVal::Linear(mut e)) => {
            if u64::from(c) >= MAX_OFFSET {
                return None;
            }
            let off = e.offset.checked_add(u64::from(c))?;
            if off >= MAX_OFFSET {
                return None;
            }
            let tz = e.known_zero.trailing_ones().min(c.trailing_zeros());
            e.offset = off;
            e.known_zero = tz_mask(tz);
            e.max_val = e
                .max_val
                .and_then(|m| m.checked_add(u64::from(c)))
                .filter(|&m| m <= u64::from(u32::MAX));
            Some(SymVal::Linear(e))
        }
        (SymVal::Linear(ea), SymVal::Linear(eb)) => {
            let off = ea.offset.checked_add(eb.offset)?;
            if off >= MAX_OFFSET {
                return None;
            }
            let uniforms = merge_uniforms(&ea.uniforms, &eb.uniforms)?;
            let uniform_tz = ea.uniform_tz.min(eb.uniform_tz);
            let mut tid = [0u64; 3];
            for d in 0..3 {
                tid[d] = ea.tid[d].checked_add(eb.tid[d])?;
                if tid[d] >= MAX_OFFSET {
                    return None;
                }
            }
            let console_lane = ea.console_lane.checked_add(eb.console_lane)?;
            if console_lane >= MAX_OFFSET {
                return None;
            }
            let tz = ea
                .known_zero
                .trailing_ones()
                .min(eb.known_zero.trailing_ones());
            let max_val = match (ea.max_val, eb.max_val) {
                (Some(ma), Some(mb)) => ma.checked_add(mb).filter(|&m| m <= u64::from(u32::MAX)),
                _ => None,
            };
            Some(SymVal::Linear(AddrExpr {
                offset: off,
                uniforms,
                uniform_tz,
                tid,
                console_lane,
                known_zero: tz_mask(tz),
                max_val,
            }))
        }
        _ => None,
    }
}

pub(super) fn sym_shl(x: SymVal, shift: SymVal) -> Option<SymVal> {
    let SymVal::Const(raw) = shift else {
        return None;
    };
    let s = raw & 31;
    match x {
        SymVal::Const(c) => Some(SymVal::Const(c.wrapping_shl(s))),
        SymVal::Linear(mut e) => {
            if s > 20 {
                return None;
            }
            let factor_u64 = 1u64 << s;
            let factor_u32 = u32::try_from(factor_u64).ok()?;
            let off = e.offset.checked_mul(factor_u64)?;
            if off >= MAX_OFFSET {
                return None;
            }
            for (_, coeff) in &mut e.uniforms {
                *coeff = coeff.checked_mul(factor_u32)?;
            }
            e.uniform_tz = if e.uniforms.is_empty() {
                32
            } else {
                e.uniform_tz.saturating_add(s).min(32)
            };
            for c in &mut e.tid {
                *c = c.checked_mul(factor_u64)?;
                if *c >= MAX_OFFSET {
                    return None;
                }
            }
            e.console_lane = e.console_lane.checked_mul(factor_u64)?;
            if e.console_lane >= MAX_OFFSET {
                return None;
            }
            e.offset = off;
            e.known_zero = e.known_zero.wrapping_shl(s) | tz_mask(s);
            e.max_val = e
                .max_val
                .and_then(|m| m.checked_mul(factor_u64))
                .filter(|&m| m <= u64::from(u32::MAX));
            Some(SymVal::Linear(e))
        }
        _ => None,
    }
}

pub(super) fn sym_mul(a: SymVal, b: SymVal) -> Option<SymVal> {
    match (a, b) {
        (SymVal::Const(x), SymVal::Const(y)) => Some(SymVal::Const(x.wrapping_mul(y))),
        (SymVal::Linear(mut e), SymVal::Const(k)) | (SymVal::Const(k), SymVal::Linear(mut e)) => {
            if k == 0 {
                return Some(SymVal::Const(0));
            }
            let k64 = u64::from(k);
            if k64 >= MAX_OFFSET {
                return None;
            }
            let off = e.offset.checked_mul(k64)?;
            if off >= MAX_OFFSET {
                return None;
            }
            for (_, coeff) in &mut e.uniforms {
                *coeff = coeff.checked_mul(k)?;
            }
            e.uniform_tz = if e.uniforms.is_empty() {
                32
            } else {
                e.uniform_tz.saturating_add(k.trailing_zeros()).min(32)
            };
            for c in &mut e.tid {
                *c = c.checked_mul(k64)?;
                if *c >= MAX_OFFSET {
                    return None;
                }
            }
            e.console_lane = e.console_lane.checked_mul(k64)?;
            if e.console_lane >= MAX_OFFSET {
                return None;
            }
            e.offset = off;
            let tz = e
                .known_zero
                .trailing_ones()
                .saturating_add(k.trailing_zeros())
                .min(32);
            e.known_zero = tz_mask(tz);
            e.max_val = e
                .max_val
                .and_then(|m| m.checked_mul(k64))
                .filter(|&m| m <= u64::from(u32::MAX));
            Some(SymVal::Linear(e))
        }
        _ => None,
    }
}

pub(super) fn sym_mul24(a: SymVal, b: SymVal, signed: bool) -> Option<SymVal> {
    max_u24_bound(&a, signed)?;
    max_u24_bound(&b, signed)?;
    sym_mul(a, b)
}

pub(super) fn sym_and(a: SymVal, b: SymVal) -> Option<SymVal> {
    match (a, b) {
        (SymVal::Const(x), SymVal::Const(y)) => Some(SymVal::Const(x & y)),
        (SymVal::Linear(e), SymVal::Const(mask)) | (SymVal::Const(mask), SymVal::Linear(e)) => {
            let active = !e.known_zero;
            ((mask & active) == active).then_some(SymVal::Linear(e))
        }
        _ => None,
    }
}

pub(super) fn sym_or(a: SymVal, b: SymVal) -> Option<SymVal> {
    if let (SymVal::Const(x), SymVal::Const(y)) = (&a, &b) {
        return Some(SymVal::Const(x | y));
    }
    let active_a = !known_zero_of(&a);
    let active_b = !known_zero_of(&b);
    if (active_a & active_b) != 0 {
        return None;
    }
    let SymVal::Linear(mut e) = sym_add(a, b)? else {
        return None;
    };
    e.known_zero = !(active_a | active_b);
    Some(SymVal::Linear(e))
}
