use super::*;

#[test]
fn disjoint_constant_offsets_recover_wave32() {
    let mut inner = vec![v_mov_k(2, 0), v_mov_k(3, 7)];
    inner.extend(ds_write_b32(2, 3, 0));
    inner.extend(ds_read_b32(4, 2, 4));
    inner.extend(store_uav(4));
    let body = if_v0_lt_s0(&inner);
    assert!(run_meetings(&body, [64, 1, 1], 1).is_some());
    assert_eq!(lowered_wave(&body, [64, 1, 1], 1), 32);
}

#[test]
fn overlapping_constant_offsets_refuse_wave32() {
    let mut inner = vec![v_mov_k(2, 0), v_mov_k(3, 7)];
    inner.extend(ds_write_b64(2, 2, 0)); // [0, 8)
    inner.extend(ds_read_b32(4, 2, 4)); // [4, 8) overlaps write!
    inner.extend(store_uav(4));
    let body = if_v0_lt_s0(&inner);
    assert!(run_meetings(&body, [64, 1, 1], 1).is_none());
    assert_eq!(lowered_wave(&body, [64, 1, 1], 1), 64);
}

#[test]
fn wide_b128_disjoint_and_overlap_checks() {
    let mut disjoint = vec![
        v_mov_k(2, 0),
        v_mov_k(4, 1),
        v_mov_k(5, 2),
        v_mov_k(6, 3),
        v_mov_k(7, 4),
    ];
    disjoint.extend(ds_write_b128(2, 4, 0)); // [0, 16) with uniform data
    disjoint.extend(ds_read_b128(8, 2, 16)); // [16, 32)
    disjoint.extend(store_uav(8));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&disjoint), [64, 1, 1], 1), 32);

    // Non-uniform data (uninitialized/lane-varying v[4:7]) to uniform [0, 16) is refused.
    let mut non_uniform = vec![v_mov_k(2, 0)];
    non_uniform.extend(ds_write_b128(2, 4, 0));
    non_uniform.extend(ds_read_b128(8, 2, 16));
    non_uniform.extend(store_uav(8));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&non_uniform), [64, 1, 1], 1), 64);

    let mut overlap = vec![
        v_mov_k(2, 0),
        v_mov_k(4, 1),
        v_mov_k(5, 2),
        v_mov_k(6, 3),
        v_mov_k(7, 4),
    ];
    overlap.extend(ds_write_b128(2, 4, 0)); // [0, 16)
    overlap.extend(ds_read_b32(8, 2, 12)); // [12, 16) overlaps [0, 16)!
    overlap.extend(store_uav(8));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&overlap), [64, 1, 1], 1), 64);
}

#[test]
fn uniform_base_shared_disjoint_and_mismatch_refused() {
    // Shared root constant base s1 (4-aligned via s_and_b32 s2, s1, -4) + disjoint 0 vs 4.
    let mut body = vec![0x8702_C401]; // s_and_b32 s2, s1, -4 (SOP2 op 0x0e, inline const 196 = -4)
    let mut inner = vec![v_mov_s(2, 2), v_mov_k(3, 9)];
    inner.extend(ds_write_b32(2, 3, 0));
    inner.extend(ds_read_b32(4, 2, 4));
    inner.extend(store_uav(4));
    body.extend(if_v0_lt_s0(&inner));
    assert_eq!(lowered_wave(&body, [64, 1, 1], 1), 32);

    // Unaligned s1 with b8 at +3 and b32 at +4 CAN collide in the same dword!
    let mut mixed_inner = vec![v_mov_s(2, 1), v_mov_k(3, 9)];
    mixed_inner.extend(ds_write_b8(2, 3, 3));
    mixed_inner.extend(ds_read_b32(4, 2, 4));
    mixed_inner.extend(store_uav(4));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&mixed_inner), [64, 1, 1], 1), 64);

    // Two different unknown uniform bases s1 vs s2 -> refused.
    let mut diff_inner = vec![v_mov_s(2, 1), v_mov_s(3, 2), v_mov_k(4, 5)];
    diff_inner.extend(ds_write_b32(2, 4, 0));
    diff_inner.extend(ds_read_b32(5, 3, 4));
    diff_inner.extend(store_uav(5));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&diff_inner), [64, 1, 1], 1), 64);
}

#[test]
fn integer_wrap_tricks_are_refused() {
    // Constant address 0xFFFF_FFFC + offset 4 wraps u32 to 0 -> must refuse.
    let mut inner = vec![v_mov_k(2, 0), v_mov_k(3, 5)];
    inner.extend(v_mov_lit(4, 0xFFFF_FFFC));
    inner.extend(ds_write_b32(2, 3, 0));
    inner.extend(ds_read_b32(5, 4, 4));
    inner.extend(store_uav(5));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&inner), [64, 1, 1], 1), 64);

    // Uniform base s1 vs s1 + 0xFFFF_FFFC (+ 4) -> must refuse.
    let mut wrap_u = vec![v_mov_s(2, 1), v_mov_k(3, 5)];
    wrap_u.extend(v_add_nc_lit(4, 0xFFFF_FFFC, 2));
    wrap_u.extend(ds_write_b32(2, 3, 0));
    wrap_u.extend(ds_read_b32(5, 4, 4));
    wrap_u.extend(store_uav(5));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&wrap_u), [64, 1, 1], 1), 64);

    // Huge lane stride 0x0400_0000 * 64 wraps u32 -> must refuse.
    let mut huge_stride = Vec::new();
    huge_stride.extend(v_mul_lo_lit(2, 0x0400_0000, 0));
    huge_stride.push(v_mov_k(3, 5));
    huge_stride.extend(ds_write_b32(2, 3, 0));
    huge_stride.extend(ds_read_b32(4, 2, 0));
    huge_stride.extend(store_uav(4));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&huge_stride), [64, 1, 1], 1), 64);
}

#[test]
fn dual_offset_and_st64_disjoint_vs_overlap() {
    // ds_write2_b32 off0=0 ([0,4)), off1=1 ([4,8)) and ds_read2_b32 off0=2 ([8,12)), off1=3 ([12,16))
    let mut disjoint = vec![v_mov_k(2, 0), v_mov_k(3, 1), v_mov_k(4, 2)];
    disjoint.extend(ds_write2_b32(2, 3, 4, 0, 1));
    disjoint.extend(ds_read2_b32(6, 2, 2, 3));
    disjoint.extend(store_uav(6));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&disjoint), [64, 1, 1], 1), 32);

    // ds_write2_b32 [0,4) + [8,12) vs ds_read2st64_b32 [0,4) + [256,260) -> overlaps at [0,4)!
    let mut overlap_st64 = vec![v_mov_k(2, 0), v_mov_k(3, 1), v_mov_k(4, 2)];
    overlap_st64.extend(ds_write2_b32(2, 3, 4, 0, 2));
    overlap_st64.extend(ds_read2st64_b32(6, 2, 0, 1));
    overlap_st64.extend(store_uav(6));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&overlap_st64), [64, 1, 1], 2), 64);
}

#[test]
fn waw_and_byte_access_and_u24_checks() {
    // Sub-dword ds_write_b8 + ds_read_u8 per thread with stride 1 -> ACCEPTED.
    let mut b8_priv = vec![v_mov_k(3, 7)];
    b8_priv.extend(ds_write_b8(0, 3, 0));
    b8_priv.extend(ds_read_u8(4, 0, 0));
    b8_priv.extend(store_uav(4));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&b8_priv), [64, 1, 1], 1), 32);

    // WAW on same constant offset 0 without reads -> refused.
    let mut waw = vec![v_mov_k(2, 0), v_mov_k(3, 1), v_mov_k(4, 2)];
    waw.extend(ds_write_b32(2, 3, 0));
    waw.extend(ds_write_b32(2, 4, 0));
    waw.extend(store_uav(3));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&waw), [64, 1, 1], 1), 64);

    // Dual write ds_write2_b32 hitting the exact same offset (off0 == off1 == 0) -> refused.
    let mut self_waw = vec![v_mov_k(2, 0), v_mov_k(3, 1), v_mov_k(4, 2)];
    self_waw.extend(ds_write2_b32(2, 3, 4, 0, 0));
    self_waw.extend(ds_read_b32(5, 2, 4));
    self_waw.extend(store_uav(5));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&self_waw), [64, 1, 1], 1), 64);

    // v_mul_u32_u24(tid, 4) -> ACCEPTED.
    let mut u24 = vec![v_mul24_kv(2, 4, 0), v_mov_k(3, 5)];
    u24.extend(ds_write_b32(2, 3, 0));
    u24.extend(ds_read_b32(4, 2, 0));
    u24.extend(store_uav(4));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&u24), [64, 1, 1], 1), 32);

    // Single write-only at overlapping stride-1 b32 address (`s1 + tid`):
    // refused under strict VICTORY_LDS_ANALYZE=1 (adjacent lanes overlap by 3 bytes),
    // accepted only under explicit VICTORY_LDS_WRITE_ONLY_OK=1.
    let mut write_only = vec![v_add_nc_sv(2, 1, 0), v_mov_k(3, 5)]; // s1 + tid (stride 1, b32)
    write_only.extend(ds_write_b32(2, 3, 0));
    write_only.extend(store_uav(3));
    let write_only = if_v0_lt_s0(&write_only);
    with_write_only_ok(32, false, || {
        assert_eq!(
            run_analyze(&write_only, [64, 1, 1], 1),
            Err(super::Refusal::UnresolvedWrite)
        );
        assert_eq!(lowered_wave(&write_only, [64, 1, 1], 1), 64);
    });
    with_write_only_ok(32, true, || {
        assert!(run_analyze(&write_only, [64, 1, 1], 1).is_ok());
        assert_eq!(lowered_wave(&write_only, [64, 1, 1], 1), 32);
    });
}

#[test]
fn uniform_address_write_with_lane_varying_data_is_refused() {
    // Refinement A: writing lane-varying v0 (tid.x) to a shared uniform slot
    // (`lds[16] = v0; y = lds[4]`) races between host halves on which lane wins.
    let mut non_uniform_rw = vec![v_mov_k(2, 0)];
    non_uniform_rw.extend(ds_write_b32(2, 0, 16)); // data = v0 (tid.x)
    non_uniform_rw.extend(ds_read_b32(4, 2, 4));
    non_uniform_rw.extend(store_uav(4));
    let non_uniform_rw = if_v0_lt_s0(&non_uniform_rw);
    assert_eq!(
        run_analyze(&non_uniform_rw, [64, 1, 1], 1),
        Err(super::Refusal::ReadWriteOverlap)
    );
    assert_eq!(lowered_wave(&non_uniform_rw, [64, 1, 1], 1), 64);

    // Same uniform slot with group-uniform data (s1) stays accepted.
    let mut uniform_rw = vec![v_mov_k(2, 0), v_mov_s(3, 1)];
    uniform_rw.extend(ds_write_b32(2, 3, 16)); // data = s1 (group-uniform)
    uniform_rw.extend(ds_read_b32(4, 2, 4));
    uniform_rw.extend(store_uav(4));
    let uniform_rw = if_v0_lt_s0(&uniform_rw);
    assert!(run_analyze(&uniform_rw, [64, 1, 1], 1).is_ok());
    assert_eq!(lowered_wave(&uniform_rw, [64, 1, 1], 1), 32);

    // Write-only uniform slot with lane-varying data is also refused unless
    // VICTORY_LDS_WRITE_ONLY_OK=1 is set.
    let mut non_uniform_wo = vec![v_mov_k(2, 0)];
    non_uniform_wo.extend(ds_write_b32(2, 0, 16));
    non_uniform_wo.extend(store_uav(2));
    let non_uniform_wo = if_v0_lt_s0(&non_uniform_wo);
    with_write_only_ok(32, false, || {
        assert_eq!(
            run_analyze(&non_uniform_wo, [64, 1, 1], 1),
            Err(super::Refusal::UnresolvedWrite)
        );
    });
    with_write_only_ok(32, true, || {
        assert!(run_analyze(&non_uniform_wo, [64, 1, 1], 1).is_ok());
    });
}

#[test]
fn partial_workgroup_byte_alias_is_refused() {
    let make_byte_access = |kind: super::Kind, tid_x: u64, off: u64| super::Access {
        kind,
        width: 1,
        expr: Some(super::ResolvedAddr {
            uniforms: Vec::new(),
            uniform_tz: 32,
            tid: [tid_x, 0, 0],
            console_lane: 0,
            off,
        }),
        uniform_data: true,
    };

    // Partial workgroups (`n = 33`, `n = 63`) and full multiples (`32`, `64`):
    // write at `tid.x` (`[0, n)`) aliases uniform read at `off = n - 1` (written by thread `n - 1`).
    for n in [32u32, 33, 63, 64] {
        let write = make_byte_access(super::Kind::Write, 1, 0);
        let alias_read = make_byte_access(super::Kind::Read, 0, u64::from(n - 1));
        assert!(
            !super::region_lane_private(&[write.clone(), alias_read.clone()], [n, 1, 1]),
            "n={n}: byte write [0, {n}) aliases uniform byte read at {}",
            n - 1
        );
        assert!(
            !super::region_lane_private(&[alias_read, write.clone()], [n, 1, 1]),
            "n={n}: reversed order must also reject byte alias at {}",
            n - 1
        );

        // Disjoint uniform byte read at `off = n` (immediately past `[0, n)`) stays accepted.
        let disjoint_read = make_byte_access(super::Kind::Read, 0, u64::from(n));
        assert!(
            super::region_lane_private(&[write, disjoint_read], [n, 1, 1]),
            "n={n}: uniform byte read at {n} is disjoint from [0, {n})"
        );
    }

    // End-to-end shader lowering check for `n = 33` and `n = 63`:
    // `ds_write_b8(v0, v3, 0)` + `ds_read_u8(v4, 0, n - 1)` inside `!all` must stay Wave64,
    // while `off = n` recovers Wave32.
    for n in [33u32, 63] {
        let mut alias_inner = vec![v_mov_k(2, 0), v_mov_k(3, 7)];
        alias_inner.extend(ds_write_b8(0, 3, 0));
        alias_inner.extend(ds_read_u8(4, 2, (n - 1) as u16));
        alias_inner.extend(store_uav(4));
        let alias_body = if_v0_lt_s0(&alias_inner);
        assert_eq!(
            run_analyze(&alias_body, [n, 1, 1], 1),
            Err(super::Refusal::ReadWriteOverlap),
            "n={n}: end-to-end analysis must refuse cross-lane byte alias"
        );
        assert_eq!(lowered_wave(&alias_body, [n, 1, 1], 1), 64);

        let mut disjoint_inner = vec![v_mov_k(2, 0), v_mov_k(3, 7)];
        disjoint_inner.extend(ds_write_b8(0, 3, 0));
        disjoint_inner.extend(ds_read_u8(4, 2, n as u16));
        disjoint_inner.extend(store_uav(4));
        let disjoint_body = if_v0_lt_s0(&disjoint_inner);
        assert!(
            run_analyze(&disjoint_body, [n, 1, 1], 1).is_ok(),
            "n={n}: disjoint byte read at {n} should be accepted"
        );
        assert_eq!(lowered_wave(&disjoint_body, [n, 1, 1], 1), 32);
    }
}

#[test]
fn exhaustive_byte_access_oracle_has_zero_false_accepts() {
    let mut total = 0usize;
    let mut false_accepts = 0usize;
    let mut sharing_cases = 0usize;
    for n in 32u64..=65 {
        for stride in [1u64, 2, 4] {
            for initial in 0u64..4 {
                for r in 0u64..=(n * stride + 4) {
                    total += 1;
                    let write = super::Access {
                        kind: super::Kind::Write,
                        width: 1,
                        expr: Some(super::ResolvedAddr {
                            uniforms: Vec::new(),
                            uniform_tz: 32,
                            tid: [stride, 0, 0],
                            console_lane: 0,
                            off: initial,
                        }),
                        uniform_data: true,
                    };
                    let read = super::Access {
                        kind: super::Kind::Read,
                        width: 1,
                        expr: Some(super::ResolvedAddr {
                            uniforms: Vec::new(),
                            uniform_tz: 32,
                            tid: [0, 0, 0],
                            console_lane: 0,
                            off: r,
                        }),
                        uniform_data: true,
                    };
                    let shares = (0..n).any(|tid| initial + stride * tid == r);
                    if shares {
                        sharing_cases += 1;
                    }
                    let accepted = super::region_lane_private(&[write, read], [n as u32, 1, 1]);
                    if shares && accepted {
                        false_accepts += 1;
                    }
                }
            }
        }
    }
    assert_eq!(total, 48_212);
    assert!(sharing_cases > 0);
    assert_eq!(false_accepts, 0);
}
