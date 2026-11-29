use super::*;

#[test]
fn multi_cluster_mixed_width_loop_phi_and_unknown_ds_refused() {
    // Two disjoint lane-private clusters (0 + tid*4 and 512 + tid*4) -> ACCEPTED (32).
    let mut disjoint_clusters = vec![v_lshlrev_k(2, 2, 0), v_mov_k(3, 5)];
    disjoint_clusters.extend(v_add_nc_lit(4, 512, 2));
    disjoint_clusters.extend(ds_write_b32(2, 3, 0));
    disjoint_clusters.extend(ds_read_b32(5, 2, 0));
    disjoint_clusters.extend(ds_write_b32(4, 5, 0));
    disjoint_clusters.extend(ds_read_b32(6, 4, 0));
    disjoint_clusters.extend(store_uav(6));
    assert_eq!(
        lowered_wave(&if_v0_lt_s0(&disjoint_clusters), [64, 1, 1], 2),
        32
    );

    // Overlapping clusters (0 + tid*4 = [0..256) and 128 + tid*4 = [128..384)) -> REFUSED (64).
    let mut overlap_clusters = vec![v_lshlrev_k(2, 2, 0), v_mov_k(3, 5)];
    overlap_clusters.extend(v_add_nc_lit(4, 128, 2));
    overlap_clusters.extend(ds_write_b32(2, 3, 0));
    overlap_clusters.extend(ds_read_b32(5, 4, 0));
    overlap_clusters.extend(store_uav(5));
    assert_eq!(
        lowered_wave(&if_v0_lt_s0(&overlap_clusters), [64, 1, 1], 1),
        64
    );

    // Mixed b32 + b8 in stride-8 private slot (tid*8+0 and tid*8+4) -> ACCEPTED (32);
    // same in stride-6 unaligned slot -> REFUSED (64).
    let mut mixed8 = vec![v_lshlrev_k(2, 3, 0), v_mov_k(3, 5)];
    mixed8.extend(ds_write_b32(2, 3, 0));
    mixed8.extend(ds_write_b8(2, 3, 4));
    mixed8.extend(ds_read_u8(4, 2, 4));
    mixed8.extend(store_uav(4));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&mixed8), [64, 1, 1], 2), 32);

    let mut mixed6 = vec![v_mul24_kv(2, 6, 0), v_mov_k(3, 5)];
    mixed6.extend(ds_write_b32(2, 3, 0));
    mixed6.extend(ds_write_b8(2, 3, 4));
    mixed6.extend(ds_read_u8(4, 2, 4));
    mixed6.extend(store_uav(4));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&mixed6), [64, 1, 1], 1), 64);

    // Returning ds_wrxchg_rtn_b32 at shared 0 -> REFUSED; at tid*4 -> ACCEPTED.
    let mut xchg_shared = vec![v_mov_k(2, 0), v_mov_k(3, 1)];
    xchg_shared.extend(ds_enc(0x2d, 0, 0, 2, 3, 0, 4)); // ds_wrxchg_rtn_b32
    xchg_shared.extend(store_uav(4));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&xchg_shared), [64, 1, 1], 1), 64);

    let mut xchg_priv = vec![v_lshlrev_k(2, 2, 0), v_mov_k(3, 1)];
    xchg_priv.extend(ds_enc(0x2d, 0, 0, 2, 3, 0, 4));
    xchg_priv.extend(store_uav(4));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&xchg_priv), [64, 1, 1], 1), 32);

    // Dual returning ds_wrxchg2_rtn_b32 classification via run_meetings.
    let mut xchg2_shared = vec![v_mov_k(2, 0), v_mov_k(3, 1)];
    xchg2_shared.extend(ds_enc(0x2e, 0, 1, 2, 3, 3, 4));
    xchg2_shared.extend(store_uav(4));
    assert!(run_meetings(&if_v0_lt_s0(&xchg2_shared), [64, 1, 1], 1).is_none());

    let mut xchg2_priv = vec![v_lshlrev_k(2, 3, 0), v_mov_k(3, 1)];
    xchg2_priv.extend(ds_enc(0x2e, 0, 1, 2, 3, 3, 4));
    xchg2_priv.extend(store_uav(4));
    assert!(run_meetings(&if_v0_lt_s0(&xchg2_priv), [64, 1, 1], 2).is_some());

    // Divergent loop Phi inside `!all`: addr = phi(v2) incremented per loop step -> REFUSED.
    // block 1 loop: v2 += 4; ds_write_b32(v2, v3); ds_read_b32(v4, v2); v_cmp_gt vcc, s0, v2; s_cbranch_vccnz -8
    let mut loop_body = vec![
        v_mov_k(2, 0),
        v_mov_k(3, 7),
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0007, // s_cbranch_execz -> restore
        // loop header (6 dwords before branch back):
        v_add_nc_sv(2, 132, 2), // v2 += 4
        ds_write_b32(2, 3, 0)[0],
        ds_write_b32(2, 3, 0)[1],
        ds_read_b32(4, 2, 0)[0],
        ds_read_b32(4, 2, 0)[1],
        0x7D88_0401, // v_cmp_gt_u32 vcc, s1, v2
        0xBF87_FFF8, // s_cbranch_vccnz loop (-8 words = back to v_add_nc_sv)
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ];
    loop_body.extend(store_uav(4));
    assert_eq!(lowered_wave(&loop_body, [64, 1, 1], 1), 64);

    // ds_nop inside `!all` alongside LDS write/read -> unhandled DS op -> REFUSED (`None`).
    let mut nop_body = vec![v_mov_k(2, 0), v_mov_k(3, 7)];
    nop_body.extend(ds_enc(0x14, 0, 0, 0, 0, 0, 0)); // ds_nop
    nop_body.extend(ds_write_b32(2, 3, 0));
    nop_body.extend(store_uav(3));
    assert!(run_meetings(&if_v0_lt_s0(&nop_body), [64, 1, 1], 1).is_none());
}

#[test]
fn non_uniform_sop_cycles_smem_and_shift_overflow_refused() {
    // 1a. s_addc_u32 reading non-uniform SCC from v_readfirstlane -> MUST refuse (`64`).
    // VOP1 op 2: v_readfirstlane_b32 s2, v0 -> 0x7E04_0500.
    // s_cmp_eq_u32 s2, 0 -> SOPC op 0: 0xBF00_8002; s_addc_u32 s3, 0, 0 -> SOP2 op 4: 0x8203_8080;
    // s_lshl_b32 s3, s3, 2 -> SOP2 op 0x1e: 0x8F03_8203.
    let mut addc_body = vec![
        0x7E04_0500, // v_readfirstlane_b32 s2, v0
        0xBF00_8002, // s_cmp_eq_u32 s2, 0
        0x8203_8080, // s_addc_u32 s3, 0, 0
        0x8F03_8203, // s_lshl_b32 s3, s3, 2
    ];
    let mut addc_inner = vec![v_mov_s(2, 3), v_mov_k(3, 7)];
    addc_inner.extend(ds_write_b32(2, 3, 0));
    addc_inner.extend(ds_read_b32(4, 2, 4));
    addc_inner.extend(store_uav(4));
    addc_body.extend(if_v0_lt_s0(&addc_inner));
    assert!(run_meetings(&addc_body, [64, 1, 1], 1).is_none());
    assert_eq!(lowered_wave(&addc_body, [64, 1, 1], 1), 64);

    // 1b. s_bitset0_b32 mutating a non-uniform SGPR (reads old dst) -> MUST refuse (`64`).
    // SOP1 op 0x1b (s_bitset0_b32): 0xBE80_0000 | (sdst<<16) | (0x1b<<8) | src0 = 0xBE82_1B80 (s2, 0)
    let mut bitset_body = vec![
        0x7E04_0500, // v_readfirstlane_b32 s2, v0
        0xBE82_1B80, // s_bitset0_b32 s2, 0
    ];
    let mut bitset_inner = vec![v_mov_s(2, 2), v_mov_k(3, 7)];
    bitset_inner.extend(ds_write_b32(2, 3, 0));
    bitset_inner.extend(ds_read_b32(4, 2, 4));
    bitset_inner.extend(store_uav(4));
    bitset_body.extend(if_v0_lt_s0(&bitset_inner));
    assert!(run_meetings(&bitset_body, [64, 1, 1], 1).is_none());
    assert_eq!(lowered_wave(&bitset_body, [64, 1, 1], 1), 64);

    // 1c. s_and_saveexec_b64 reading EXEC in `all` block -> old EXEC s2 MUST NOT be treated uniform!
    let mut saveexec_body = vec![
        0xBE82_2480, // s_and_saveexec_b64 s[2:3], 0
        0xBEFE_0402, // s_mov_b64 exec, s[2:3]
    ];
    let mut saveexec_inner = vec![v_mov_s(2, 2), v_mov_k(3, 7)];
    saveexec_inner.extend(ds_write_b32(2, 3, 0));
    saveexec_inner.extend(ds_read_b32(4, 2, 4));
    saveexec_inner.extend(store_uav(4));
    saveexec_body.extend(if_v0_lt_s0(&saveexec_inner));
    assert!(run_meetings(&saveexec_body, [64, 1, 1], 1).is_none());

    // 2. Non-uniform s_cbranch_scc0 feeding a scalar Phi -> MUST refuse (`64`).
    let mut phi_cfg_body = vec![
        0x7E04_0500, // v_readfirstlane_b32 s2, v0
        0xBF00_8002, // s_cmp_eq_u32 s2, 0
        0xBF84_0002, // s_cbranch_scc0 else_blk
        0xBE83_0380, // s_mov_b32 s3, 0
        0xBF82_0001, // s_branch join
        0xBE83_0384, // else_blk: s_mov_b32 s3, 4
    ];
    let mut phi_inner = vec![v_mov_s(2, 3), v_mov_k(3, 7)];
    phi_inner.extend(ds_write_b32(2, 3, 0));
    phi_inner.extend(ds_read_b32(4, 2, 4));
    phi_inner.extend(store_uav(4));
    phi_cfg_body.extend(if_v0_lt_s0(&phi_inner));
    assert!(run_meetings(&phi_cfg_body, [64, 1, 1], 1).is_none());

    // 3a. !all loop with constant disjoint [0, 4) write + [4, 8) read (Refinement A) -> MUST refuse (`64`)
    // because cross-iteration WAW on byte 0 has no in-loop barrier!
    let mut loop_ref_a = vec![
        v_mov_k(2, 0),
        v_mov_k(3, 7),
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0007, // s_cbranch_execz -> restore
        // loop header (6 dwords before s_cbranch_vccnz back to v_add_nc_sv):
        v_add_nc_sv(3, 129, 3), // v3 += 1
        ds_write_b32(2, 3, 0)[0],
        ds_write_b32(2, 3, 0)[1],
        ds_read_b32(4, 2, 4)[0],
        ds_read_b32(4, 2, 4)[1],
        0x7D88_0401, // v_cmp_gt_u32 vcc, s1, v3
        0xBF87_FFF8, // s_cbranch_vccnz loop
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ];
    loop_ref_a.extend(store_uav(4));
    assert!(run_meetings(&loop_ref_a, [64, 1, 1], 1).is_none());
    assert_eq!(lowered_wave(&loop_ref_a, [64, 1, 1], 1), 64);

    // 3b. !all loop with Refinement B lane-private tid * 4 write+read -> ACCEPTED (`32`).
    let mut loop_ref_b = vec![
        v_lshlrev_k(2, 2, 0),
        v_mov_k(3, 7),
        0x7D88_0000,            // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A,            // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0007,            // s_cbranch_execz -> restore
        v_add_nc_sv(3, 129, 3), // v3 += 1
        ds_write_b32(2, 3, 0)[0],
        ds_write_b32(2, 3, 0)[1],
        ds_read_b32(4, 2, 0)[0],
        ds_read_b32(4, 2, 0)[1],
        0x7D88_0401,
        0xBF87_FFF8,
        0xBEFE_040C,
    ];
    loop_ref_b.extend(store_uav(4));
    assert!(run_meetings(&loop_ref_b, [64, 1, 1], 1).is_some());
    assert_eq!(lowered_wave(&loop_ref_b, [64, 1, 1], 1), 32);

    // 4. Fields::Smem mutable global MEMORY load (s_load_dword s2, s[0:1], 0) + UAV write -> MUST refuse.
    let mut smem_mut = vec![
        0x3D << 26 | 2 << 6, // s_load_dword s2, s[0:1], 0 (s[0:1] = Constants root param -> MEMORY)
        125 << 25,
    ];
    let mut smem_inner = vec![v_mov_s(2, 2), v_mov_k(3, 7)];
    smem_inner.extend(ds_write_b32(2, 3, 0));
    smem_inner.extend(ds_read_b32(4, 2, 4));
    smem_inner.extend(store_uav(4));
    smem_mut.extend(if_v0_lt_s0(&smem_inner));
    assert!(run_meetings(&smem_mut, [64, 1, 1], 1).is_none());

    // 5. sym_shl overflow: (s1 << 16) << 16 wraps coeff to 0, and (tid << 16) << 16 wraps tid to 0 -> REFUSED.
    let mut shl_wrap_u = vec![
        v_lshlrev_k(2, 16, 0),
        v_lshlrev_k(2, 16, 2), // v2 == (tid << 16) << 16 == 0!
        v_mov_k(3, 7),
    ];
    shl_wrap_u.extend(ds_write_b32(2, 3, 0));
    shl_wrap_u.extend(ds_read_b32(4, 2, 0));
    shl_wrap_u.extend(store_uav(4));
    assert!(run_meetings(&if_v0_lt_s0(&shl_wrap_u), [64, 1, 1], 1).is_none());
    assert_eq!(lowered_wave(&if_v0_lt_s0(&shl_wrap_u), [64, 1, 1], 1), 64);

    // Uniform base double shift inside !all: v2 = (s1 << 16) << 16 (wraps coeff to 0 -> looks like 0!)
    // paired with v5 = 0 -> MUST refuse!
    let mut shl_wrap_coeff = vec![
        0x7E04_0201, // v_mov_b32 v2, s1
        v_lshlrev_k(2, 16, 2),
        v_lshlrev_k(2, 16, 2),
        v_mov_k(5, 0),
        v_mov_k(3, 7),
    ];
    shl_wrap_coeff.extend(ds_write_b32(5, 3, 0));
    shl_wrap_coeff.extend(ds_read_b32(4, 2, 0));
    shl_wrap_coeff.extend(store_uav(4));
    assert!(run_meetings(&if_v0_lt_s0(&shl_wrap_coeff), [64, 1, 1], 1).is_none());
    assert_eq!(
        lowered_wave(&if_v0_lt_s0(&shl_wrap_coeff), [64, 1, 1], 1),
        64
    );
}

#[test]
fn valu_carry_scratch_sgpr_divergent_barrier_and_special_const_refused() {
    // VOP3B v_add_co_u32 vdst, s[sdst:sdst+1], src0, src1 (opcode 0x30f).
    let v_add_co_u32 = |vdst: u8, sdst: u8, src0: u16, src1: u16| -> [u32; 2] {
        [
            (0xD4u32 << 24) | (0x30Fu32 << 16) | (u32::from(sdst) << 8) | u32::from(vdst),
            (u32::from(src1) << 9) | u32::from(src0),
        ]
    };

    // 1a. v_add_co_u32 carry-out SGPR (`s2`) MUST NOT fold as `tid * 4 + 4` (v.dst).
    let mut carry_priv = vec![v_lshlrev_k(1, 2, 0)]; // v1 = tid * 4
    carry_priv.extend(v_add_co_u32(2, 2, 257, 132)); // v2 = v1 + 4, s[2:3] = carry
    carry_priv.push(v_mov_s(3, 2)); // v3 = carry lo (0, NOT lane-private!)
    carry_priv.push(v_mov_k(4, 7));
    carry_priv.extend(ds_write_b32(3, 4, 0));
    carry_priv.extend(ds_read_b32(5, 3, 0));
    carry_priv.extend(store_uav(5));
    assert!(run_meetings(&if_v0_lt_s0(&carry_priv), [64, 1, 1], 1).is_none());
    assert_eq!(lowered_wave(&if_v0_lt_s0(&carry_priv), [64, 1, 1], 1), 64);

    // 1b. v_add_co_u32 carry-out SGPR (`s2`) from uniform inputs MUST NOT be treated uniform.
    let mut carry_unif = Vec::new();
    carry_unif.extend(v_add_co_u32(2, 2, 1, 132)); // v2 = s1 + 4, s[2:3] = carry mask
    let mut carry_unif_inner = vec![v_mov_s(3, 2), v_mov_k(4, 7)];
    carry_unif_inner.extend(ds_write_b32(3, 4, 0));
    carry_unif_inner.extend(ds_read_b32(5, 3, 4));
    carry_unif_inner.extend(store_uav(5));
    carry_unif.extend(if_v0_lt_s0(&carry_unif_inner));
    assert!(run_meetings(&carry_unif, [64, 1, 1], 1).is_none());

    // 1c. Primary destination `v2` of v_add_co_u32 (`tid * 4 + 4`) remains lane-private (`32`).
    let mut primary_dst = vec![v_lshlrev_k(1, 2, 0)];
    primary_dst.extend(v_add_co_u32(2, 2, 257, 132));
    primary_dst.push(v_mov_k(4, 7));
    primary_dst.extend(ds_write_b32(2, 4, 0));
    primary_dst.extend(ds_read_b32(5, 2, 0));
    primary_dst.extend(store_uav(5));
    assert!(run_meetings(&if_v0_lt_s0(&primary_dst), [64, 1, 1], 1).is_some());
    assert_eq!(lowered_wave(&if_v0_lt_s0(&primary_dst), [64, 1, 1], 1), 32);

    // 2a. Per-wave scratch_wave_offset SGPR (`rsrc2 & 1 != 0`) MUST NOT be treated as
    // group-uniform even when aligned with -4. With 5 user SGPRs and TGID_X enabled (bit 7),
    // TGID_X is s5 and scratch_wave_offset sits at s6 (untouched by the make_cs prologue).
    // Contrast against TGID_Y (bit 8) at the exact same register s6, which IS group-uniform.
    let mut scratch_body_s6 = vec![0x8707_C406]; // s_and_b32 s7, s6, -4
    let mut scratch_inner_s6 = vec![v_mov_s(2, 7), v_mov_k(3, 9)];
    scratch_inner_s6.extend(ds_write_b32(2, 3, 0));
    scratch_inner_s6.extend(ds_read_b32(4, 2, 4));
    scratch_inner_s6.extend(store_uav(4));
    scratch_body_s6.extend(if_v0_lt_s0(&scratch_inner_s6));
    let mut scratch_native = make_cs(&scratch_body_s6, [64, 1, 1], 1, 16);
    if let StageIo::Cs(cs) = &mut scratch_native.io {
        cs.rsrc2 |= (1 << 7) | 1; // TGID_X in s5, scratch_wave_offset in s6
    }
    {
        let p = ir::build(
            &scratch_native.code,
            scratch_native.wave64,
            scratch_native.vgprs,
        )
        .expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &scratch_native.layout, scratch_native.stage, Some(&st))
            .expect("track");
        let io = io::raise(&p, &scratch_native).expect("io::raise");
        let all = lower::all_lane_blocks(&st).expect("all_lane_blocks");
        let StageIo::Cs(cs) = scratch_native.io else {
            unreachable!();
        };
        assert_eq!(cs.initialized_sgprs(), 7);
        assert!(super::meetings(&p, &st, &io, &res, cs, &all).is_none());
    }
    let mut tgid_native = make_cs(&scratch_body_s6, [64, 1, 1], 1, 16);
    if let StageIo::Cs(cs) = &mut tgid_native.io {
        cs.rsrc2 |= (1 << 7) | (1 << 8); // TGID_X in s5, TGID_Y in s6 (group-uniform)
    }
    {
        let p =
            ir::build(&tgid_native.code, tgid_native.wave64, tgid_native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res =
            resource::track(&p, &tgid_native.layout, tgid_native.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &tgid_native).expect("io::raise");
        let all = lower::all_lane_blocks(&st).expect("all_lane_blocks");
        let StageIo::Cs(cs) = tgid_native.io else {
            unreachable!();
        };
        assert!(super::meetings(&p, &st, &io, &res, cs, &all).is_some());
    }

    // 2b. Uninitialized SGPR `s14` (>= user_sgprs) MUST NOT be treated as group-uniform.
    let mut uninit_body = vec![0x870F_C40E]; // s_and_b32 s15, s14, -4
    let mut uninit_inner = vec![v_mov_s(2, 15), v_mov_k(3, 9)];
    uninit_inner.extend(ds_write_b32(2, 3, 0));
    uninit_inner.extend(ds_read_b32(4, 2, 4));
    uninit_inner.extend(store_uav(4));
    uninit_body.extend(if_v0_lt_s0(&uninit_inner));
    assert!(run_meetings(&uninit_body, [64, 1, 1], 1).is_none());

    // 3a. s_barrier inside `!all` with otherwise-disjoint Refinement A LDS -> MUST refuse.
    let mut bar_disjoint = vec![v_mov_k(2, 0), v_mov_k(3, 7)];
    bar_disjoint.extend(ds_write_b32(2, 3, 0));
    bar_disjoint.push(0xBF8A_0000); // s_barrier
    bar_disjoint.extend(ds_read_b32(4, 2, 4));
    bar_disjoint.extend(store_uav(4));
    assert!(run_meetings(&if_v0_lt_s0(&bar_disjoint), [64, 1, 1], 1).is_none());
    assert_eq!(lowered_wave(&if_v0_lt_s0(&bar_disjoint), [64, 1, 1], 1), 64);

    // 3b. s_barrier inside `!all` with otherwise-lane-private Refinement B LDS -> MUST refuse.
    let mut bar_priv = vec![v_lshlrev_k(2, 2, 0), v_mov_k(3, 7)];
    bar_priv.extend(ds_write_b32(2, 3, 0));
    bar_priv.push(0xBF8A_0000); // s_barrier
    bar_priv.extend(ds_read_b32(4, 2, 0));
    bar_priv.extend(store_uav(4));
    assert!(run_meetings(&if_v0_lt_s0(&bar_priv), [64, 1, 1], 1).is_none());
    assert_eq!(lowered_wave(&if_v0_lt_s0(&bar_priv), [64, 1, 1], 1), 64);

    // 4. Special non-inline SOP const (239 = POPS_EXITING_WAVE_ID) MUST NOT be group-uniform.
    let mut pops_body = vec![
        0xBE82_03EF, // s_mov_b32 s2, 239 (POPS_EXITING_WAVE_ID)
        0x8702_C402, // s_and_b32 s2, s2, -4
    ];
    let mut pops_inner = vec![v_mov_s(2, 2), v_mov_k(3, 9)];
    pops_inner.extend(ds_write_b32(2, 3, 0));
    pops_inner.extend(ds_read_b32(4, 2, 4));
    pops_inner.extend(store_uav(4));
    pops_body.extend(if_v0_lt_s0(&pops_inner));
    assert!(run_meetings(&pops_body, [64, 1, 1], 1).is_none());
}

#[test]
fn write_only_ok_flag_handles_atomics_without_plain_read_and_four_kernels() {
    // 1. Shared-address LDS atomic with NO plain ds_read* in the `!all` region:
    //    default refuses (64); opt-in VICTORY_LDS_WRITE_ONLY_OK=1 on 32-lane host accepts (32);
    //    non-32-lane host keeps refusing even with the opt-in flag set.
    let mut shared_add = vec![v_mov_k(2, 0), v_mov_k(3, 1)];
    shared_add.extend(ds_add_u32(2, 3, 0));
    shared_add.extend(store_uav(3));
    let shared_add = if_v0_lt_s0(&shared_add);

    let mut shared_rtn = vec![v_mov_k(2, 0), v_mov_k(3, 1)];
    shared_rtn.extend(ds_add_rtn_u32(4, 2, 3, 0));
    shared_rtn.extend(store_uav(4));
    let shared_rtn = if_v0_lt_s0(&shared_rtn);

    for kernel in [&shared_add, &shared_rtn] {
        with_write_only_ok(32, false, || {
            assert_eq!(
                run_analyze(kernel, [64, 1, 1], 1),
                Err(super::Refusal::AtomicWithoutPlainRead)
            );
            assert_eq!(lowered_wave(kernel, [64, 1, 1], 1), 64);
        });
        with_write_only_ok(32, true, || {
            assert!(run_analyze(kernel, [64, 1, 1], 1).is_ok());
            assert_eq!(lowered_wave(kernel, [64, 1, 1], 1), 32);
        });
        with_write_only_ok(64, true, || {
            assert_eq!(
                run_analyze(kernel, [64, 1, 1], 1),
                Err(super::Refusal::AtomicWithoutPlainRead)
            );
        });
    }

    // 2. Shared-address LDS atomic WITH an explicit plain ds_read_b32 in the same `!all`
    //    region MUST stay refused (64) even with VICTORY_LDS_WRITE_ONLY_OK=1.
    let mut atomic_plus_read = vec![v_mov_k(2, 0), v_mov_k(3, 1)];
    atomic_plus_read.extend(ds_add_u32(2, 3, 0));
    atomic_plus_read.extend(ds_read_b32(4, 2, 0));
    atomic_plus_read.extend(store_uav(4));
    let atomic_plus_read = if_v0_lt_s0(&atomic_plus_read);
    with_write_only_ok(32, false, || {
        assert_eq!(
            run_analyze(&atomic_plus_read, [64, 1, 1], 1),
            Err(super::Refusal::ReadWriteOverlap)
        );
        assert_eq!(lowered_wave(&atomic_plus_read, [64, 1, 1], 1), 64);
    });
    with_write_only_ok(32, true, || {
        assert_eq!(
            run_analyze(&atomic_plus_read, [64, 1, 1], 1),
            Err(super::Refusal::ReadWriteOverlap)
        );
        assert_eq!(lowered_wave(&atomic_plus_read, [64, 1, 1], 1), 64);
    });

    // 3. Four-kernel lowering matrix:
    //    (a) same-dword write-only: 64 default -> 32 under opt-in flag on 32-lane host (64 on 64-lane)
    let mut same_waw = vec![v_mov_k(2, 0), v_mov_k(3, 1), v_mov_k(4, 2)];
    same_waw.extend(ds_write_b32(2, 3, 0));
    same_waw.extend(ds_write_b32(2, 4, 0));
    same_waw.extend(store_uav(3));
    let same_waw = if_v0_lt_s0(&same_waw);
    with_write_only_ok(32, false, || {
        assert_eq!(
            run_analyze(&same_waw, [64, 1, 1], 1),
            Err(super::Refusal::WriteWriteOverlap)
        );
        assert_eq!(lowered_wave(&same_waw, [64, 1, 1], 1), 64);
    });
    with_write_only_ok(32, true, || {
        assert!(run_analyze(&same_waw, [64, 1, 1], 1).is_ok());
        assert_eq!(lowered_wave(&same_waw, [64, 1, 1], 1), 32);
    });
    with_write_only_ok(64, true, || {
        assert_eq!(
            run_analyze(&same_waw, [64, 1, 1], 1),
            Err(super::Refusal::WriteWriteOverlap)
        );
    });

    //    (b) separate writes: 32 in both modes
    let mut sep_writes = vec![v_mov_k(2, 0), v_mov_k(3, 1), v_mov_k(4, 2)];
    sep_writes.extend(ds_write_b32(2, 3, 0));
    sep_writes.extend(ds_write_b32(2, 4, 4));
    sep_writes.extend(store_uav(3));
    let sep_writes = if_v0_lt_s0(&sep_writes);
    for enabled in [false, true] {
        with_write_only_ok(32, enabled, || {
            assert!(run_analyze(&sep_writes, [64, 1, 1], 1).is_ok());
            assert_eq!(lowered_wave(&sep_writes, [64, 1, 1], 1), 32);
        });
    }

    //    (c) overlapping read + write: 64 in both modes
    let mut overlap_rw = vec![v_mov_k(2, 0), v_mov_k(3, 1)];
    overlap_rw.extend(ds_write_b32(2, 3, 0));
    overlap_rw.extend(ds_read_b32(4, 2, 0));
    overlap_rw.extend(store_uav(4));
    let overlap_rw = if_v0_lt_s0(&overlap_rw);
    for enabled in [false, true] {
        with_write_only_ok(32, enabled, || {
            assert_eq!(
                run_analyze(&overlap_rw, [64, 1, 1], 1),
                Err(super::Refusal::ReadWriteOverlap)
            );
            assert_eq!(lowered_wave(&overlap_rw, [64, 1, 1], 1), 64);
        });
    }

    //    (d) read disjoint from both writes: 32 in both modes
    let mut disjoint_r_ww = vec![v_mov_k(2, 0), v_mov_k(3, 1), v_mov_k(4, 2)];
    disjoint_r_ww.extend(ds_write_b32(2, 3, 0));
    disjoint_r_ww.extend(ds_write_b32(2, 4, 4));
    disjoint_r_ww.extend(ds_read_b32(5, 2, 8));
    disjoint_r_ww.extend(store_uav(5));
    let disjoint_r_ww = if_v0_lt_s0(&disjoint_r_ww);
    for enabled in [false, true] {
        with_write_only_ok(32, enabled, || {
            assert!(run_analyze(&disjoint_r_ww, [64, 1, 1], 1).is_ok());
            assert_eq!(lowered_wave(&disjoint_r_ww, [64, 1, 1], 1), 32);
        });
    }

    // 4. Divergent s_barrier and unhandled ds_nop stay refused even under VICTORY_LDS_WRITE_ONLY_OK=1.
    let mut bar_write = vec![v_mov_k(2, 0), v_mov_k(3, 1)];
    bar_write.extend(ds_write_b32(2, 3, 0));
    bar_write.push(0xBF8A_0000); // s_barrier
    bar_write.extend(store_uav(3));
    let bar_write = if_v0_lt_s0(&bar_write);
    with_write_only_ok(32, true, || {
        assert_eq!(
            run_analyze(&bar_write, [64, 1, 1], 1),
            Err(super::Refusal::DivergentBarrier)
        );
    });

    let mut nop_write = vec![v_mov_k(2, 0), v_mov_k(3, 1)];
    nop_write.extend(ds_enc(0x14, 0, 0, 0, 0, 0, 0)); // ds_nop
    nop_write.extend(ds_write_b32(2, 3, 0));
    nop_write.extend(store_uav(3));
    let nop_write = if_v0_lt_s0(&nop_write);
    with_write_only_ok(32, true, || {
        assert_eq!(
            run_analyze(&nop_write, [64, 1, 1], 1),
            Err(super::Refusal::UnknownDs)
        );
    });
}

#[test]
fn lds_analyze_is_opt_in_and_default_matches_lds_meetings() {
    // Default (VICTORY_LDS_ANALYZE unset) keeps lds_meetings decisions:
    // (a) disjoint read+write in a lane branch stays Wave64 by default,
    //     and recovers Wave32 only when VICTORY_LDS_ANALYZE=1.
    let mut disjoint_rw = vec![v_mov_k(2, 0), v_mov_k(3, 1)];
    disjoint_rw.extend(ds_write_b32(2, 3, 0));
    disjoint_rw.extend(ds_read_b32(4, 2, 4));
    disjoint_rw.extend(store_uav(4));
    let disjoint_rw = if_v0_lt_s0(&disjoint_rw);
    assert_eq!(lowered_wave_with(&disjoint_rw, [64, 1, 1], 1, false), 64);
    assert_eq!(lowered_wave_with(&disjoint_rw, [64, 1, 1], 1, true), 32);

    // (b) shared atomic with no plain read keeps Wave32 under default
    //     lds_meetings, and refuses only when VICTORY_LDS_ANALYZE=1.
    let mut shared_atomic = vec![v_mov_k(2, 0), v_mov_k(3, 1)];
    shared_atomic.extend(ds_add_u32(2, 3, 0));
    shared_atomic.extend(store_uav(3));
    let shared_atomic = if_v0_lt_s0(&shared_atomic);
    assert_eq!(lowered_wave_with(&shared_atomic, [64, 1, 1], 1, false), 32);
    with_write_only_ok(32, false, || {
        assert_eq!(
            run_analyze(&shared_atomic, [64, 1, 1], 1),
            Err(super::Refusal::AtomicWithoutPlainRead)
        );
        assert_eq!(lowered_wave_with(&shared_atomic, [64, 1, 1], 1, true), 64);
    });
}

#[test]
fn unresolved_write_only_region_is_refused_unless_write_only_ok() {
    // Two writes whose masked addresses overlap across lanes 0..31 and 32..63:
    // `lds[(tid & 31) * 4] = 1; lds[((tid + 1) & 31) * 4] = 2`.
    // Neither Refinement A nor B proves them disjoint across host halves.
    let mut inner = vec![
        v_and_kv(2, 31, 0),   // v2 = tid & 31
        v_lshlrev_k(2, 2, 2), // v2 = (tid & 31) * 4
        v_mov_k(3, 1),
        v_add_nc_sv(4, 129, 0), // v4 = tid + 1
        v_and_kv(4, 31, 4),     // v4 = (tid + 1) & 31
        v_lshlrev_k(4, 2, 4),   // v4 = ((tid + 1) & 31) * 4
        v_mov_k(5, 2),
    ];
    inner.extend(ds_write_b32(2, 3, 0));
    inner.extend(ds_write_b32(4, 5, 0));
    inner.extend(store_uav(3));
    let body = if_v0_lt_s0(&inner);

    with_write_only_ok(32, false, || {
        assert_eq!(
            run_analyze(&body, [64, 1, 1], 1),
            Err(super::Refusal::UnresolvedWrite)
        );
        assert_eq!(lowered_wave(&body, [64, 1, 1], 1), 64);
    });
    with_write_only_ok(32, true, || {
        assert!(run_analyze(&body, [64, 1, 1], 1).is_ok());
        assert_eq!(lowered_wave(&body, [64, 1, 1], 1), 32);
    });
}

#[test]
fn eval_val_memoization_handles_shared_doubling_dag_in_linear_time() {
    // 40-step doubling DAG: `v2 = v0; v2 = v2 + v2` x 40. Without memoization
    // `eval_val` would traverse 2^40 paths before stopping; with memoization
    // each SSA value is evaluated once in linear time.
    let mut inner = vec![v_mov_k(3, 1), v_and_kv(2, 1, 0)]; // v2 = tid & 1
    for _ in 0..40 {
        inner.push(v_add_nc_vv(2, 2, 2)); // v2 = v2 + v2
    }
    inner.extend(ds_write_b32(2, 3, 0));
    inner.extend(ds_read_b32(4, 2, 0));
    inner.extend(store_uav(4));
    let body = if_v0_lt_s0(&inner);
    let t0 = std::time::Instant::now();
    assert_eq!(
        run_analyze(&body, [64, 1, 1], 1),
        Err(super::Refusal::ReadWriteOverlap)
    );
    assert!(
        t0.elapsed() < std::time::Duration::from_secs(2),
        "eval_val should stay linear on shared DAGs, took {:?}",
        t0.elapsed()
    );
}
