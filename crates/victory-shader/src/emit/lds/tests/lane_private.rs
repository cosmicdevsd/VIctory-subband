use super::*;

#[test]
fn atomics_are_rmw_and_require_lane_privacy() {
    // Returning atomic at shared address 0 -> self-RMW conflict -> MUST refuse.
    let mut shared_rtn = vec![v_mov_k(2, 0), v_mov_k(3, 1)];
    shared_rtn.extend(ds_add_rtn_u32(4, 2, 3, 0));
    shared_rtn.extend(store_uav(4));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&shared_rtn), [64, 1, 1], 1), 64);

    // Non-returning atomic ds_add_u32 + ds_write_b32 at shared address -> RMW -> MUST refuse.
    let mut shared_add = vec![v_mov_k(2, 0), v_mov_k(3, 1)];
    shared_add.extend(ds_add_u32(2, 3, 0));
    shared_add.extend(store_uav(3));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&shared_add), [64, 1, 1], 1), 64);

    // ds_cmpst_rtn_b32 at shared address 0 -> MUST refuse.
    let mut shared_cmp = vec![v_mov_k(2, 0), v_mov_k(3, 1), v_mov_k(4, 2)];
    shared_cmp.extend(ds_cmpst_rtn_b32(5, 2, 3, 4, 0));
    shared_cmp.extend(store_uav(5));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&shared_cmp), [64, 1, 1], 1), 64);

    // ds_add_rtn_u32 inside thread's private slot (tid * 4) -> ACCEPTED!
    let mut priv_rtn = vec![v_lshlrev_k(2, 2, 0), v_mov_k(3, 1)];
    priv_rtn.extend(ds_add_rtn_u32(4, 2, 3, 0));
    priv_rtn.extend(store_uav(4));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&priv_rtn), [64, 1, 1], 1), 32);
}

#[test]
fn lane_private_slots_bounds_masks_and_2d() {
    // Valid 8-byte per-thread slot: tid * 8, writes [0..4), reads [4..8) via |4 and +4.
    let mut valid_slot = vec![v_lshlrev_k(2, 3, 0), v_mov_k(3, 7)];
    valid_slot.push(v_or_kv(4, 4, 2)); // (tid << 3) | 4 == tid * 8 + 4
    valid_slot.extend(ds_write_b32(2, 3, 0));
    valid_slot.extend(ds_write_b32(4, 3, 0));
    valid_slot.extend(ds_read_b32(5, 2, 4));
    valid_slot.extend(store_uav(5));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&valid_slot), [64, 1, 1], 2), 32);

    // Stride < width: tid * 4 with b64 (width 8 > stride 4) -> MUST refuse.
    let mut narrow_stride = vec![v_lshlrev_k(2, 2, 0), v_mov_k(4, 1), v_mov_k(5, 2)];
    narrow_stride.extend(ds_write_b64(2, 4, 0));
    narrow_stride.extend(ds_read_b64(6, 2, 0));
    narrow_stride.extend(store_uav(6));
    assert_eq!(
        lowered_wave(&if_v0_lt_s0(&narrow_stride), [64, 1, 1], 2),
        64
    );

    // Cross-lane XOR mask (tid ^ 1) * 4 paired with tid * 4 -> MUST refuse.
    let mut xor_lane = vec![
        v_lshlrev_k(2, 2, 0),
        v_xor_kv(3, 1, 0),
        v_lshlrev_k(3, 2, 3),
        v_mov_k(4, 9),
    ];
    xor_lane.extend(ds_write_b32(2, 4, 0));
    xor_lane.extend(ds_read_b32(5, 3, 0));
    xor_lane.extend(store_uav(5));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&xor_lane), [64, 1, 1], 1), 64);

    // Cross-lane neighbor read (tid + 1) * 4 with stride 4 -> MUST refuse.
    let mut neighbor = vec![v_lshlrev_k(2, 2, 0), v_mov_k(3, 9)];
    neighbor.extend(ds_write_b32(2, 3, 0));
    neighbor.extend(ds_read_b32(4, 2, 4));
    neighbor.extend(store_uav(4));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&neighbor), [64, 1, 1], 1), 64);

    // Lane alias tid & 7 when group=64 -> MUST refuse.
    let mut masked_tid = vec![v_and_kv(2, 7, 0), v_lshlrev_k(2, 2, 2), v_mov_k(3, 9)];
    masked_tid.extend(ds_write_b32(2, 3, 0));
    masked_tid.extend(ds_read_b32(4, 2, 0));
    masked_tid.extend(store_uav(4));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&masked_tid), [64, 1, 1], 1), 64);

    // 2D threadgroup [8, 8, 1]: valid (tid_y * 8 + tid_x) * 4 -> ACCEPTED;
    // invalid tid_x * 4 (ignores tid_y!) -> REFUSED.
    let mut two_d_ok = vec![
        v_lshlrev_k(2, 3, 1), // v2 = tid_y * 8
        v_add_nc_vv(2, 0, 2), // v2 = tid_x + tid_y * 8
        v_lshlrev_k(2, 2, 2), // v2 *= 4
        v_mov_k(3, 5),
    ];
    two_d_ok.extend(ds_write_b32(2, 3, 0));
    two_d_ok.extend(ds_read_b32(4, 2, 0));
    two_d_ok.extend(store_uav(4));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&two_d_ok), [8, 8, 1], 1), 32);

    let mut two_d_bad = vec![v_lshlrev_k(2, 2, 0), v_mov_k(3, 5)];
    two_d_bad.extend(ds_write_b32(2, 3, 0));
    two_d_bad.extend(ds_read_b32(4, 2, 0));
    two_d_bad.extend(store_uav(4));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&two_d_bad), [8, 8, 1], 1), 64);
}

#[test]
fn mbcnt_half_only_is_refused_full_pair_is_lane_private() {
    // Half mbcnt only (`v_mbcnt_lo(-1, 0)`): lanes 32..63 all read 32 -> MUST refuse!
    let mut half = Vec::new();
    half.extend(v_mbcnt_lo_init(2));
    half.push(v_lshlrev_k(2, 2, 2));
    half.push(v_mov_k(3, 1));
    half.extend(ds_write_b32(2, 3, 0));
    half.extend(ds_read_b32(4, 2, 0));
    half.extend(store_uav(4));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&half), [64, 1, 1], 1), 64);

    // Full console_lane (`lo(-1, 0)` + `hi(-1, lo)`): group=64 -> ACCEPTED as Wave32!
    let mut full = Vec::new();
    full.extend(v_mbcnt_lo_init(2));
    full.extend(v_mbcnt_hi(2, 2));
    full.push(v_lshlrev_k(2, 2, 2));
    full.push(v_mov_k(3, 1));
    full.extend(ds_write_b32(2, 3, 0));
    full.extend(ds_read_b32(4, 2, 0));
    full.extend(store_uav(4));
    assert_eq!(lowered_wave(&if_v0_lt_s0(&full), [64, 1, 1], 1), 32);

    // Full console_lane on group=128 (two waves share lanes 0..63!) -> MUST refuse!
    assert_eq!(lowered_wave(&if_v0_lt_s0(&full), [128, 1, 1], 1), 64);
}
