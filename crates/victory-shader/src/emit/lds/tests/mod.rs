//! Programs built from raw GFX10 words, and what the analysis says of them.

mod disjoint;
mod lane_private;
mod regions;

use super::super::lower;
use super::lane_private::region_lane_private;
use super::{Access, Kind, Refusal, ResolvedAddr, meetings};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

fn make_cs(body: &[u32], threads: [u32; 3], lds_blocks: u32, extra_vgprs: u16) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380,                          // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2, // s_load_dwordx4 s[8:11], s[4:5], 0
        125 << 25,
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    let thread_id_bits = if threads[2] > 1 {
        2
    } else if threads[1] > 1 {
        1
    } else {
        0
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16.max(extra_vgprs),
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: (5 << 1) | (thread_id_bits << 11) | (lds_blocks << 15),
            threads,
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn lowered_wave_with(body: &[u32], threads: [u32; 3], lds_blocks: u32, analyze_on: bool) -> u32 {
    let native = make_cs(body, threads, lds_blocks, 16);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered = super::with_lds_analyze(analyze_on, || {
        lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
    });
    lower::TEST_HOST_WAVE.set(was);
    lowered.expect("lower").wave_size.unwrap_or(64)
}

fn lowered_wave(body: &[u32], threads: [u32; 3], lds_blocks: u32) -> u32 {
    lowered_wave_with(body, threads, lds_blocks, true)
}

fn run_meetings(body: &[u32], threads: [u32; 3], lds_blocks: u32) -> Option<Vec<(bool, bool)>> {
    run_analyze(body, threads, lds_blocks).ok()
}

fn run_analyze(
    body: &[u32],
    threads: [u32; 3],
    lds_blocks: u32,
) -> Result<Vec<(bool, bool)>, super::Refusal> {
    let native = make_cs(body, threads, lds_blocks, 16);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let all = lower::all_lane_blocks(&st).expect("all_lane_blocks");
    let StageIo::Cs(cs) = native.io else {
        unreachable!();
    };
    super::analyze(&p, &st, &io, &res, cs, &all)
}

fn with_write_only_ok<T>(host_wave: u32, enabled: bool, f: impl FnOnce() -> T) -> T {
    let prev_wave = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let prev_flag = super::TEST_LDS_WRITE_ONLY_OK.replace(Some(enabled));
    let out = f();
    super::TEST_LDS_WRITE_ONLY_OK.set(prev_flag);
    lower::TEST_HOST_WAVE.set(prev_wave);
    out
}

// Wrap a divergent branch around `inner_words` (`if (v0 < s0) { ... }`).
fn if_v0_lt_s0(inner: &[u32]) -> Vec<u32> {
    let skip = inner.len() as u32; // jump past inner directly to restore EXEC
    let mut out = vec![
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | skip,
    ];
    out.extend_from_slice(inner);
    out.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    out
}

// DS instruction encoders (GFX10 64-bit VDS encoding: top 6 bits = 0x36).
fn ds_enc(op: u8, off0: u8, off1: u8, addr: u8, data0: u8, data1: u8, vdst: u8) -> [u32; 2] {
    let w0 = (0x36u32 << 26) | (u32::from(op) << 18) | (u32::from(off1) << 8) | u32::from(off0);
    let w1 = (u32::from(vdst) << 24)
        | (u32::from(data1) << 16)
        | (u32::from(data0) << 8)
        | u32::from(addr);
    [w0, w1]
}

fn ds_write_b32(addr: u8, data: u8, off: u16) -> [u32; 2] {
    ds_enc(0x0d, off as u8, (off >> 8) as u8, addr, data, 0, 0)
}
fn ds_read_b32(vdst: u8, addr: u8, off: u16) -> [u32; 2] {
    ds_enc(0x36, off as u8, (off >> 8) as u8, addr, 0, 0, vdst)
}
fn ds_write_b64(addr: u8, data: u8, off: u16) -> [u32; 2] {
    ds_enc(0x4d, off as u8, (off >> 8) as u8, addr, data, 0, 0)
}
fn ds_read_b64(vdst: u8, addr: u8, off: u16) -> [u32; 2] {
    ds_enc(0x76, off as u8, (off >> 8) as u8, addr, 0, 0, vdst)
}
fn ds_write_b128(addr: u8, data: u8, off: u16) -> [u32; 2] {
    ds_enc(0xdf, off as u8, (off >> 8) as u8, addr, data, 0, 0)
}
fn ds_read_b128(vdst: u8, addr: u8, off: u16) -> [u32; 2] {
    ds_enc(0xff, off as u8, (off >> 8) as u8, addr, 0, 0, vdst)
}
fn ds_write_b8(addr: u8, data: u8, off: u16) -> [u32; 2] {
    ds_enc(0x1e, off as u8, (off >> 8) as u8, addr, data, 0, 0)
}
fn ds_read_u8(vdst: u8, addr: u8, off: u16) -> [u32; 2] {
    ds_enc(0x3a, off as u8, (off >> 8) as u8, addr, 0, 0, vdst)
}
fn ds_read2_b32(vdst: u8, addr: u8, off0: u8, off1: u8) -> [u32; 2] {
    ds_enc(0x37, off0, off1, addr, 0, 0, vdst)
}
fn ds_write2_b32(addr: u8, data0: u8, data1: u8, off0: u8, off1: u8) -> [u32; 2] {
    ds_enc(0x0e, off0, off1, addr, data0, data1, 0)
}
fn ds_read2st64_b32(vdst: u8, addr: u8, off0: u8, off1: u8) -> [u32; 2] {
    ds_enc(0x38, off0, off1, addr, 0, 0, vdst)
}
fn ds_add_rtn_u32(vdst: u8, addr: u8, data: u8, off: u16) -> [u32; 2] {
    ds_enc(0x20, off as u8, (off >> 8) as u8, addr, data, 0, vdst)
}
fn ds_cmpst_rtn_b32(vdst: u8, addr: u8, cmp: u8, data: u8, off: u16) -> [u32; 2] {
    ds_enc(0x30, off as u8, (off >> 8) as u8, addr, cmp, data, vdst)
}
fn ds_add_u32(addr: u8, data: u8, off: u16) -> [u32; 2] {
    ds_enc(0x00, off as u8, (off >> 8) as u8, addr, data, 0, 0)
}

// VOP1 v_mov_b32 (op 1 -> bit 9 = 0x0200):
fn v_mov_k(vdst: u8, k: u8) -> u32 {
    0x7E00_0200 | (u32::from(vdst) << 17) | u32::from(128 + k)
}
fn v_mov_lit(vdst: u8, lit: u32) -> [u32; 2] {
    [0x7E00_02FF | (u32::from(vdst) << 17), lit]
}
fn v_mov_s(vdst: u8, sgpr: u8) -> u32 {
    0x7E00_0200 | (u32::from(vdst) << 17) | u32::from(sgpr)
}
// v_lshlrev_b32 vdst, shift(const), vsrc -> 0x3400_0000 | (vdst << 17) | (vsrc << 9) | (128 + shift)
fn v_lshlrev_k(vdst: u8, shift: u8, vsrc: u8) -> u32 {
    0x3400_0000 | (u32::from(vdst) << 17) | (u32::from(vsrc) << 9) | u32::from(128 + shift)
}
// v_add_nc_u32 vdst, src0_s_or_const, vsrc1 -> 0x4A00_0000 | (vdst << 17) | (vsrc1 << 9) | src0
fn v_add_nc_sv(vdst: u8, src0: u8, vsrc1: u8) -> u32 {
    0x4A00_0000 | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0)
}
fn v_add_nc_vv(vdst: u8, vsrc0: u8, vsrc1: u8) -> u32 {
    0x4A00_0000 | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | (256 + u32::from(vsrc0))
}
fn v_add_nc_lit(vdst: u8, lit: u32, vsrc1: u8) -> [u32; 2] {
    [
        0x4A00_00FF | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9),
        lit,
    ]
}
// v_xor_b32 vdst, src0_const, vsrc1 -> 0x3A00_0000
fn v_xor_kv(vdst: u8, k: u8, vsrc1: u8) -> u32 {
    0x3A00_0000 | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(128 + k)
}
// v_and_b32 vdst, src0_const, vsrc1 -> 0x3600_0000
fn v_and_kv(vdst: u8, k: u8, vsrc1: u8) -> u32 {
    0x3600_0000 | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(128 + k)
}
// v_or_b32 vdst, src0_const, vsrc1 -> 0x3800_0000
fn v_or_kv(vdst: u8, k: u8, vsrc1: u8) -> u32 {
    0x3800_0000 | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(128 + k)
}
// v_mul_u32_u24 vdst, src0_const, vsrc1 -> 0x1600_0000
fn v_mul24_kv(vdst: u8, k: u8, vsrc1: u8) -> u32 {
    0x1600_0000 | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(128 + k)
}
// v_mul_lo_u32 vdst, src0_lit, vsrc1 -> VOP3 op 0x169
fn v_mul_lo_lit(vdst: u8, lit: u32, vsrc1: u8) -> [u32; 3] {
    [
        (0xD5u32 << 24) | (0x169u32 << 16) | u32::from(vdst),
        ((256 + u32::from(vsrc1)) << 9) | 0xFF,
        lit,
    ]
}
// v_mbcnt_lo_u32_b32 vdst, -1(193), 0(128) -> VOP3 op 0x365
fn v_mbcnt_lo_init(vdst: u8) -> [u32; 2] {
    [
        (0xD4u32 << 24) | (0x365u32 << 16) | u32::from(vdst),
        (128 << 9) | 193,
    ]
}
// v_mbcnt_hi_u32_b32 vdst, -1(193), vsrc -> VOP3 op 0x366
fn v_mbcnt_hi(vdst: u8, vsrc: u8) -> [u32; 2] {
    [
        (0xD4u32 << 24) | (0x366u32 << 16) | u32::from(vdst),
        ((256 + u32::from(vsrc)) << 9) | 193,
    ]
}
fn store_uav(vdata: u8) -> [u32; 2] {
    [
        0x38u32 << 26 | 0x1Cu32 << 18,
        0x80u32 << 24 | 2u32 << 16 | (u32::from(vdata) << 8),
    ]
}
