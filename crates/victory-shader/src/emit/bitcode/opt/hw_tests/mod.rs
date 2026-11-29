//! dxil.dll validation, hardware GPU parity and GPU timestamps of the
//! passes (skipped when there is no SM 6.6 hardware device).

mod lds;
mod parity;

use super::*;
use crate::emit::bitcode::{Bin, Cast, Term, pred};
use crate::emit::host::{Dispatch, Host, Root, View};
use crate::emit::shader::Shader;
use crate::emit::{HostShader, lower, validator, with_shader_opt};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

/// All passes including opt-in `EXT_FOLD | MEM_FWD | LICM | BARRIERS | SPEC_LICM` (without `WIDE`).
const OPT_ALL: u32 = ALL & !WIDE;

fn hw_host() -> Option<Host> {
    match Host::new(false) {
        Ok(h) => Some(h),
        Err(e) => {
            if std::env::var("VICTORY_REQUIRE_HW_GPU").is_ok_and(|v| v == "1") {
                panic!("VICTORY_REQUIRE_HW_GPU=1 but no SM 6.6 hardware GPU: {e}");
            }
            eprintln!("no SM 6.6 hardware device; skipped ({e})");
            None
        }
    }
}

fn validate_dxil(dxil: &[u8]) {
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = dxil.to_vec();
        let ours = copy[4..20].to_vec();
        v.validate(&mut copy).expect("dxil.dll validation failed");
        assert_eq!(copy[4..20], ours[..], "DXIL container hash mismatch");
    }
}

/// Builds a realistic SM 6.6 compute shader with a conditional-entry loop
/// containing loop-invariant CBV loads, heap handle creation, transcendental +
/// algebraic/shift/div-by-pow2/select/zext chains, a dynamic-divisor negative
/// control, and IEEE-754 NaN compare negation.
fn build_loop_licm_fold_cs(
    passes: u32,
    iters: u32,
) -> (HostShader, usize, usize, std::time::Duration) {
    let t0 = std::time::Instant::now();
    let (dxil, inst_count, loop_insts) = with_shader_opt(passes, || {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        s.user_data = 4;
        let ud = s.user_data_handle();
        let (e, i32t, f32t) = (s.entry, s.t.i32, s.t.f32);
        let (k0, k1, k2, k3, k4, k5, k7, k8, k16, k31) = (
            s.m.i32(0),
            s.m.i32(1),
            s.m.i32(2),
            s.m.i32(3),
            s.m.i32(4),
            s.m.i32(5),
            s.m.i32(7),
            s.m.i32(8),
            s.m.i32(16),
            s.m.i32(31),
        );
        let yes = s.m.bool(true);
        let no = s.m.bool(false);
        let tid = s.op(e, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
        let cb0 = s.op(
            e,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            s.t.cbuf_ret,
            59,
            &[ud, k0],
        );
        let seed = s.m.extract(e, cb0, 0);
        let limit = s.m.extract(e, cb0, 1);
        let dyn_div = s.m.extract(e, cb0, 2); // non-zero when loop runs; 0 when limit == 0
        let fbits = s.m.extract(e, cb0, 3);
        let enter = s.m.cmp(e, pred::IUGT, limit, k0);
        let (head, exit) = (s.m.new_block(), s.m.new_block());
        s.m.terminate(e, Term::CondBr(enter, head, exit));

        let i_phi = s.m.phi(head, i32t);
        let acc_phi = s.m.phi(head, i32t);
        let cb_in = s.op(
            head,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            s.t.cbuf_ret,
            59,
            &[ud, k0],
        );
        let s_in = s.m.extract(head, cb_in, 0);
        let base = s.m.bin(head, Bin::Add, tid, s_in);
        let bf = s.m.cast(head, Cast::UiToFp, base, f32t);
        let s1 = s.op(head, "unary.f32", Attr::ReadNone, f32t, 13, &[bf]); // sin
        let c1 = s.op(head, "unary.f32", Attr::ReadNone, f32t, 12, &[bf]); // cos
        let s1_sq = s.m.bin(head, Bin::Mul, s1, s1);
        let c1_sq = s.m.bin(head, Bin::Mul, c1, c1);
        let sc_sum = s.m.bin(head, Bin::Add, s1_sq, c1_sq);
        let sq = s.op(head, "unary.f32", Attr::ReadNone, f32t, 24, &[sc_sum]);
        let inv_bits = s.m.cast(head, Cast::Bitcast, sq, i32t);
        let m8 = s.m.bin(head, Bin::Mul, base, k8);
        let sh = s.m.bin(head, Bin::Shl, m8, k2);
        let d8 = s.m.bin(head, Bin::UDiv, inv_bits, k8);
        let r16 = s.m.bin(head, Bin::URem, d8, k16);
        let a1 = s.m.bin(head, Bin::Add, r16, k3);
        let a2 = s.m.bin(head, Bin::Add, a1, k5);
        let a3 = s.m.bin(head, Bin::Sub, a2, k5);
        let x1 = s.m.bin(head, Bin::Xor, a3, k7);
        let x2 = s.m.bin(head, Bin::Xor, x1, k7);
        let c_lt = s.m.cmp(head, pred::IULT, x2, k16);
        let c_not = s.m.bin(head, Bin::Xor, c_lt, yes);
        let c_mir = s.m.cmp(head, pred::IULE, k16, x2);
        let z = s.m.cast(head, Cast::ZExt, c_mir, i32t);
        let z1 = s.m.bin(head, Bin::And, z, k1);
        let z_ne = s.m.cmp(head, pred::EQ, z1, k0);
        let b_or = s.m.select(head, z_ne, yes, c_not);
        let b_and = s.m.select(head, b_or, c_lt, no);
        let pick = s.m.select(head, b_and, sh, x2);
        let xf = s.m.cast(head, Cast::Bitcast, fbits, f32t);
        let yf = s.m.f32(1.0f32.to_bits());
        let f_lt = s.m.cmp(head, pred::OLT, xf, yf);
        let f_not = s.m.bin(head, Bin::Xor, f_lt, yes);
        let f_sel = s.m.select(head, f_not, k31, k4);
        let safe_in_loop = s.m.bin(head, Bin::UDiv, i_phi, dyn_div);
        let h_uav = s.heap_handle(head, k0, false, false, (11 | 0x1000, 0));
        let _ = h_uav;

        let step = s.m.bin(head, Bin::Add, pick, f_sel);
        let step = s.m.bin(head, Bin::Add, step, safe_in_loop);
        let step = s.m.bin(head, Bin::Xor, step, i_phi);
        let next_acc = s.m.bin(head, Bin::Add, acc_phi, step);
        let next_i = s.m.bin(head, Bin::Add, i_phi, k1);
        let more = s.m.cmp(head, pred::IULT, next_i, limit);
        s.m.terminate(head, Term::CondBr(more, head, exit));
        s.m.set_phi(i_phi, vec![(k0, e), (next_i, head)]);
        s.m.set_phi(acc_phi, vec![(seed, e), (next_acc, head)]);

        let res = s.m.phi(exit, i32t);
        s.m.set_phi(res, vec![(seed, e), (next_acc, head)]);
        let uav = s.heap_handle(exit, k0, false, false, (11 | 0x1000, 0));
        let byte_off = s.m.bin(exit, Bin::Shl, tid, k2);
        let undef = s.m.undef(i32t);
        let mask1 = s.m.i8(1);
        s.op(
            exit,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[uav, byte_off, undef, res, undef, undef, undef, mask1, k4],
        );
        s.m.terminate(exit, Term::Ret);
        let module_passes = passes & MODULE;
        if module_passes != 0 {
            s.m.optimise(module_passes);
        }
        let insts = s.m.census().counts[0] as usize;
        let loop_insts = s.m.blocks[head].body.len();
        let dxil = with_shader_opt(0, || s.finish());
        let _ = iters;
        (dxil, insts, loop_insts)
    });
    let elapsed = t0.elapsed();
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil,
        user_data: (0..4)
            .map(|d| crate::emit::UserData {
                index: d,
                slot: 0,
                root: RootType::Constants,
                dword: d,
            })
            .collect(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
    };
    (shader, inst_count, loop_insts, elapsed)
}

/// Builds an SM 6.6 LDS + redundant barrier + non-aliasing UAV store compute shader.
fn build_lds_barrier_cs(passes: u32) -> (HostShader, usize, usize, std::time::Duration) {
    let t0 = std::time::Instant::now();
    let (dxil, inst_count, loop_insts) = with_shader_opt(passes, || {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        s.user_data = 4;
        s.lds_dwords = 64;
        let ud = s.user_data_handle();
        let lds = s.lds();
        let (e, i32t, void) = (s.entry, s.t.i32, s.t.void);
        let (k0, k1, k2, k4, k9, k11, k63, k80) = (
            s.m.i32(0),
            s.m.i32(1),
            s.m.i32(2),
            s.m.i32(4),
            s.m.i32(9),
            s.m.i32(11),
            s.m.i32(63),
            s.m.i32(80),
        );
        let tid = s.op(e, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
        let lane = s.m.bin(e, Bin::And, tid, k63);
        let cb0 = s.op(
            e,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            s.t.cbuf_ret,
            59,
            &[ud, k0],
        );
        let k = s.m.extract(e, cb0, 0);
        let iters = s.m.extract(e, cb0, 1);
        let uav = s.heap_handle(e, k0, false, false, (11 | 0x1000, 0));
        let undef = s.m.undef(i32t);
        let mask1 = s.m.i8(1);

        let (head, exit) = (s.m.new_block(), s.m.new_block());
        s.m.terminate(e, Term::Br(head));
        let i_phi = s.m.phi(head, i32t);
        let acc_phi = s.m.phi(head, i32t);
        let my_ptr = s.m.element(head, lds, lane);
        let peer = s.m.bin(head, Bin::Xor, lane, k1);
        let peer_ptr = s.m.element(head, lds, peer);
        let val1 = s.m.bin(head, Bin::Add, acc_phi, k);
        let val2 = s.m.bin(head, Bin::Add, val1, lane);
        s.m.store(head, my_ptr, val1);
        s.m.store(head, my_ptr, val2);
        let self_fwd = s.m.load(head, my_ptr);
        s.op(head, "barrier", Attr::NoDuplicate, void, 80, &[k11]);
        let mix = s.m.bin(head, Bin::Xor, self_fwd, i_phi);
        s.op(head, "barrier", Attr::NoDuplicate, void, 80, &[k9]);
        s.op(head, "barrier", Attr::NoDuplicate, void, 80, &[k9]);
        let neighbor = s.m.load(head, peer_ptr);
        s.op(head, "barrier", Attr::NoDuplicate, void, 80, &[k9]);
        let next_acc = s.m.bin(head, Bin::Add, mix, neighbor);
        let next_i = s.m.bin(head, Bin::Add, i_phi, k1);
        let more = s.m.cmp(head, pred::IULT, next_i, iters);
        s.m.terminate(head, Term::CondBr(more, head, exit));
        s.m.set_phi(i_phi, vec![(k0, e), (next_i, head)]);
        s.m.set_phi(acc_phi, vec![(tid, e), (next_acc, head)]);

        let byte_off = s.m.bin(exit, Bin::Shl, tid, k2);
        s.op(
            exit,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[
                uav, byte_off, undef, next_acc, undef, undef, undef, mask1, k4,
            ],
        );
        let _ = k80;
        s.m.terminate(exit, Term::Ret);
        let module_passes = passes & MODULE;
        if module_passes != 0 {
            s.m.optimise(module_passes);
        }
        let insts = s.m.census().counts[0] as usize;
        let loop_insts = s.m.blocks[head].body.len();
        let dxil = with_shader_opt(0, || s.finish());
        (dxil, insts, loop_insts)
    });
    let elapsed = t0.elapsed();
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil,
        user_data: (0..4)
            .map(|d| crate::emit::UserData {
                index: d,
                slot: 0,
                root: RootType::Constants,
                dword: d,
            })
            .collect(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
    };
    (shader, inst_count, loop_insts, elapsed)
}

/// Lowers a synthetic RDNA2/GFX10 compute loop shader (with loop-invariant
/// VALU arithmetic, selects, and UAV store) using `passes`.
fn build_gfx10_loop_cs(passes: u32) -> (HostShader, std::time::Duration) {
    let words: [u32; 22] = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xBE8C_0380, // s_mov_b32 s12, 0 (i = 0)
        0xBE8D_0301, // s_mov_b32 s13, s1 (iters)
        0x7E04_0280, // v_mov_b32 v2, 0 (acc = 0)
        // loop body (pc = 6):
        0x4A06_0000, // v_add_nc_u32 v3, s0, v0
        0x3406_0683, // v_lshlrev_b32 v3, 3, v3
        0x4A06_0687, // v_add_nc_u32 v3, 7, v3
        0x3A08_0685, // v_xor_b32 v4, 5, v3
        0x3A08_0885, // v_xor_b32 v4, 5, v4
        0x4A04_0902, // v_add_nc_u32 v2, v2, v4
        0x4A04_040C, // v_add_nc_u32 v2, s12, v2
        0x800C_810C, // s_add_u32 s12, s12, 1
        0xBF0A_0D0C, // s_cmp_lt_u32 s12, s13
        0xBF85_FFF6, // s_cbranch_scc1 -10 (back to pc=6)
        // exit:
        0x340A_0082, // v_lshlrev_b32 v5, 2, v0
        0xE070_1000,
        0x8002_0205, // buffer_store_dword v2, v5, s[8:11], 0 offen
        0xBF81_0000, // s_endpgm
        0xBF81_0000, // padding
        0xBF81_0000,
    ];
    let code: Vec<u8> = words[..20].iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 6,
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
            rsrc2: 5 << 1,
            threads: [32, 1, 1],
        }),
        code,
    };
    let t0 = std::time::Instant::now();
    let lowered = with_shader_opt(passes, || {
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res =
            resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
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
        .expect("lower")
    });
    let elapsed = t0.elapsed();
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
    };
    (shader, elapsed)
}

/// Executes a compute pipeline with D3D12 hardware GPU timestamp queries and
/// returns `(uav_output_first_run, median_gpu_us)`.
#[allow(clippy::too_many_arguments)]
fn dispatch_timed(
    host: &Host,
    shader: &HostShader,
    root_consts: &[u32],
    uav_dwords: u32,
    extra_srvs: usize,
    groups: [u32; 3],
    warmups: usize,
    samples: usize,
) -> Result<(Vec<u32>, f64), String> {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::Interface;

    let err = |e: windows::core::Error| e.message().to_string();
    let (root, pso) = host.compute_pipeline(shader)?;
    let dev = &host.device;
    // SAFETY: standard D3D12 resource/command/query lifetime management;
    // GPU completion is fenced before every map/readback.
    unsafe {
        let queue: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .map_err(err)?;
        let freq = queue.GetTimestampFrequency().map_err(err)?;
        let alloc: ID3D12CommandAllocator = dev
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .map_err(err)?;
        let list: ID3D12GraphicsCommandList = dev
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, &pso)
            .map_err(err)?;
        list.Close().map_err(err)?;

        let make_buf = |heap: D3D12_HEAP_TYPE, bytes: u64, flags, state| {
            let mut r: Option<ID3D12Resource> = None;
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            };
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: heap,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut r,
            )
            .map_err(err)?;
            r.ok_or_else(|| "no buffer".to_owned())
        };

        let uav_bytes = u64::from(uav_dwords) * 4;
        let uav = make_buf(
            D3D12_HEAP_TYPE_DEFAULT,
            uav_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )?;
        let uav_rb = make_buf(
            D3D12_HEAP_TYPE_READBACK,
            uav_bytes,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )?;
        let ts_rb = make_buf(
            D3D12_HEAP_TYPE_READBACK,
            16,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )?;
        let view_heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: (extra_srvs + 1) as u32,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                ..Default::default()
            })
            .map_err(err)?;
        let inc =
            dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let mut cpu = view_heap.GetCPUDescriptorHandleForHeapStart();
        let mut keep_srvs = Vec::with_capacity(extra_srvs);
        for _ in 0..extra_srvs {
            let srv = make_buf(
                D3D12_HEAP_TYPE_UPLOAD,
                256,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )?;
            let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_UNKNOWN,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: 0,
                        NumElements: 32,
                        StructureByteStride: 4,
                        Flags: D3D12_BUFFER_SRV_FLAG_NONE,
                    },
                },
            };
            dev.CreateShaderResourceView(&srv, Some(&srv_desc), cpu);
            cpu.ptr += inc;
            keep_srvs.push(srv);
        }
        let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: uav_dwords,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        dev.CreateUnorderedAccessView(&uav, None, Some(&uav_desc), cpu);
        let _ = &keep_srvs;
        let mut qheap: Option<ID3D12QueryHeap> = None;
        dev.CreateQueryHeap(
            &D3D12_QUERY_HEAP_DESC {
                Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                Count: 2,
                NodeMask: 0,
            },
            &mut qheap,
        )
        .map_err(err)?;
        let qheap = qheap.ok_or_else(|| "no query heap".to_owned())?;
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(err)?;
        let mut fence_val = 0u64;
        let mut times_us = Vec::with_capacity(samples);
        let mut first_out = Vec::new();
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            ud[u.index as usize] = match (u.root, u.slot) {
                (RootType::Constants, 0) => root_consts[u.dword as usize],
                (RootType::Table, _) => 0,
                _ => 0,
            };
        }

        for run_idx in 0..(warmups + samples) {
            alloc.Reset().map_err(err)?;
            list.Reset(&alloc, &pso).map_err(err)?;
            list.SetDescriptorHeaps(&[Some(view_heap.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
            list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            list.Dispatch(groups[0], groups[1], groups[2]);
            list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            list.ResolveQueryData(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &ts_rb, 0);
            if run_idx == 0 {
                let barrier = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(
                            D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: std::mem::transmute_copy(&uav),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                            },
                        ),
                    },
                };
                list.ResourceBarrier(&[barrier]);
                list.CopyBufferRegion(&uav_rb, 0, &uav, 0, uav_bytes);
                let back = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(
                            D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: std::mem::transmute_copy(&uav),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                                StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            },
                        ),
                    },
                };
                list.ResourceBarrier(&[back]);
            }
            list.Close().map_err(err)?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(err)?)]);
            fence_val += 1;
            queue.Signal(&fence, fence_val).map_err(err)?;
            while fence.GetCompletedValue() < fence_val {
                if let Err(e) = dev.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {}", err(e)));
                }
                std::thread::yield_now();
            }
            if run_idx == 0 {
                let mut p = std::ptr::null_mut();
                uav_rb.Map(0, None, Some(&mut p)).map_err(err)?;
                first_out =
                    std::slice::from_raw_parts(p.cast::<u32>(), uav_dwords as usize).to_vec();
                uav_rb.Unmap(0, None);
            }
            if run_idx >= warmups {
                let mut p = std::ptr::null_mut();
                ts_rb.Map(0, None, Some(&mut p)).map_err(err)?;
                let ts = *p.cast::<[u64; 2]>();
                ts_rb.Unmap(0, None);
                let us = (ts[1].saturating_sub(ts[0]) as f64) * 1e6 / (freq as f64);
                times_us.push(us);
            }
        }
        times_us.sort_by(|a, b| a.total_cmp(b));
        let median = times_us[times_us.len() / 2];
        Ok((first_out, median))
    }
}
