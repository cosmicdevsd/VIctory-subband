//! Shared-memory barriers and wave-ordered LDS on the GPU.

use super::*;
use crate::emit::bitcode::{Bin, Op, Term, pred};

#[test]
fn split_lds_wave32_read_after_read_barrier_coalescing_and_parity() {
    let _one = crate::emit::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let dump_lds_pattern = |container: &[u8]| -> Option<String> {
        let dxc = match std::env::var_os("VICTORY_PC_DXC") {
            Some(p) => std::path::PathBuf::from(p),
            None => validator::Validator::default_path()?.with_file_name("dxc.exe"),
        };
        if !dxc.exists() {
            return None;
        }
        let file = std::env::temp_dir().join(format!(
            "victory-rar-{}-{:?}.dxil",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&file, container).ok()?;
        let out = std::process::Command::new(dxc)
            .arg("-dumpbin")
            .arg(&file)
            .output()
            .ok()?;
        let _ = std::fs::remove_file(&file);
        assert!(
            out.status.success(),
            "dxc -dumpbin failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8_lossy(&out.stdout);
        Some(
            text.lines()
                .filter_map(|line| {
                    let t = line.trim_start();
                    if t.contains("call void @dx.op.barrier(") {
                        Some('B')
                    } else if line.contains("load i32, i32 addrspace(3)*") {
                        Some('R')
                    } else if t.starts_with("store i32") && line.contains("addrspace(3)*") {
                        Some('W')
                    } else if t.contains("atomicrmw ") && line.contains("addrspace(3)*") {
                        Some('A')
                    } else {
                        None
                    }
                })
                .collect(),
        )
    };

    let lower_split_lds_cs = |body: &[u32], passes: u32| -> HostShader {
        let mut words = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
            125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
        ];
        words.extend_from_slice(body);
        words.push(0xBF81_0000); // s_endpgm
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 16,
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
                rsrc2: (5 << 1) | (1 << 15), // 5 user SGPRs + 64 dwords LDS
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let lowered = with_shader_opt(passes, || {
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            let st = structure::structure(&p).expect("structure");
            let res = resource::track(&p, &native.layout, native.stage, Some(&st))
                .expect("resource::track");
            let io = io::raise(&p, &native).expect("io::raise");
            let was = lower::TEST_HOST_WAVE.replace(Some(32));
            let res_lower = lower::lower(&lower::Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: Vec::new(),
                outputs: Vec::new(),
                prims: Vec::new(),
                mesh_stride: 0,
            });
            lower::TEST_HOST_WAVE.set(was);
            res_lower.expect("lower split_lds Wave32")
        });
        assert_eq!(
            lowered.wave_size,
            Some(32),
            "expected Wave32 split_lds lowering"
        );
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
        validate_dxil(&shader.dxil);
        shader
    };

    let rar_words: [u32; 20] = [
        0x3404_0082, // v2 = t * 4
        0x3A06_00A0, // v3 = t ^ 32
        0x3406_0682, // v3 = (t ^ 32) * 4
        0xD834_0000,
        0x0000_0002, // ds_write_b32 v2, v0
        0xD8D8_0000,
        0x0400_0003, // ds_read_b32 v4, v3
        0xD8D8_0000,
        0x0500_0002, // ds_read_b32 v5, v2
        0x4A0E_0899, // v7 = v4 + 25
        0xD834_0000,
        0x0000_0702, // ds_write_b32 v2, v7
        0xD8D8_0000,
        0x0600_0003, // ds_read_b32 v6, v3
        0xE070_1000,
        0x8002_0402, // out[t] = v4
        0xE070_1100,
        0x8002_0502, // out[64 + t] = v5
        0xE070_1200,
        0x8002_0602, // out[128 + t] = v6
    ];
    let mut alu_between_words = rar_words.to_vec();
    alu_between_words.insert(7, 0x7E10_0287);

    let rar_end_words: [u32; 13] = [
        0x3404_0082,
        0x3A06_00A0,
        0x3406_0682,
        0xD834_0000,
        0x0000_0002,
        0xD8D8_0000,
        0x0400_0003,
        0xD8D8_0000,
        0x0500_0002,
        0xE070_1000,
        0x8002_0402,
        0xE070_1100,
        0x8002_0502,
    ];

    let neg_wrwr_words: [u32; 16] = [
        0x3404_0082,
        0x3A06_00A0,
        0x3406_0682,
        0xD834_0000,
        0x0000_0002,
        0xD8D8_0000,
        0x0400_0003,
        0x4A0E_0899,
        0xD834_0000,
        0x0000_0702,
        0xD8D8_0000,
        0x0600_0003,
        0xE070_1000,
        0x8002_0402,
        0xE070_1200,
        0x8002_0602,
    ];

    let neg_atomic_words: [u32; 16] = [
        0x3404_0082,
        0x3A06_00A0,
        0x3406_0682,
        0x7E10_0287,
        0xD834_0000,
        0x0000_0002,
        0xD8D8_0000,
        0x0400_0003,
        0xD800_0000,
        0x0000_0802,
        0xD8D8_0000,
        0x0500_0002,
        0xE070_1000,
        0x8002_0402,
        0xE070_1100,
        0x8002_0502,
    ];

    let mut neg_uav_load_words = rar_words.to_vec();
    neg_uav_load_words.splice(7..7, [0xE030_1000, 0x8002_0802]);

    let forced_warp = std::env::var("VICTORY_WARP").is_ok_and(|v| v == "1");
    let hw = hw_host();
    let warp = Host::new(true).ok();

    let check_192 = |out: &[u32], ctx: &str| {
        for t in 0..64u32 {
            let i = t as usize;
            assert_eq!(
                [out[i], out[64 + i], out[128 + i]],
                [t ^ 32, t, t + 25],
                "{ctx}, thread {t}"
            );
        }
    };

    for (label, body, unopt_pat, opt_pat) in [
        (
            "adjacent_rar",
            rar_words.as_slice(),
            "BWBRBRBWBR",
            "BWBRRBWBR",
        ),
        (
            "pure_alu_between_reads",
            alu_between_words.as_slice(),
            "BWBRBRBWBR",
            "BWBRRBWBR",
        ),
        (
            "rar_before_ret",
            rar_end_words.as_slice(),
            "BWBRBR",
            "BWBRR",
        ),
        (
            "neg_write_between_reads",
            neg_wrwr_words.as_slice(),
            "BWBRBWBR",
            "BWBRBWBR",
        ),
        (
            "neg_atomic_between_reads",
            neg_atomic_words.as_slice(),
            "BWBRBABR",
            "BWBRBABR",
        ),
        (
            "neg_uav_load_between_reads",
            neg_uav_load_words.as_slice(),
            "BWBRBRBWBR",
            "BWBRBRBWBR",
        ),
    ] {
        let s0 = lower_split_lds_cs(body, 0);
        let sd = lower_split_lds_cs(body, DEFAULT);
        let sb = lower_split_lds_cs(body, BARRIERS);
        let sa = lower_split_lds_cs(body, OPT_ALL);
        assert!(
            sa.dxil.len() <= s0.dxil.len(),
            "{label}: OPT_ALL passes should not grow DXIL ({} vs {})",
            sa.dxil.len(),
            s0.dxil.len()
        );
        if let Some(p0) = dump_lds_pattern(&s0.dxil) {
            let pd = dump_lds_pattern(&sd.dxil).expect("DEFAULT dump");
            let pb = dump_lds_pattern(&sb.dxil).expect("BARRIERS dump");
            let pa = dump_lds_pattern(&sa.dxil).expect("OPT_ALL dump");
            assert_eq!(p0, unopt_pat, "{label} mask=0 pattern");
            assert_eq!(
                pd, unopt_pat,
                "{label} mask=DEFAULT(63) leaves BARRIERS off"
            );
            assert_eq!(pb, opt_pat, "{label} mask=BARRIERS pattern");
            assert_eq!(pa, opt_pat, "{label} mask=OPT_ALL pattern");
            eprintln!("{label}: opt=0 `{p0}`, DEFAULT `{pd}` -> BARRIERS `{pb}`, OPT_ALL `{pa}`");
        }
        for (host_name, host_opt) in [("hw", hw.as_ref()), ("warp", warp.as_ref())] {
            let Some(h) = host_opt else { continue };
            let Ok((r0, p0)) = h.compute_pipeline(&s0) else {
                if !forced_warp {
                    assert_ne!(host_name, "hw", "{label}: hardware Wave32 GPU rejected PSO");
                }
                continue;
            };
            let (rb, pb) = h.compute_pipeline(&sb).expect("BARRIERS PSO");
            let (ra, pa) = h.compute_pipeline(&sa).expect("OPT_ALL PSO");
            let run_one = |r: &_, p: &_, sh: &HostShader| -> Vec<u32> {
                let ud = vec![0u32; sh.user_data_dwords().max(1) as usize];
                h.dispatch(
                    r,
                    p,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(ud))],
                        views: &[View::RawUav(192)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .expect("dispatch")[0]
                    .clone()
            };
            let out0 = run_one(&r0, &p0, &s0);
            let outb = run_one(&rb, &pb, &sb);
            let outa = run_one(&ra, &pa, &sa);
            assert_eq!(outb, out0, "{label} ({host_name}): BARRIERS vs 0 mismatch");
            assert_eq!(outa, out0, "{label} ({host_name}): OPT_ALL vs 0 mismatch");
            if label == "adjacent_rar"
                || label == "pure_alu_between_reads"
                || label == "neg_uav_load_between_reads"
            {
                check_192(&outa, &format!("{label} ({host_name})"));
            } else if label == "rar_before_ret" {
                for t in 0..64u32 {
                    let i = t as usize;
                    assert_eq!([outa[i], outa[64 + i]], [t ^ 32, t], "{label} thread {t}");
                }
            } else if label == "neg_atomic_between_reads" {
                for t in 0..64u32 {
                    let i = t as usize;
                    assert_eq!(
                        [outa[i], outa[64 + i]],
                        [t ^ 32, t + 7],
                        "{label} thread {t}"
                    );
                }
            }
        }
    }

    // Unconditional WARP execution (wave-width-neutral SM 6.6).
    let warp = Host::new(true).expect("Microsoft D3D12 WARP adapter required");
    let build_warp_rar_cs = |passes: u32| -> (HostShader, usize) {
        let (dxil, barriers_left): (Vec<u8>, usize) = with_shader_opt(passes, || {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            s.user_data = 1;
            s.lds_dwords = 64;
            let lds = s.lds();
            let (e, i32t, void) = (s.entry, s.t.i32, s.t.void);
            let (k0, k2, k4, k9, k25, k32, k64, k128, k80) = (
                s.m.i32(0),
                s.m.i32(2),
                s.m.i32(4),
                s.m.i32(9),
                s.m.i32(25),
                s.m.i32(32),
                s.m.i32(64),
                s.m.i32(128),
                s.m.i32(80),
            );
            let _ = k80;
            let tid = s.op(e, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
            let partner = s.m.bin(e, Bin::Xor, tid, k32);
            let self_ptr = s.m.element(e, lds, tid);
            let peer_ptr = s.m.element(e, lds, partner);

            s.op(e, "barrier", Attr::NoDuplicate, void, 80, &[k9]);
            s.m.store(e, self_ptr, tid);
            s.op(e, "barrier", Attr::NoDuplicate, void, 80, &[k9]);
            let r_peer = s.m.load(e, peer_ptr);
            s.op(e, "barrier", Attr::NoDuplicate, void, 80, &[k9]);
            let r_self = s.m.load(e, self_ptr);
            let overwritten = s.m.bin(e, Bin::Add, r_peer, k25);
            s.op(e, "barrier", Attr::NoDuplicate, void, 80, &[k9]);
            s.m.store(e, self_ptr, overwritten);
            s.op(e, "barrier", Attr::NoDuplicate, void, 80, &[k9]);
            let r_after = s.m.load(e, peer_ptr);

            let uav = s.heap_handle(e, k0, false, false, (11 | 0x1000, 0));
            let undef = s.m.undef(i32t);
            let mask1 = s.m.i8(1);
            for (base, val) in [(k0, r_peer), (k64, r_self), (k128, r_after)] {
                let idx = s.m.bin(e, Bin::Add, tid, base);
                let off = s.m.bin(e, Bin::Shl, idx, k2);
                s.op(
                    e,
                    "rawBufferStore.i32",
                    Attr::NoUnwind,
                    void,
                    140,
                    &[uav, off, undef, val, undef, undef, undef, mask1, k4],
                );
            }
            s.m.terminate(e, Term::Ret);
            let module_passes = passes & MODULE;
            if module_passes != 0 {
                s.m.optimise(module_passes);
            }
            let b_idx = crate::emit::census::KINDS
                .iter()
                .position(|&n| n == "barrier")
                .unwrap();
            let barriers_left = s.m.census().counts[b_idx] as usize;
            let dxil = with_shader_opt(0, || s.finish());
            (dxil, barriers_left)
        });
        validate_dxil(&dxil);
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil,
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
        };
        (shader, barriers_left)
    };

    let (w0, b_cnt0) = build_warp_rar_cs(0);
    let (wd, b_cntd) = build_warp_rar_cs(DEFAULT);
    let (wb, b_cntb) = build_warp_rar_cs(BARRIERS);
    let (wa, b_cnta) = build_warp_rar_cs(OPT_ALL);
    assert_eq!(b_cnt0, 5, "unoptimized fixture must have 5 barriers");
    assert_eq!(b_cntd, 5, "DEFAULT=63 must keep all 5 barriers");
    assert_eq!(b_cntb, 4, "BARRIERS fixture must coalesce 5 -> 4 barriers");
    assert_eq!(b_cnta, 4, "OPT_ALL fixture must coalesce 5 -> 4 barriers");
    for (lbl, sh) in [
        ("warp_0", &w0),
        ("warp_DEFAULT", &wd),
        ("warp_BARRIERS", &wb),
        ("warp_OPT_ALL", &wa),
    ] {
        let (r, p) = warp.compute_pipeline(sh).expect("WARP compute_pipeline");
        let out = warp
            .dispatch(
                &r,
                &p,
                &Dispatch {
                    roots: vec![(0, Root::Constants(vec![0]))],
                    views: &[View::RawUav(192)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .expect("WARP dispatch");
        check_192(&out[0], lbl);
    }
}

#[test]
fn wave_ordered_lds_leader_election_preserved() {
    let _one = crate::emit::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let build = |passes: u32| -> (HostShader, usize) {
        let (dxil, lds_loads) = with_shader_opt(passes, || {
            let mut s = Shader::new(false);
            s.threads = Some([32, 1, 1]);
            s.user_data = 4;
            s.lds_dwords = 8;
            let lds = s.lds();
            let (e, i32t, void) = (s.entry, s.t.i32, s.t.void);
            let (k0, k1, k3, k4, k16) =
                (s.m.i32(0), s.m.i32(1), s.m.i32(3), s.m.i32(4), s.m.i32(16));
            let tid = s.op(e, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
            let uav = s.heap_handle(e, k0, false, false, (11 | 0x1000, 0));
            let mask4 = s.m.i8(0xf);

            let bucket = s.m.bin(e, Bin::And, tid, k3);
            let dyn_ptr = s.m.element(e, lds, bucket);
            s.m.store(e, dyn_ptr, tid);
            let dyn_win = s.m.load(e, dyn_ptr);
            let dyn_eq = s.m.cmp(e, pred::EQ, dyn_win, tid);
            let dyn_is_win = s.m.select(e, dyn_eq, k1, k0);

            let const_ptr = s.m.element(e, lds, k4);
            s.m.store(e, const_ptr, tid);
            let const_win = s.m.load(e, const_ptr);
            let const_eq = s.m.cmp(e, pred::EQ, const_win, tid);
            let const_is_win = s.m.select(e, const_eq, k1, k0);

            let byte_off = s.m.bin(e, Bin::Mul, tid, k16);
            let undef = s.m.undef(i32t);
            s.op(
                e,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void,
                140,
                &[
                    uav,
                    byte_off,
                    undef,
                    dyn_win,
                    dyn_is_win,
                    const_win,
                    const_is_win,
                    mask4,
                    k4,
                ],
            );
            s.m.terminate(e, Term::Ret);
            let module_passes = passes & MODULE;
            if module_passes != 0 {
                s.m.optimise(module_passes);
            }
            let lds_loads = s.m.blocks[e]
                .body
                .iter()
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Load(_)))
                .count();
            let dxil = with_shader_opt(0, || s.finish());
            (dxil, lds_loads)
        });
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
        (shader, lds_loads)
    };

    let (none, loads_none) = build(0);
    let (opt, loads_opt) = build(OPT_ALL);
    assert_eq!(loads_none, 2, "unoptimized shader emits both LDS loads");
    assert_eq!(
        loads_opt, 2,
        "OPT_ALL (with MEM_FWD) must preserve both dynamic and constant LDS loads after stores"
    );
    validate_dxil(&none.dxil);
    validate_dxil(&opt.dxil);

    let Some(host) = hw_host() else { return };
    let (out_none, _) = dispatch_timed(&host, &none, &[0; 4], 128, 0, [1, 1, 1], 1, 1).unwrap();
    let (out_opt, _) = dispatch_timed(&host, &opt, &[0; 4], 128, 0, [1, 1, 1], 1, 1).unwrap();

    for b in 0..4usize {
        let wins_none: u32 = (0..32usize)
            .filter(|l| (l & 3) == b)
            .map(|l| out_none[l * 4 + 1])
            .sum();
        let wins_opt: u32 = (0..32usize)
            .filter(|l| (l & 3) == b)
            .map(|l| out_opt[l * 4 + 1])
            .sum();
        if wins_none == 1 {
            assert_eq!(
                wins_opt, 1,
                "bucket {b}: opt elected {wins_opt} winners (expected 1, matching unopt)"
            );
        }
    }
    let const_wins_none: u32 = (0..32usize).map(|l| out_none[l * 4 + 3]).sum();
    let const_wins_opt: u32 = (0..32usize).map(|l| out_opt[l * 4 + 3]).sum();
    if const_wins_none == 1 {
        assert_eq!(
            const_wins_opt, 1,
            "const slot: opt elected {const_wins_opt} winners (expected 1, matching unopt)"
        );
    }
}
