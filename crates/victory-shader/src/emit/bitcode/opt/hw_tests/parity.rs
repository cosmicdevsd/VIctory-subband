//! Bit-exact parity of every pass on the GPU, and its timing.

use super::*;

#[test]
fn dxil_opt_hw_gpu_bit_exact_parity_and_validation() {
    let _one = crate::emit::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (loop_none, insts_loop_0, loop_body_0, _) = build_loop_licm_fold_cs(0, 64);
    let (loop_def, insts_loop_def, loop_body_def, _) = build_loop_licm_fold_cs(DEFAULT, 64);
    let (loop_all, insts_loop_all, loop_body_all, _) = build_loop_licm_fold_cs(OPT_ALL, 64);
    assert!(
        insts_loop_all < insts_loop_def && loop_body_all < loop_body_def,
        "expected OPT_ALL ({OPT_ALL}) reduction over DEFAULT ({DEFAULT}): total {insts_loop_all}/{insts_loop_def} (none={insts_loop_0}), loop {loop_body_all}/{loop_body_def} (none={loop_body_0})"
    );
    validate_dxil(&loop_none.dxil);
    validate_dxil(&loop_def.dxil);
    validate_dxil(&loop_all.dxil);

    let (lds_none, insts_lds_0, lds_body_0, _) = build_lds_barrier_cs(0);
    let (lds_def, insts_lds_def, lds_body_def, _) = build_lds_barrier_cs(DEFAULT);
    let (lds_all, insts_lds_all, lds_body_all, _) = build_lds_barrier_cs(OPT_ALL);
    assert!(
        insts_lds_all < insts_lds_def && lds_body_all < lds_body_def,
        "expected LDS/barrier reduction over DEFAULT: total {insts_lds_all}/{insts_lds_def} (none={insts_lds_0}), loop {lds_body_all}/{lds_body_def} (none={lds_body_0})"
    );
    validate_dxil(&lds_none.dxil);
    validate_dxil(&lds_def.dxil);
    validate_dxil(&lds_all.dxil);

    let (gfx_none, _) = build_gfx10_loop_cs(0);
    let (gfx_def, _) = build_gfx10_loop_cs(DEFAULT);
    let (gfx_all, _) = build_gfx10_loop_cs(OPT_ALL);
    assert!(gfx_all.dxil.len() < gfx_none.dxil.len());
    validate_dxil(&gfx_none.dxil);
    validate_dxil(&gfx_def.dxil);
    validate_dxil(&gfx_all.dxil);

    let Some(host) = hw_host() else { return };

    // 1) Loop + LICM + EXT_FOLD + NaN + guarded dynamic divisor parity:
    for consts in [
        [17, 64, 5, f32::NAN.to_bits()],
        [42, 64, 3, 0.5f32.to_bits()],
        [99, 0, 0, 2.0f32.to_bits()],
    ] {
        let (out0, _) =
            dispatch_timed(&host, &loop_none, &consts, 256, 0, [4, 1, 1], 1, 1).unwrap();
        let (out_def, _) =
            dispatch_timed(&host, &loop_def, &consts, 256, 0, [4, 1, 1], 1, 1).unwrap();
        let (out_all, _) =
            dispatch_timed(&host, &loop_all, &consts, 256, 0, [4, 1, 1], 1, 1).unwrap();
        assert_eq!(
            out_def, out0,
            "loop shader DEFAULT parity mismatch for {consts:?}"
        );
        assert_eq!(
            out_all, out0,
            "loop shader OPT_ALL parity mismatch for {consts:?}"
        );
    }

    // 2) LDS + redundant barrier elimination parity:
    let lds_consts = [13, 32, 0, 0];
    let (lds_out0, _) =
        dispatch_timed(&host, &lds_none, &lds_consts, 256, 0, [4, 1, 1], 1, 1).unwrap();
    let (lds_out_def, _) =
        dispatch_timed(&host, &lds_def, &lds_consts, 256, 0, [4, 1, 1], 1, 1).unwrap();
    let (lds_out_all, _) =
        dispatch_timed(&host, &lds_all, &lds_consts, 256, 0, [4, 1, 1], 1, 1).unwrap();
    assert_eq!(lds_out_def, lds_out0, "LDS/barrier DEFAULT parity mismatch");
    assert_eq!(lds_out_all, lds_out0, "LDS/barrier OPT_ALL parity mismatch");

    // 3) Real GFX10 translated compute loop parity:
    let (root0, pso0) = host.compute_pipeline(&gfx_none).unwrap();
    let (root_a, pso_a) = host.compute_pipeline(&gfx_all).unwrap();
    let ud = vec![11u32, 32, 0, 0, 0, 0, 0, 0];
    let g0 = host
        .dispatch(
            &root0,
            &pso0,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud.clone()))],
                views: &[View::RawUav(32)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap();
    let ga = host
        .dispatch(
            &root_a,
            &pso_a,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(32)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap();
    assert_eq!(
        ga[0], g0[0],
        "GFX10 translated compute loop parity mismatch"
    );
    for (l, &got) in ga[0].iter().enumerate() {
        let inv = (l as u32 + 11).wrapping_mul(8).wrapping_add(7);
        let want: u32 = (0..32u32)
            .map(|it| inv.wrapping_add(it))
            .fold(0u32, u32::wrapping_add);
        assert_eq!(got, want, "lane {l} analytical mismatch");
    }

    // 4) Real GFX10 waterfall compute shader parity (`opt=0` vs `opt=OPT_ALL`):
    let wf_build = |passes: u32| -> HostShader {
        let words = crate::resource::tests::WATERFALL_JOINED_BUFFER_WAVE32;
        let table = |user_data: u8| RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data,
            slot: user_data,
        };
        let range = |kind, table_offset_dwords, dwords, stride, user_data| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords,
            lower_bound: 0,
            stride,
            dwords,
            user_data,
            slot: user_data,
        };
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 32,
            layout: vec![table(0), table(1)],
            used: vec![
                range(ResourceType::Srv, 0, 4, 4, 0),
                range(ResourceType::Uav, 16, 4, 0, 0),
                range(ResourceType::Sampler, 0, 4, 0, 1),
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 2 << 1,
                threads: [32, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let lowered = with_shader_opt(passes, || {
            let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = io::raise(&p, &native).unwrap();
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
            .unwrap()
        });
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
    let wf0 = wf_build(0);
    let wfa = wf_build(OPT_ALL);
    assert!(
        wfa.dxil.len() < wf0.dxil.len(),
        "waterfall shader should shrink"
    );
    let first: Vec<u32> = (0..32).map(|i| 100 + i).collect();
    let second: Vec<u32> = (0..32).map(|i| 200 + i).collect();
    let wf_views = [
        View::Buffer {
            data: &first,
            stride: crate::emit::host::Stride::Structured(4),
        },
        View::Buffer {
            data: &second,
            stride: crate::emit::host::Stride::Structured(4),
        },
        View::RawUav(32),
    ];
    let (wf_r0, wf_p0) = host.compute_pipeline(&wf0).unwrap();
    let (wf_ra, wf_pa) = host.compute_pipeline(&wfa).unwrap();
    let wf_ud0 = vec![0u32; wf0.user_data_dwords().max(1) as usize];
    let wf_uda = vec![0u32; wfa.user_data_dwords().max(1) as usize];
    let out_wf0 = host
        .dispatch(
            &wf_r0,
            &wf_p0,
            &Dispatch {
                roots: vec![(0, Root::Constants(wf_ud0))],
                views: &wf_views,
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap();
    let out_wfa = host
        .dispatch(
            &wf_ra,
            &wf_pa,
            &Dispatch {
                roots: vec![(0, Root::Constants(wf_uda))],
                views: &wf_views,
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap();
    assert_eq!(
        out_wfa[0], out_wf0[0],
        "waterfall compute shader parity mismatch"
    );
}

#[test]
#[ignore = "GPU benchmark: cargo test --release -p victory-shader --locked bench_dxil_opt_hw_gpu -- --ignored --nocapture"]
fn bench_dxil_opt_hw_gpu() {
    let _one = crate::emit::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let host = hw_host().expect("hardware SM 6.6 GPU required for GPU benchmark");

    let configs = [
        ("opt=0 (none)", 0u32),
        ("opt=DEFAULT (63)", DEFAULT),
        ("opt=OPT_ALL (4031)", OPT_ALL),
    ];

    println!(
        "\n=== Benchmark 1: Loop + LICM + EXT_FOLD + Select/ZExt (4096 groups x 64 threads, 256 iters) ==="
    );
    let loop_consts = [17u32, 256, 5, 0.5f32.to_bits()];
    let mut ref_out = None;
    for (label, mask) in configs {
        let (shader, insts, loop_body, compile_t) = build_loop_licm_fold_cs(mask, 256);
        validate_dxil(&shader.dxil);
        let (out, gpu_us) = dispatch_timed(
            &host,
            &shader,
            &loop_consts,
            4096 * 64,
            0,
            [4096, 1, 1],
            5,
            25,
        )
        .unwrap();
        match &ref_out {
            None => ref_out = Some(out),
            Some(r) => assert_eq!(&out, r, "parity failed for {label}"),
        }
        println!(
            "{label:<24} | insts={insts:4} (loop={loop_body:2}) | dxil={:5} B | build={:7.1} us | gpu_median={:8.2} us ({:.3} ms)",
            shader.dxil.len(),
            compile_t.as_secs_f64() * 1e6,
            gpu_us,
            gpu_us / 1e3,
        );
    }

    println!(
        "\n=== Benchmark 2: LDS + Redundant Barriers (4096 groups x 64 threads, 128 iters) ==="
    );
    let lds_consts = [13u32, 128, 0, 0];
    let mut ref_out = None;
    for (label, mask) in configs {
        let (shader, insts, loop_body, compile_t) = build_lds_barrier_cs(mask);
        validate_dxil(&shader.dxil);
        let (out, gpu_us) = dispatch_timed(
            &host,
            &shader,
            &lds_consts,
            4096 * 64,
            0,
            [4096, 1, 1],
            5,
            25,
        )
        .unwrap();
        match &ref_out {
            None => ref_out = Some(out),
            Some(r) => assert_eq!(&out, r, "parity failed for {label}"),
        }
        println!(
            "{label:<24} | insts={insts:4} (loop={loop_body:2}) | dxil={:5} B | build={:7.1} us | gpu_median={:8.2} us ({:.3} ms)",
            shader.dxil.len(),
            compile_t.as_secs_f64() * 1e6,
            gpu_us,
            gpu_us / 1e3,
        );
    }

    println!(
        "\n=== Benchmark 3: Real GFX10 Translated Compute Loop (8192 groups x 32 threads, 512 iters) ==="
    );
    let gfx_consts = [11u32, 512, 0, 0];
    let mut ref_out = None;
    for (label, mask) in configs {
        let (shader, compile_t) = build_gfx10_loop_cs(mask);
        let insts = crate::emit::census::take(&shader.dxil).map(|c| c.counts[0]);
        validate_dxil(&shader.dxil);
        let (out, gpu_us) = dispatch_timed(
            &host,
            &shader,
            &gfx_consts,
            8192 * 32,
            0,
            [8192, 1, 1],
            5,
            25,
        )
        .unwrap();
        match &ref_out {
            None => ref_out = Some(out),
            Some(r) => assert_eq!(&out, r, "parity failed for {label}"),
        }
        println!(
            "{label:<24} | insts={insts:?} | dxil={:5} B | translate={:7.1} us | gpu_median={:8.2} us ({:.3} ms)",
            shader.dxil.len(),
            compile_t.as_secs_f64() * 1e6,
            gpu_us,
            gpu_us / 1e3,
        );
    }
}
