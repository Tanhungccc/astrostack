# Graph Report - AstroStack  (2026-12-14)

## Corpus Check
- 215 files · ~490,578 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 5330 nodes · 13695 edges · 192 communities (161 shown, 31 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 474 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- CUDA Memory & Class MADs
- Stacking Backends (CPU/CUDA)
- Auto-Finish & Alcyone Services
- FITS Stack Error & Frame Guard
- Rust FFI Boundary Types
- Rust Core Native Port
- CFA Alignment & Normalization
- Atomic Memmap & File I/O
- Fast Wavelet & MAD Kernels
- Chronos Frame Screening Pool
- ZEPHYR Drizzle Core
- Integration Pipeline (RAM)
- Sentinel Raw FITS Repair
- Fused GPU Engine
- FFT Phase Correlation
- Local Bayes Denoise
- Auto PCC Decision
- ZEPHYR Synthetic Benchmark
- Autopilot Agent Config
- Beauty Metrics & Anchors
- NAFNet Starless Domain
- ZEPHYR Blot Gate & WENO
- CLI Advanced Runner
- Preview & 8-bit Stretch Export
- ZEPHYR CLI
- Module Cluster 25
- Module Cluster 26
- Module Cluster 27
- Module Cluster 28
- Module Cluster 29
- Module Cluster 30
- Module Cluster 31
- Module Cluster 32
- Module Cluster 33
- Module Cluster 34
- Module Cluster 35
- Module Cluster 36
- Module Cluster 37
- Module Cluster 38
- Module Cluster 39
- Module Cluster 40
- Module Cluster 41
- Module Cluster 42
- Module Cluster 43
- Module Cluster 44
- Module Cluster 45
- Module Cluster 46
- Module Cluster 47
- Module Cluster 48
- Module Cluster 49
- Module Cluster 50
- Module Cluster 51
- Module Cluster 52
- Module Cluster 53
- Module Cluster 54
- Module Cluster 55
- Module Cluster 56
- Module Cluster 57
- Module Cluster 58
- Module Cluster 59
- Module Cluster 60
- Module Cluster 61
- Module Cluster 62
- Module Cluster 63
- Module Cluster 64
- Module Cluster 65
- Module Cluster 66
- Module Cluster 67
- Module Cluster 68
- Module Cluster 69
- Module Cluster 70
- Module Cluster 71
- Module Cluster 72
- Module Cluster 73
- Module Cluster 74
- Module Cluster 75
- Module Cluster 76
- Module Cluster 77
- Module Cluster 78
- Module Cluster 79
- Module Cluster 80
- Module Cluster 81
- Module Cluster 82
- Module Cluster 83
- Module Cluster 84
- Module Cluster 85
- Module Cluster 86
- Module Cluster 87
- Module Cluster 88
- Module Cluster 89
- Module Cluster 90
- Module Cluster 91
- Module Cluster 92
- Module Cluster 93
- Module Cluster 94
- Module Cluster 95
- Module Cluster 96
- Module Cluster 97
- Module Cluster 98
- Module Cluster 99
- Module Cluster 100
- Module Cluster 101
- Module Cluster 102
- Module Cluster 103
- Module Cluster 104
- Module Cluster 105
- Module Cluster 106
- Module Cluster 107
- Module Cluster 108
- Module Cluster 109
- Module Cluster 110
- Module Cluster 111
- Module Cluster 112
- Module Cluster 113
- Module Cluster 114
- Module Cluster 115
- Module Cluster 116
- Module Cluster 117
- Module Cluster 118
- Module Cluster 119
- Module Cluster 120
- Module Cluster 121
- Module Cluster 122
- Module Cluster 123
- Module Cluster 124
- Module Cluster 125
- Module Cluster 126
- Module Cluster 127
- Module Cluster 128
- Module Cluster 129
- Module Cluster 130
- Module Cluster 131
- Module Cluster 132
- Module Cluster 133
- Module Cluster 134
- Module Cluster 135
- Module Cluster 136
- Module Cluster 137
- Module Cluster 138
- Module Cluster 139
- Module Cluster 140
- Module Cluster 141
- Module Cluster 142
- Module Cluster 143
- Module Cluster 144
- Module Cluster 145
- Module Cluster 146
- Module Cluster 147
- Module Cluster 148
- Module Cluster 149
- Module Cluster 150
- Module Cluster 151
- Module Cluster 152
- Module Cluster 153
- Module Cluster 154
- Module Cluster 155
- Module Cluster 156
- Module Cluster 157
- Module Cluster 158
- Module Cluster 159
- Module Cluster 160
- Module Cluster 161
- Module Cluster 162
- Module Cluster 163
- Module Cluster 164
- Module Cluster 165
- Module Cluster 166
- Module Cluster 167
- Module Cluster 168
- Module Cluster 169
- Module Cluster 170
- Module Cluster 171
- Module Cluster 172
- Module Cluster 173
- Module Cluster 174
- Module Cluster 175
- Module Cluster 176
- Module Cluster 177
- Module Cluster 178
- Module Cluster 179
- Module Cluster 180
- Module Cluster 181
- Module Cluster 182
- Module Cluster 183
- Module Cluster 184
- Module Cluster 185
- Module Cluster 186
- Module Cluster 189

## God Nodes (most connected - your core abstractions)
1. `StackError` - 295 edges
2. `stack_fits()` - 109 edges
3. `ZephyrError` - 75 edges
4. `run()` - 64 edges
5. `CudaBackend` - 54 edges
6. `AstroStackMainWindow` - 53 edges
7. `_run_auto_finish_inner()` - 52 edges
8. `stack_fused_gpu()` - 44 edges
9. `CpuBackend` - 36 edges
10. `main()` - 36 edges
11. `open_fits()` - 36 edges
12. `IntegratedPipeline` - 36 edges
13. `BackendError` - 35 edges
14. `WCSBootstrapError` - 35 edges
15. `_estimate_registrations()` - 34 edges

## Surprising Connections (you probably didn't know these)
- `build_6ch_input()` --calls--> `get_finish_rust()`  [INFERRED]
  src/astrostack/ai/alcyone_v10.py → rust/astrostack_core_rs/python/astrostack_core_rs/__init__.py
- `_get_rust_finish()` --calls--> `get_finish_rust()`  [INFERRED]
  src/astrostack/ai/nafnet_starless.py → rust/astrostack_core_rs/python/astrostack_core_rs/__init__.py
- `tiled_background()` --calls--> `get_finish_rust()`  [INFERRED]
  src/astrostack/background.py → rust/astrostack_core_rs/python/astrostack_core_rs/__init__.py
- `despike_isolated_impulses()` --calls--> `get_finish_rust()`  [INFERRED]
  src/astrostack/color_calib.py → rust/astrostack_core_rs/python/astrostack_core_rs/__init__.py
- `_measure_rgb_channel_centroids()` --calls--> `get_finish_rust()`  [INFERRED]
  src/astrostack/color_calib.py → rust/astrostack_core_rs/python/astrostack_core_rs/__init__.py
- `suppress_star_chromatic_fringe()` --calls--> `get_finish_rust()`  [INFERRED]
  src/astrostack/color_calib.py → rust/astrostack_core_rs/python/astrostack_core_rs/__init__.py
- `guided_finish_pass()` --calls--> `get_finish_rust()`  [INFERRED]
  src/astrostack/finish_guided.py → rust/astrostack_core_rs/python/astrostack_core_rs/__init__.py
- `recurrence_map()` --calls--> `get_finish_rust()`  [INFERRED]
  src/astrostack/finish_guided.py → rust/astrostack_core_rs/python/astrostack_core_rs/__init__.py
- `_get_rust_ap40()` --calls--> `get_finish_rust()`  [INFERRED]
  src/astrostack/pilot/scene_classifier.py → rust/astrostack_core_rs/python/astrostack_core_rs/__init__.py
- `apply_tiled_background_in_memory()` --calls--> `get_finish_rust()`  [INFERRED]
  src/astrostack/postprocess.py → rust/astrostack_core_rs/python/astrostack_core_rs/__init__.py

## Import Cycles
- 2-file cycle: `src/astrostack/gpu/__init__.py -> src/astrostack/gpu/debayer_gpu.py -> src/astrostack/gpu/__init__.py`
- 2-file cycle: `src/astrostack/perf/microbench.py -> src/astrostack/perf/policy.py -> src/astrostack/perf/microbench.py`
- 3-file cycle: `src/astrostack/perf/__init__.py -> src/astrostack/perf/policy.py -> src/astrostack/perf/microbench.py -> src/astrostack/perf/__init__.py`

## Communities (192 total, 31 thin omitted)

### Community 0 - "CUDA Memory & Class MADs"
Cohesion: 0.03
Nodes (77): CudaOutOfMemoryError, split_cfa_planes(), class_mads_device_module(), _class_mads_from(), read_tile(), _all_source_maps_usable(), _apply_cfa_gains(), _assert_tile_ownership() (+69 more)

### Community 1 - "Stacking Backends (CPU/CUDA)"
Cohesion: 0.04
Nodes (20): BackendError, CpuBackend, create_backend(), _cuda_operation_error(), CudaBackend, _drain_cuda_pool(), hot_timed(), _decor() (+12 more)

### Community 2 - "Auto-Finish & Alcyone Services"
Cohesion: 0.04
Nodes (43): get_finish_rust(), compute_soft_star_protect_mask(), _robust_mad(), try_create_alcyone_v10_denoiser(), normalisation_from_sidecar(), resolve_model_path(), try_create_denoiser(), resolve_object_radec_hint() (+35 more)

### Community 3 - "FITS Stack Error & Frame Guard"
Cohesion: 0.04
Nodes (36): StackError, _apply_frame_normalization(), _cull_unsupported_frames(), _drizzle_tile(), _linear_fit_rejection_with_mask(), _LinearFitTileCombiner, _make_tile_combiner(), _median_from_order() (+28 more)

### Community 4 - "Rust FFI Boundary Types"
Cohesion: 0.06
Nodes (45): as_number(), escape_json_markers(), from_json(), from_plain_json(), is_marker_object(), is_undefined(), JsonMarkerEscaper, JsonMarkerEscaper<'a> (+37 more)

### Community 5 - "Rust Core Native Port"
Cohesion: 0.05
Nodes (57): _copy_back(), _dec(), _effects(), call(), _enc(), _encode_args(), get_deconv_rust(), _merge() (+49 more)

### Community 6 - "CFA Alignment & Normalization"
Cohesion: 0.05
Nodes (34): grbg_green_superpixels(), RegistrationEstimate, _apply_cfa_gains_inplace(), _estimate_frame_normalization(), StackResult, channel_of(), clip_area(), _clip_half() (+26 more)

### Community 7 - "Atomic Memmap & File I/O"
Cohesion: 0.05
Nodes (22): atomic_memmap(), AtomicMemmap, create_master(), CalibrationLibrary, FrameMetadata, inspect_frame_metadata(), _master_tile_shape(), _read_headers() (+14 more)

### Community 8 - "Fast Wavelet & MAD Kernels"
Cohesion: 0.05
Nodes (35): _atrous_h_pass(), _atrous_v_pass(), fast_atrous_decompose(), fast_ikss_lite_1d(), fast_mad_1d(), fast_median_filter(), fast_psf_fit(), fused_rejection_stats() (+27 more)

### Community 9 - "Chronos Frame Screening Pool"
Cohesion: 0.05
Nodes (32): io_read_stats(), screening_stats_for_path(), registration_shifts_from_history(), peak_ram_mb(), build_plan(), _choice(), choose_drizzle_engine(), EngineChoice (+24 more)

### Community 10 - "ZEPHYR Drizzle Core"
Cohesion: 0.05
Nodes (36): _accumulate_all(), _accumulate_frame(), adaptive_pixfrac(), _blot_one(), _chroma_balance(), _coverage_blend(), _deliver(), drizzle_accumulate() (+28 more)

### Community 11 - "Integration Pipeline (RAM)"
Cohesion: 0.05
Nodes (16): _atomic_save_npy(), _debayer_if_needed(), _finish_mosaic(), ImageMetadata, IntegratedPipeline, produce(), produce(), bare_frames() (+8 more)

### Community 12 - "Sentinel Raw FITS Repair"
Cohesion: 0.06
Nodes (32): _apply_frame_norm(), _dithered_estimate(), _prepare_box_tiles(), run_targeted_repair(), _amplitude_width_ratio(), _analyze_pass(), analyze_sentinel(), _band_statistics() (+24 more)

### Community 13 - "Fused GPU Engine"
Cohesion: 0.05
Nodes (34): accept_mask(), _affine_digest(), _affine_rows(), _affine_rows_from_maps(), _align8(), _apply_quality_filters(), _dither(), _finalize_mean() (+26 more)

### Community 14 - "FFT Phase Correlation"
Cohesion: 0.06
Nodes (33): _fft_backend(), _irfft2(), _prefer_star_shift(), _rfft2(), PCRegistrationError, _cached_reference_centroids(), _cached_reference_star_map(), _centroid() (+25 more)

### Community 15 - "Local Bayes Denoise"
Cohesion: 0.06
Nodes (23): _channel_fast(), denoise_rgb(), denoise_rgb_auto(), denoise_rgb_fast(), disk_structure(), denoise_rgb_gpu(), gpu_available(), _robust_sigma() (+15 more)

### Community 16 - "Auto PCC Decision"
Cohesion: 0.06
Nodes (22): auto_pcc(), AutoPCCDecision, decide_auto_pcc(), PCCv2Params, photometric_color_calibration_v2(), _fail(), measure_star_integrity(), StarIntegrity (+14 more)

### Community 17 - "ZEPHYR Synthetic Benchmark"
Cohesion: 0.06
Nodes (24): _bench_supersample(), benchmark_synthetic(), _place_stars(), sigma_clip_mean(), star_field(), compare_reconstructions(), fit_moffat_pixel_free(), resid() (+16 more)

### Community 18 - "Autopilot Agent Config"
Cohesion: 0.05
Nodes (21): auto_configure(), _classify_header(), _dtype_from_header(), ImageAnalyzer, _inspect(), ProcessingStep, recommend_config(), _registration_method_for_ram() (+13 more)

### Community 19 - "Beauty Metrics & Anchors"
Cohesion: 0.07
Nodes (20): _pinned_fwhm_ratio(), _annulus_sky(), as_planes(), BeautyMetrics, _bg_gradient(), _candidate_peaks(), _delta_e_from_rgb(), _delta_e_sky() (+12 more)

### Community 20 - "NAFNet Starless Domain"
Cohesion: 0.07
Nodes (23): AsinhDomainParams, build_6ch_dual_range_chw(), _build_signal_gated_mask(), calibrate_hdr_asinh_domain(), DualRangeSeparateResult, exact_unscreen_recompose(), _find_bright_seam_clusters(), _get_rust_finish() (+15 more)

### Community 21 - "ZEPHYR Blot Gate & WENO"
Cohesion: 0.08
Nodes (24): blot_reference(), WarpConfig, beta_noise_floor(), _epsilon(), flux_interface(), _flux_unsym(), ideal_weights(), _flux_interface() (+16 more)

### Community 22 - "CLI Advanced Runner"
Cohesion: 0.07
Nodes (24): _apply_bg_model_to_fits(), _apply_deconv_pass(), _bg_custom_requested(), build_parser(), cmd_agent(), cmd_calibrate(), cmd_combine(), cmd_info() (+16 more)

### Community 23 - "Preview & 8-bit Stretch Export"
Cohesion: 0.09
Nodes (22): stretch_to_8bit(), create_preview(), render_display_uint8(), asinh_curve(), auto_ghs_params(), auto_ghs_stretch(), AutoGHSParams, background_neutralization() (+14 more)

### Community 24 - "ZEPHYR CLI"
Cohesion: 0.08
Nodes (23): format_table(), build_parser(), cmd_bench(), cmd_stack(), main(), _parse_shifts(), discover_lights(), _downsample() (+15 more)

### Community 25 - "Module Cluster 25"
Cohesion: 0.10
Nodes (22): apply_rl_deconvolution(), crop_pad(), deconvolve_image(), deconvolve_rl_fft(), DeconvParams, edgetaper_psf(), _gaussian_psf(), measure_psf_fwhm() (+14 more)

### Community 27 - "Module Cluster 27"
Cohesion: 0.06
Nodes (14): check_disk_space(), disk_bytes(), Estimate, estimate_run(), _existing_anchor(), _free_ram_bytes(), history_path(), load_history() (+6 more)

### Community 28 - "Module Cluster 28"
Cohesion: 0.07
Nodes (21): fast_nanmedian_axis0(), _class_mads_values(), cosmetic_correction(), _cosmetic_cpu_reference(), _cosmetic_fallback_notice(), _cosmetic_gpu(), _cosmetic_gpu_batch(), _cosmetic_gpu_batch_core() (+13 more)

### Community 29 - "Module Cluster 29"
Cohesion: 0.08
Nodes (21): _channel_section(), _compute_ghost_mask(), _compute_transient_mask(), epf_denoise(), _epf_denoise_plane(), extended_object_mask(), _fill_masked_with_local_background(), _fit_background_surface() (+13 more)

### Community 30 - "Module Cluster 30"
Cohesion: 0.09
Nodes (18): build_quads(), hash_match(), lsq_fit(), _quad_rows(), _anchor_candidates(), _clip_and_refit(), _cone_mask(), _fit_affine_givens() (+10 more)

### Community 31 - "Module Cluster 31"
Cohesion: 0.09
Nodes (23): _bilinear_upscale(), _broadcast_small(), _channel_means(), _dedupe_positions(), divide_background(), extract_background(), generate_background_samples(), gradient_descent_to_dim_spot() (+15 more)

### Community 32 - "Module Cluster 32"
Cohesion: 0.07
Nodes (10): solve_plate_auto(), PlateSolution, _wcs_bootstrap_seed(), affine_from_wcs_pair(), relative_wcs(), _stats_from_solution(), telemetry_event(), wcs_to_header() (+2 more)

### Community 33 - "Module Cluster 33"
Cohesion: 0.08
Nodes (18): translate_image(), _ImplausibleStarTransform, _register_stars(), _affine_inlier_stats(), _affine_support(), _try(), RegistrationMethod, _select_registration_method() (+10 more)

### Community 34 - "Module Cluster 34"
Cohesion: 0.05
Nodes (7): AutoConfigWorker, main(), OnnxDenoiseWorker, OpticsQAWorker, ProcessWorker, QualityWorker, WorkflowPanel

### Community 35 - "Module Cluster 35"
Cohesion: 0.09
Nodes (16): mtobjects_like(), noisechisel_like(), sextractor_like(), project(), solve_field(), mean_star_eccentricity(), measure_eccentricity(), atrous_decompose() (+8 more)

### Community 36 - "Module Cluster 36"
Cohesion: 0.10
Nodes (18): _score_frame(), _score_from_stars(), compute_fwhm_score(), compute_quality_score(), compute_roundness_score(), compute_saturation_score(), compute_snr_score(), image_normalized() (+10 more)

### Community 37 - "Module Cluster 37"
Cohesion: 0.08
Nodes (19): _apply_hann_window(), _area_downsample(), _correlate_translations_hierarchical(), _green_superpixels_batch(), _parabolic_refine(), pc_translation_batch(), _peak_secondary_ratio_batch(), phase_translation_batch() (+11 more)

### Community 38 - "Module Cluster 38"
Cohesion: 0.09
Nodes (11): _angular_sep_deg(), decode_astro_records(), decode_xp_sampled_records(), _fill_common_fields(), _record_dtype_for(), SirilCatalogFile, SirilCatalogHeader, SirilCatalogHeaderError (+3 more)

### Community 39 - "Module Cluster 39"
Cohesion: 0.08
Nodes (5): AIModel, ModelFramework, ModelManager, ModelRegistry, ModelTask

### Community 40 - "Module Cluster 40"
Cohesion: 0.12
Nodes (18): _bp_rp_to_teff_arr(), build_star_index(), build_star_index_from_csv(), build_star_index_from_siril_astro(), _build_star_index_python(), clear_star_index_cache(), ensure_allsky_siril_astidx(), open_star_index_mmap() (+10 more)

### Community 41 - "Module Cluster 41"
Cohesion: 0.08
Nodes (19): adaptive_backend(), _adaptive_env(), backend_status(), _driver_probe(), estimate_memory_cap_bytes(), free_memory_mb(), gpu_available(), gpu_unavailable_reason() (+11 more)

### Community 42 - "Module Cluster 42"
Cohesion: 0.09
Nodes (19): solve_plate(), _angular_sep_deg(), _atrous_smooth_1d(), build_protect_mask(), build_star_mask(), _field_screen_score(), _gaia_cache_files(), _gauss_2d() (+11 more)

### Community 43 - "Module Cluster 43"
Cohesion: 0.09
Nodes (15): _expected_ratios_and_white_ref(), compute_pcc_v2(), PCCv2Error, PCCv2Result, _robust_fit(), blackbody_spectrum(), expected_channel_ratios(), integrate_response() (+7 more)

### Community 44 - "Module Cluster 44"
Cohesion: 0.12
Nodes (19): _apply_similarity(), _best_hypothesis(), _candidate_triangle_pairs(), _gather(), key(), _cross_check(), fit_similarity(), _inlier_matches() (+11 more)

### Community 45 - "Module Cluster 45"
Cohesion: 0.08
Nodes (16): align_rgb_channels_subpixel(), _median_star_radius(), _aperture_flux(), apply_post_colour(), _background_estimate(), color_calibrate(), ColorCalibrationResult, despike_isolated_impulses() (+8 more)

### Community 46 - "Module Cluster 46"
Cohesion: 0.10
Nodes (16): arbitrate(), best_key_support(), candidate_shifts(), full_resolution_params(), gate_estimate(), gate_mode(), gate_translation_estimate(), measure_translation_support() (+8 more)

### Community 47 - "Module Cluster 47"
Cohesion: 0.09
Nodes (18): compute_exposure_metadata(), detect_filter_groups(), ExposureMetadata, extract_cfa_photometry_channel(), _extract_cfa_python(), FilterMixSummary, FrameTiming, parse_iso_utc_timestamp() (+10 more)

### Community 48 - "Module Cluster 48"
Cohesion: 0.10
Nodes (16): _run_stats_only(), clipped_median(), collect_ramp_stats(), decide_exclusions(), ExclusionDecision, ExclusionPolicy, ExclusionVerdict, _frame_stat() (+8 more)

### Community 49 - "Module Cluster 49"
Cohesion: 0.12
Nodes (31): ap40_bilinear_2d(), ap40_box_area_2d(), ap40_cc8_largest_stats(), ap40_extract_and_infer_core(), ap40_fast_poly_bg(), ap40_gauss_kernel_1d(), ap40_gauss_sep_2d(), ap40_infer_mlp16() (+23 more)

### Community 50 - "Module Cluster 50"
Cohesion: 0.09
Nodes (16): _fullframe_cosmetic_gates(), _lift_pool_cap_mb(), adaptive_config(), best_device(), calculate_optimal_tile_size(), _cuda_vram_tile_mb(), detect_device(), _free_ram_mb() (+8 more)

### Community 51 - "Module Cluster 51"
Cohesion: 0.08
Nodes (10): AstroStackAgent, _quality(), _adjust_bayer_pattern_offset(), detect_cfa_pattern(), _flip_bayer_rows(), assess_image_quality(), ServiceOptions, quality_gate_scores() (+2 more)

### Community 52 - "Module Cluster 52"
Cohesion: 0.11
Nodes (4): available_ram_bytes(), pool_enabled(), RawFramePool, resolve_ram_budget_bytes()

### Community 53 - "Module Cluster 53"
Cohesion: 0.13
Nodes (25): ap40_extract_and_infer_rs(), Ap40InferPyResult, apply_fringe_clamp_core(), apply_fringe_clamp_rs(), auto_ghs_apply_rs(), build_6ch_dual_range_core(), build_6ch_dual_range_rs(), CentroidArrays (+17 more)

### Community 54 - "Module Cluster 54"
Cohesion: 0.10
Nodes (13): noise_report(), detect_aberration(), _star_eccentricity(), _coarse_median_filter(), detect_and_refine_stars(), _detect_stars(), detect_stars_log(), detect_stars_matched() (+5 more)

### Community 55 - "Module Cluster 55"
Cohesion: 0.10
Nodes (8): drizzle(), _drizzle_xp(), DrizzleResampler, colour_mask(), process(), process(), DrizzleResult, _fill_empty_weight()

### Community 56 - "Module Cluster 56"
Cohesion: 0.11
Nodes (16): convert_pattern_to_grbg(), convert_pattern_to_rggb(), debayer_any_pattern(), debayer_grbg_bilinear(), debayer_grbg_rcd(), debayer_rggb_vng(), estimate_similarity(), prepare() (+8 more)

### Community 57 - "Module Cluster 57"
Cohesion: 0.10
Nodes (19): _estimate_registrations(), estimate_path(), get_reference(), get_reference_stars(), prep_luminance(), read_green(), read_mosaic(), _read_image() (+11 more)

### Community 58 - "Module Cluster 58"
Cohesion: 0.11
Nodes (13): analyze_fits_quality(), _center_coordinates(), _luminance(), _luminance_sampled(), _measure_patch(), _measure_sources(), _patch_mae_summary(), _PatchMeasurements (+5 more)

### Community 59 - "Module Cluster 59"
Cohesion: 0.11
Nodes (10): adaptive_alcyone_strength(), AlcyoneV10Denoiser, build_6ch_input(), denormalize_rgb(), estimate_local_noise_ratio(), _fast_median_5(), _fast_median_bg15(), _hann1d() (+2 more)

### Community 60 - "Module Cluster 60"
Cohesion: 0.11
Nodes (13): Fingerprint, bench_op(), cache_fresh(), cache_path(), _cpu_op(), _gpu_op(), _gpu_ready(), _gpu_warm_pool() (+5 more)

### Community 61 - "Module Cluster 61"
Cohesion: 0.09
Nodes (13): alcyone_loss(), AlcyoneLoss, AlcyoneUNet, aperture_flux_loss(), _Block, denormalize_crop(), estimate_sky(), master_inv() (+5 more)

### Community 62 - "Module Cluster 62"
Cohesion: 0.11
Nodes (12): _detect_stars_rgb(), PCCResult, photometric_color_calibrate(), fit_photometric_model(), StarMatch, temperature_to_rgb(), _coerce_xy(), _measure_one() (+4 more)

### Community 63 - "Module Cluster 63"
Cohesion: 0.09
Nodes (3): RulesPanel, SessionDocument, source()

### Community 64 - "Module Cluster 64"
Cohesion: 0.14
Nodes (14): cfa_colour_fuse(), _design(), _eval(), iskr_field(), kr_grid(), l1_quad_grid(), _mahalanobis(), _sigma_field() (+6 more)

### Community 65 - "Module Cluster 65"
Cohesion: 0.10
Nodes (28): ActivePx, ANNULUS_R_MAX_PX, ANNULUS_R_MIN_PX, bin_image_blockmean(), box_mean_7x7(), chord_interval(), class_mads_cfa_u16_core(), CORE_MASK_RADIUS_PX (+20 more)

### Community 66 - "Module Cluster 66"
Cohesion: 0.12
Nodes (12): abe_background_subtract(), auto_crop(), auto_optimize(), _calm_speckle(), _cell_background(), _deconv_step(), _fit_surface(), _read_master() (+4 more)

### Community 68 - "Module Cluster 68"
Cohesion: 0.16
Nodes (17): ap40_header_cards(), _band_flags(), _bilinear_2d(), _box_area_2d(), _cc8_largest_stats(), classify_scene(), _extract_and_infer_python(), _fast_poly_bg() (+9 more)

### Community 69 - "Module Cluster 69"
Cohesion: 0.09
Nodes (17): ARCSEC_PER_RAD_MM, BPRP_SENTINEL, build_norm_quads(), FLAG_COLOR_BPRP, FLAG_COLOR_TEFF, FLAG_SORTED_DEC, gammainc_lower(), INDEX_HEADER_BYTES (+9 more)

### Community 70 - "Module Cluster 70"
Cohesion: 0.12
Nodes (16): exact_median_f64(), test_exact_median_even_and_odd(), build_triangle_patterns_core(), estimate_affine_3pts(), estimate_affine_qr(), match_triangles_core(), match_triangles_ransac_core(), match_triangles_ransac_rs() (+8 more)

### Community 71 - "Module Cluster 71"
Cohesion: 0.13
Nodes (10): compute_fwhm_gaussian(), compute_fwhm_moffat(), _compute_r_squared(), fit_gaussian_psf(), fit_moffat_psf(), fit_psf_auto(), gaussian_profile(), moffat_profile() (+2 more)

### Community 72 - "Module Cluster 72"
Cohesion: 0.12
Nodes (15): PolicyError, _crossover(), Decision, _env_key(), _hys_path(), _hysteresis_gate(), _load_hys(), _normalize_backend() (+7 more)

### Community 73 - "Module Cluster 73"
Cohesion: 0.09
Nodes (11): _apply_palette_to_fits_file(), _apply_star_removal_to_fits_file(), _build_parser(), cmd_process(), _fused_unsupported(), _infer_pipeline_stages(), _optimize_threads(), _resolve_auto_tile_mb() (+3 more)

### Community 74 - "Module Cluster 74"
Cohesion: 0.13
Nodes (11): _lattice_registrations(), read_plane(), detect_sources(), estimate_static_pattern(), estimate_translation_lattice(), green_plane(), _huber_translation(), LatticeShift (+3 more)

### Community 75 - "Module Cluster 75"
Cohesion: 0.14
Nodes (12): apply_homography(), _correspondences(), estimate_homography_from_images(), estimate_homography_from_triangles(), fit_homography_dlt(), _inlier_mask(), _normalise(), _plausible() (+4 more)

### Community 76 - "Module Cluster 76"
Cohesion: 0.11
Nodes (10): _enforce_compact_width(), _fit_geometry_on_shared(), _patch_window(), _plane_blend_params(), _fit_star_geometry(), _patch_moments(), _refit_amplitude(), remove_stars() (+2 more)

### Community 77 - "Module Cluster 77"
Cohesion: 0.10
Nodes (4): HistogramPanel, LogPanel, OpticsQAPanel, PostProcessPanel

### Community 78 - "Module Cluster 78"
Cohesion: 0.10
Nodes (11): asif_auto_params(), asif_lut(), asif_midtones(), _attenuate_stars(), _auto_sp(), channel_stats(), _downsample_preview_area(), _fits_to_display_array() (+3 more)

### Community 79 - "Module Cluster 79"
Cohesion: 0.16
Nodes (19): bicubic_resize_rep(), cv2_cubic_weights(), deconvolve_spatial_ola_core(), dilate_box_bool_2d(), dilate_ellipse_2d(), ellipse_offsets(), estimate_sky_and_noise_core(), FFT64_PLAN_CACHE (+11 more)

### Community 80 - "Module Cluster 80"
Cohesion: 0.11
Nodes (10): _patch_nvrtc_cxx17(), prepare_phase_reference(), argmax_lastaxis_device(), _get_module(), _key_to_float(), median_lastaxis_device(), _select(), sum_and_sq_lastaxis_device() (+2 more)

### Community 81 - "Module Cluster 81"
Cohesion: 0.13
Nodes (6): DeepGhostDetector, ray_tracing_mask(), detect_cosmic_ray_mask(), detect_trail_mask(), detect_transient_artifacts(), _luminance()

### Community 82 - "Module Cluster 82"
Cohesion: 0.14
Nodes (12): recommend_threads(), collect_fingerprint(), disk_kind(), _probe_cores_physical(), _probe_cpu_model(), _probe_dimms(), _probe_dimms_powershell(), _probe_dimms_wmi() (+4 more)

### Community 83 - "Module Cluster 83"
Cohesion: 0.15
Nodes (4): AstrometryNetClient, MalformedResponse, RequestError, solve_image_online()

### Community 84 - "Module Cluster 84"
Cohesion: 0.13
Nodes (5): stack_image_arrays(), stack_images(), StackingConfig, StackingPipeline, StackingResult

### Community 85 - "Module Cluster 85"
Cohesion: 0.20
Nodes (15): detect_and_refine_stars_core(), detect_and_refine_stars_f32_rs(), detect_and_refine_stars_f64_rs(), DetectedStarItem, DetectRefineResult, estimate_background_coarse_f64(), gaussian_filter_2d_f64(), median_exact_f64() (+7 more)

### Community 86 - "Module Cluster 86"
Cohesion: 0.17
Nodes (9): main(), _perf_resolve_plan_grid(), fingerprint_key(), auto_enabled(), auto_mode(), log_decision(), perf_dir(), reset_auto_collect() (+1 more)

### Community 88 - "Module Cluster 88"
Cohesion: 0.16
Nodes (8): compute_radial_profile(), estimate_seeing(), fwhm_to_arcseconds(), FWHMMeasurement, measure_fwhm(), measure_fwhm_profile(), measure_fwhm_psf(), measure_image_fwhm()

### Community 89 - "Module Cluster 89"
Cohesion: 0.16
Nodes (10): _div_stack(), _grad_central_stack(), _one_sided_tv(), _red_black_poisson(), _sinc_shift_along_axis(), split_bregman_vtv(), _sushi_core(), sushi_dering_1d() (+2 more)

### Community 90 - "Module Cluster 90"
Cohesion: 0.14
Nodes (3): Num, Float, Int

### Community 91 - "Module Cluster 91"
Cohesion: 0.16
Nodes (10): build_patch(), catalog_cache_path(), catalog_cache_root(), _default_fetch(), find_covering_patches(), load_cached_patch(), load_patch_index(), _patch_angular_sep_deg() (+2 more)

### Community 92 - "Module Cluster 92"
Cohesion: 0.15
Nodes (9): _is_number(), numeric_metrics(), summarize(), _summarize_metric(), diagnose(), GuardThresholds, _heartbeat_age(), _mean() (+1 more)

### Community 93 - "Module Cluster 93"
Cohesion: 0.11
Nodes (3): AiTweaksDialog, _auto_optimize_defaults(), AIEnhanceWorker

### Community 94 - "Module Cluster 94"
Cohesion: 0.22
Nodes (12): cfa_class_medians_f32_rs(), cfa_class_medians_u16_rs(), class_mads_cfa_f32_rs(), class_mads_cfa_u16_rs(), detect_satellite_trail_rs(), frame_stats_2d_f32_rs(), frame_stats_2d_u16_rs(), grbg_clean_green_superpixels_f32_rs() (+4 more)

### Community 95 - "Module Cluster 95"
Cohesion: 0.20
Nodes (9): aperture_flux(), detect_stars(), half_flux_radius(), holdout_verdict(), measured_aperture_noise(), real_holdout_metrics(), _ring_masks(), robust_sigma() (+1 more)

### Community 97 - "Module Cluster 97"
Cohesion: 0.16
Nodes (6): bm3d_denoise(), estimate_sky_sigma(), lucky_stack(), sharpness(), _luminance(), make_star_mask()

### Community 98 - "Module Cluster 98"
Cohesion: 0.14
Nodes (10): _cramer3(), _det3(), fit_best(), fit_linear(), fit_quadratic(), predict(), predict_quad(), size_class() (+2 more)

### Community 99 - "Module Cluster 99"
Cohesion: 0.13
Nodes (10): _apply_blend(), _calibrate_mosaic(), _compactness_frac(), _detect_star_candidates(), _elongation(), _local_noise_map(), _prepare_evidence_frame(), _residual_gate_fails() (+2 more)

### Community 100 - "Module Cluster 100"
Cohesion: 0.15
Nodes (8): _cell_stats(), default_psf_kernel(), _fill_nan_nearest(), mesh_background(), _nan_median_filter(), psf_area(), psf_matched_significance(), _zmf_planes()

### Community 101 - "Module Cluster 101"
Cohesion: 0.18
Nodes (11): check_focal_length_consistency(), compute_effective_focal_length_mm(), _decoy_poisson_python(), _count(), decoy_poisson_wcs_check(), _header_float(), _poisson_upper_tail(), _rust_wcs() (+3 more)

### Community 102 - "Module Cluster 102"
Cohesion: 0.14
Nodes (7): _ensure_cache_dir(), fused_warp_rgb_reference(), get_warp_module(), _keys_cubic_taps(), prewarm(), warp_compile_ms(), warp_rgb_batch_device()

### Community 103 - "Module Cluster 103"
Cohesion: 0.14
Nodes (8): _band_of(), fold_outcome(), infer_regime(), is_alt_az(), regime_key(), RegimePolicy, verify_regime_outcome(), VerifyVerdict

### Community 104 - "Module Cluster 104"
Cohesion: 0.17
Nodes (9): _forward(), interpolate_lanczos4_numpy(), lanczos4_warp(), _require_cv2(), _sinc(), siril_clamped_lanczos4(), square_drizzle(), _warp() (+1 more)

### Community 105 - "Module Cluster 105"
Cohesion: 0.14
Nodes (7): convert_openngc_csv(), _dms_to_deg(), _hms_to_deg(), load_config(), save_config(), SettingsDialog, f()

### Community 106 - "Module Cluster 106"
Cohesion: 0.15
Nodes (7): blot_gate(), gradient_magnitude(), blot_gate_fused(), _kernel(), numba_available(), _robust(), tolerance_field()

### Community 108 - "Module Cluster 108"
Cohesion: 0.14
Nodes (6): alloc_guarded_buffer(), assert_kernel_parity(), assert_zero_lmem_spill(), inspect_nvrtc_ptxas_stats(), KernelPtxasStats, _parse_ptxas_verbose()

### Community 109 - "Module Cluster 109"
Cohesion: 0.17
Nodes (6): apply_distortion_correction(), apply_inverse_distortion(), DistortionModel, estimate_distortion_from_grid(), fit_distortion_model(), register_image_list()

### Community 110 - "Module Cluster 110"
Cohesion: 0.12
Nodes (7): corner_displacement_px(), CornerMeasurement, _fit_similarity(), ModelDecision, _pair_points(), rotation_from_paired_centroids(), RotationMeasure

### Community 111 - "Module Cluster 111"
Cohesion: 0.13
Nodes (5): linear_fit_rejection_stack(), SimpleQualityReport, StackMethod, moments_winsorized_ref(), winsorized_sigma_stack()

### Community 112 - "Module Cluster 112"
Cohesion: 0.13
Nodes (10): _filter_candidates_by_consistency(), _frame_patch_evidence(), _frame_planes(), _frame_rgb(), _load_calibration_masters(), recover_suppressed_stars(), _prepare_evidence(), _verifier() (+2 more)

### Community 113 - "Module Cluster 113"
Cohesion: 0.20
Nodes (11): bayer_offsets(), extract_cfa_channel_core(), extract_cfa_channel_rs(), GapSplitResult, register_fits_meta_submodule(), split_sessions_gap_aware_core(), split_sessions_gap_aware_rs(), test_extract_cfa_l_and_g_bytes() (+3 more)

### Community 114 - "Module Cluster 114"
Cohesion: 0.22
Nodes (8): estimate_psf_sigma(), _fit_star_channel(), forced_aperture_plane_photometry(), forced_psf_photometry(), _gaussian_basis(), PSFPhotParams, PSFPhotResult, _refine_centroid()

### Community 115 - "Module Cluster 115"
Cohesion: 0.24
Nodes (3): CatalogProvenance, CatalogRecord, GaiaCatalogProvider

### Community 116 - "Module Cluster 116"
Cohesion: 0.20
Nodes (8): _fit_affine(), _fit_similarity(), _grid_hash_candidates(), _make_wcs(), PlateMatch, solve_plate(), _tangent(), _triangles()

### Community 118 - "Module Cluster 118"
Cohesion: 0.20
Nodes (8): atrous_b3_decompose(), _atrous_step_1d(), compute_gamut_ceiling_L(), gamut_ceiling_wavelet_hdr(), lab_to_srgb(), should_engage_wavelet_hdr(), srgb_to_lab(), WaveletHDRResult

### Community 119 - "Module Cluster 119"
Cohesion: 0.19
Nodes (7): apply_palette(), combine_filter_stacks(), foraxx_palette(), hoo_palette(), hubble_palette(), map_planes(), _norm_for_mask()

### Community 120 - "Module Cluster 120"
Cohesion: 0.21
Nodes (8): _correlate_noise(), _line_mask(), _moffat_kernel(), _one_crop(), probe_noise_stats(), synth_crops(), SynthCrop, SynthParams

### Community 121 - "Module Cluster 121"
Cohesion: 0.21
Nodes (3): weighted_stack(), WeightedResult, WeightedStacker

### Community 122 - "Module Cluster 122"
Cohesion: 0.20
Nodes (4): median_stack(), MedianResult, MedianStacker, _nan_median()

### Community 123 - "Module Cluster 123"
Cohesion: 0.21
Nodes (5): deconvolve_spatial_ola_rs(), estimate_psf_grid_rs(), field_from_pydict(), field_to_pydict(), register_deconv_submodule()

### Community 124 - "Module Cluster 124"
Cohesion: 0.23
Nodes (15): build_tile_kernel_core(), estimate_rgb_psf_fields_core(), estimate_spatial_psf_field_core(), eval_star_stamp(), extract_stamp_21x21(), fit_field_from_samples_core(), fit_moffat_soft_l1(), measure_2nd_moment_shape() (+7 more)

### Community 125 - "Module Cluster 125"
Cohesion: 0.18
Nodes (7): _field_readiness(), _angular_sep_deg(), assess_catalog_readiness(), CatalogPreflight, _in_cone(), _safe_float(), _safe_int()

### Community 126 - "Module Cluster 126"
Cohesion: 0.13
Nodes (4): CatalogQueryResult, builtin_test_catalog(), merge_patch_catalogs(), StarCatalog

### Community 127 - "Module Cluster 127"
Cohesion: 0.23
Nodes (5): convert_layout(), ImageLayout, normalize_image_layout(), to_channels_first(), to_channels_last()

### Community 128 - "Module Cluster 128"
Cohesion: 0.18
Nodes (6): compose_expanded_mosaic(), compute_union_bounds(), homography_from_wcs(), make_feather_weight_map(), MosaicBounds, MosaicResult

### Community 129 - "Module Cluster 129"
Cohesion: 0.32
Nodes (7): FftScratch, otf_transposed_from_kernel(), Rfft2Plan, rl_patch_weighted_3ch_core(), taper_weights_2d(), test_rfft2_irfft2_roundtrip_even_and_odd_h(), tv_and_rl_update_inplace()

### Community 130 - "Module Cluster 130"
Cohesion: 0.16
Nodes (11): bp_rp_to_teff_k(), ColorMode, BpRpMilli, None, TeffKelvin, decode_color_2b(), decode_star_6b(), MmapStarIndex (+3 more)

### Community 131 - "Module Cluster 131"
Cohesion: 0.19
Nodes (7): compute_gaia_bprp_calibration(), GaiaBprpParams, GaiaBprpResult, photometric_color_calibration_bprp(), query_color_catalog_for_wcs(), _resolve_teff_array(), _robust_clipped_median()

### Community 132 - "Module Cluster 132"
Cohesion: 0.20
Nodes (7): _estimate_dark_optim_scales(), _frame_k0(), dark_noise_objective(), DarkOptimParams, golden_section_dark_scale(), golden_section_dark_scale_traced(), _xp_of()

### Community 133 - "Module Cluster 133"
Cohesion: 0.18
Nodes (8): assess_image_gpu(), assess_images_gpu(), _coords(), _detect_batch(), iter_assess_files_gpu(), _load(), prepare_frame(), _read_fits()

### Community 134 - "Module Cluster 134"
Cohesion: 0.17
Nodes (5): measure_master_evidence(), self_check(), SelfCheckEvidence, SelfCheckVerdict, stamp_self_check()

### Community 135 - "Module Cluster 135"
Cohesion: 0.22
Nodes (6): compute_effective_focal_length_mm(), compute_effective_focal_length_mm_inner(), decoy_poisson_wcs_check(), decoy_poisson_wcs_check_inner(), error(), native_module()

### Community 136 - "Module Cluster 136"
Cohesion: 0.24
Nodes (8): build_star_index_rs(), build_star_index_v2_rs(), ConeQueryColorArrays, DominanceArrays, open_star_index_mmap_rs(), query_star_index_cone_color_rs(), select_dominance_stars_rs(), solve_plate_memmap_rs()

### Community 137 - "Module Cluster 137"
Cohesion: 0.19
Nodes (3): analyze_optics_qa(), render_aberration_map(), star_ellipse()

### Community 139 - "Module Cluster 139"
Cohesion: 0.24
Nodes (5): _convert_to_grbg_gpu(), _debayer_bilinear_gpu(), debayer_gpu(), get_cupy(), registration_batch_size()

### Community 141 - "Module Cluster 141"
Cohesion: 0.22
Nodes (5): nan_fraction(), outlier_safe_weights(), _plane_is_corrupt(), reject_corrupt_frames(), _strided_sample()

### Community 142 - "Module Cluster 142"
Cohesion: 0.26
Nodes (3): RejectionResult, sigma_reject(), SigmaRejection

### Community 143 - "Module Cluster 143"
Cohesion: 0.23
Nodes (11): ConeQueryArrays, fit_affine_2d(), MemmapSolveOutcome, open_or_get_mmap_index(), query_star_index_cone_rs(), radec_to_tangent_arcsec(), select_dominance_stars_core(), solve_plate_memmap_core() (+3 more)

### Community 144 - "Module Cluster 144"
Cohesion: 0.21
Nodes (5): _columns(), _data_dir(), entries_for_view(), _load_catalog_frames(), _run_annotate()

### Community 145 - "Module Cluster 145"
Cohesion: 0.29
Nodes (6): apply_satellite_trail_policy(), _box_mean_7x7_python(), _chord_interval(), detect_satellite_trail(), _detect_satellite_trail_python(), _rust_quality()

### Community 146 - "Module Cluster 146"
Cohesion: 0.24
Nodes (8): decoy_poisson_wcs_check_core(), decoy_poisson_wcs_check_rs(), KdNode, KdTree3, Point3, test_decoy_poisson_good_vs_dense_bad(), to_unit(), wrap_ra_signed()

### Community 147 - "Module Cluster 147"
Cohesion: 0.20
Nodes (3): is_gaia_offline(), _fetch_gaia_field_network(), query_gaia_field()

### Community 148 - "Module Cluster 148"
Cohesion: 0.22
Nodes (6): _cpu_keys_warp_batch(), _hot_wrap(), _dec(), _keys_remap_channel(), resample_registered_rgb(), _warp_tile_rgb_keys()

### Community 149 - "Module Cluster 149"
Cohesion: 0.25
Nodes (4): cosmetic_mosaic_batch_device_fast(), _ensure_cache_dir(), get_cosmetic_module(), _guard_defines()

### Community 151 - "Module Cluster 151"
Cohesion: 0.20
Nodes (5): compute_relative_quality(), filter_images_by_quality(), QualityScore, rank_images_by_quality(), select_best_images()

### Community 152 - "Module Cluster 152"
Cohesion: 0.25
Nodes (4): _gaia_position_candidates(), _header_has_wcs(), WcsMappingError, _world_to_pixel()

### Community 153 - "Module Cluster 153"
Cohesion: 0.24
Nodes (3): load_catalog(), radec_to_healpix(), save_catalog()

### Community 154 - "Module Cluster 154"
Cohesion: 0.24
Nodes (10): BayerPattern, Bggr, Gbrg, Grbg, Mono, Rggb, grbg_clean_green_superpixels_core(), grbg_to_raw_coord() (+2 more)

### Community 155 - "Module Cluster 155"
Cohesion: 0.27
Nodes (10): cfa_class_medians_f32_core(), cfa_class_medians_u16_core(), class_mads_cfa_f32_core(), exact_median_f32(), frame_stats_2d_f32_core(), frame_stats_2d_u16_core(), FrameStats2D, mad_only_from_hist_u16() (+2 more)

### Community 156 - "Module Cluster 156"
Cohesion: 0.22
Nodes (3): _tiny_unet(), __init__(), train_n2v()

### Community 157 - "Module Cluster 157"
Cohesion: 0.24
Nodes (6): read_tile_strided(), _estimate_frame_normalization_cfa(), _frame_stats(), _frame_stats(), frame_norm_scale_offset(), _norm_coefficients()

### Community 158 - "Module Cluster 158"
Cohesion: 0.27
Nodes (3): _clahe_preview(), preview_postprocessed(), fits_palette()

### Community 159 - "Module Cluster 159"
Cohesion: 0.33
Nodes (6): _base_tile_mb(), Plan, plan(), _rows_for(), _stage_weight(), _tile_bytes()

### Community 164 - "Module Cluster 164"
Cohesion: 0.32
Nodes (6): build_star_index_file_core(), build_star_index_v2_file_core(), clear_star_index_mmap_cache_rs(), encode_star_6b(), mmap_cache(), MMAP_INDEX_CACHE

### Community 167 - "Module Cluster 167"
Cohesion: 0.36
Nodes (3): debayer_grbg_rcd(), interpolate_colour(), _mean_of()

### Community 168 - "Module Cluster 168"
Cohesion: 0.29
Nodes (4): blockmean_probe(), _as_host(), _gate_fused_shifts(), prime_fused_gate()

### Community 169 - "Module Cluster 169"
Cohesion: 0.38
Nodes (3): factor_relative_kernel_core(), Fft2Plan64, next_fast_len_235()

### Community 170 - "Module Cluster 170"
Cohesion: 0.43
Nodes (6): compute_effective_focal_length_mm(), decoy_poisson_wcs_check(), extract_f64_scalar(), extract_f64_vec(), effective_focal_length_mm_core(), effective_focal_length_mm_rs()

### Community 172 - "Module Cluster 172"
Cohesion: 0.29
Nodes (3): _cosmetic_class_mads(), _cosmetic_mosaic_batch_device_reference(), _network_nanmedian()

### Community 174 - "Module Cluster 174"
Cohesion: 0.40
Nodes (5): compute_roundness_score_core(), measure_star_shapes_core(), median_fwhm_from_positions_core(), StarShapeFwhmReport, test_star_shapes_and_fwhm_round_vs_trailed()

### Community 175 - "Module Cluster 175"
Cohesion: 0.40
Nodes (3): tiled_background(), apply_tiled_background_in_memory(), _process_ch()

### Community 177 - "Module Cluster 177"
Cohesion: 0.33
Nodes (3): fdr_threshold(), _decimate_candidates(), _detect_star_candidates_psf_fdr()

### Community 178 - "Module Cluster 178"
Cohesion: 0.53
Nodes (5): nlmeans_denoise(), _denoise_plane(), _finalize_plane(), _prepare_plane(), _robust_sigma()

## Knowledge Gaps
- **11 isolated node(s):** `astrostack_core_rs`, `Int`, `Float`, `Mono`, `Grbg` (+6 more)
  These have ≤1 connection - possible missing edges. (Counts symbols only; 2195 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **31 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `StackError` connect `FITS Stack Error & Frame Guard` to `CUDA Memory & Class MADs`, `Stacking Backends (CPU/CUDA)`, `Auto-Finish & Alcyone Services`, `Module Cluster 128`, `Module Cluster 132`, `CFA Alignment & Normalization`, `Atomic Memmap & File I/O`, `Chronos Frame Screening Pool`, `Sentinel Raw FITS Repair`, `Module Cluster 141`, `FFT Phase Correlation`, `Local Bayes Denoise`, `Module Cluster 144`, `Auto PCC Decision`, `Autopilot Agent Config`, `Fused GPU Engine`, `NAFNet Starless Domain`, `Module Cluster 149`, `Preview & 8-bit Stretch Export`, `Module Cluster 152`, `Module Cluster 25`, `Module Cluster 27`, `Module Cluster 28`, `Module Cluster 157`, `Module Cluster 30`, `Module Cluster 31`, `Module Cluster 32`, `Module Cluster 29`, `Module Cluster 33`, `Module Cluster 37`, `Module Cluster 167`, `Module Cluster 46`, `Module Cluster 47`, `Module Cluster 175`, `Module Cluster 48`, `Module Cluster 178`, `Module Cluster 51`, `Module Cluster 55`, `Module Cluster 56`, `Module Cluster 185`, `Module Cluster 57`, `Module Cluster 59`, `Module Cluster 58`, `Module Cluster 73`, `Module Cluster 75`, `Module Cluster 78`, `Module Cluster 80`, `Module Cluster 84`, `Module Cluster 86`, `Module Cluster 97`, `Module Cluster 99`, `Module Cluster 101`, `Module Cluster 111`, `Module Cluster 112`, `Module Cluster 118`, `Module Cluster 125`?**
  _High betweenness centrality (0.110) - this node is a cross-community bridge._
- **Are the 27 inferred relationships involving `StackError` (e.g. with `AlcyoneV10Denoiser` and `NAFNetStarlessSeparator`) actually correct?**
  _`StackError` has 27 INFERRED edges - model-reasoned connections that need verification._
- **What connects `astrostack_core_rs`, `Int`, `Float` to the rest of the system?**
  _11 weakly-connected nodes found - possible missing edges._
- **Should `CUDA Memory & Class MADs` be split into smaller, more focused modules?**
  _Cohesion score 0.028985507246376812 - nodes in this community are weakly interconnected._
- **Why does `run()` connect `Chronos Frame Screening Pool` to `CUDA Memory & Class MADs`, `Auto-Finish & Alcyone Services`, `FITS Stack Error & Frame Guard`, `Module Cluster 134`, `Atomic Memmap & File I/O`, `CFA Alignment & Normalization`, `Fused GPU Engine`, `Module Cluster 145`, `Autopilot Agent Config`, `Beauty Metrics & Anchors`, `CLI Advanced Runner`, `Module Cluster 27`, `Module Cluster 28`, `Module Cluster 30`, `Module Cluster 160`, `Module Cluster 34`, `Module Cluster 47`, `Module Cluster 50`, `Module Cluster 51`, `Module Cluster 60`, `Module Cluster 86`, `Module Cluster 103`?**
  _High betweenness centrality (0.030) - this node is a cross-community bridge._
- **Are the 14 inferred relationships involving `stack_fits()` (e.g. with `.__enter__()` and `CudaBackend`) actually correct?**
  _`stack_fits()` has 14 INFERRED edges - model-reasoned connections that need verification._
- **Should `Stacking Backends (CPU/CUDA)` be split into smaller, more focused modules?**
  _Cohesion score 0.04424943988050784 - nodes in this community are weakly interconnected._