# Changelog

Tài liệu ghi nhận các mốc thay đổi chính kể từ tag `single-layer-v1-clean` (`6acc356`).

## [AP-41b] — CuPy GPU RawKernel Accelerator cho Spatially-Varying PSF Deconvolution (<3s 4K) (2026-12-06)

### Nổi bật (Release Highlights)
- **Đường tăng tốc CuPy GPU không biên dịch NVRTC theo shape (`src/astrostack/ai/spatial_deconv_gpu.py`):** Triển khai 6 pure-C `cp.RawKernel` biên dịch sẵn (`gaussian_h_f32`/`gaussian_v_f32`, `dilate_offs_f32`, `dilate_box_h_f32`/`dilate_box_v_f32`, `pack_sky_cells_f32`, `check_active_tiles_u8`, `tv_rl_update_fused_f32`), gom nhóm OLA theo `(fft_h, fft_w)`, tái sử dụng lát `(tile, ch)` còn hoạt động (`plan_cache` 24 slot, `batch_tiles <= 6`), giải phóng pool sạch qua `free_cupy_pools()` sau mỗi lượt.
- **Tích hợp & Fallback an toàn (`spatial_deconv.py`, `services.py`, `pilot/run.py`, `cli_advanced.py`, `gui/main_window.py`):** Tham số `use_gpu: bool = True` + cờ `ASTROSTACK_DISABLE_GPU=1`, tự fallback tường minh về Rust CPU (`deconv.rs`) khi thiếu CuPy/lỗi CUDA/`OutOfMemoryError` kèm provenance (`AP41BKND`, `fallback_reason`, `peak_vram_mb`).
- **Hiệu năng 4K, VRAM & Parity trên 7 Master thật (`RTX 5060 Laptop` + `NAFNet CUDA EP`):**
  - `M 87` (`SINGLE_LAYER`): **`1.828 s`** (`ola = 0.65 s`, cold `1.90 s` vs Rust CPU `6.201 s`), VRAM `1213.4 MB`, parity `5.02e-6`.
  - `SPLIT_LAYER` 4K: **`M 42` `2.621 s`** (CPU `11.095 s`, VRAM `1276.2 MB`, parity `8.69e-6`), **`M 45` `2.474 s`** (CPU `10.576 s`, VRAM `1291.4 MB`, parity `1.80e-6`), **`C34_LP` warm đơn lẻ `2.895 s`** / quét chuỗi 7 master **`3.194 s`** (CPU `13.997 s`, VRAM `1331.0 MB`, parity `7.41e-6`), **`NGC 7023` `1.155 s`** (`601.1 MB`, parity `2.55e-6`).
  - `M 31` (`SKIP_NYQUIST`, `0.585 s`) & `NGC 7293` (`SKIP_UNCERTAIN`, `0.100 s`): `bit_identical = True`, `RingIndex [10k..52k] == 0` (`7/7` master), `seam = 0.00000 ADU`, `|dFWHM_RG| <= 0.128 px`, `pcc_drift <= 0.0167 mag`, `0` rò rỉ VRAM CuPy sau lượt kết thúc.
  - Pytest (`tests/test_ap41_spatial_deconv.py`): `9 passed, 0 failed`; toàn bộ 6 bộ hồi quy mục tiêu: `56 passed, 0 failed`.

---

## [AP-41] — Spatially-Varying PSF Field & Layer-Aware OLA Deconvolution (Rust CPU + Production) (2026-12-06)

### Nổi bật (Release Highlights)
- **Lõi Rust CPU tốc độ cao (`#![deny(unsafe_code)]`, `rust/astrostack_core_rs/src/deconv.rs`):** Port trọn vẹn 2 chặng nóng sang Rust song song hóa `rayon` + `rustfft` + `transpose`: (1) đo bản đồ PSF `3×3 Poly2+Ridge` + Moffat soft-L1 IRLS (`psf_s = 0.53–0.81 s` trên ảnh 4K `3840×2160`, kẹp biên thiếu góc `obs_hi = max * 1.06`), và (2) OLA Target-PSF Wavelet-RL có cache plan FFT 2D, streaming TV-RL tại chỗ và `BrightDamp 100..900×σ` + `w_sig_3` + lịch lặp theo excess từng kênh `iters_rgb` (Rust ON 4K: **`SINGLE_LAYER` `ap41_s = 6.40 s`** [`ola_s = 4.38 s` trên `M 87`], **`SPLIT_LAYER` `ap41_s = 10.3–17.0 s`** [`ola_s = 5.58–9.73 s` trên `C34_LP`/`M 42`/`M 45`, gồm 2 lượt OLA sao + starless, tiền/hậu lọc hình thái 2 pass và `measure_after`]; parity `<= 2.42e-6` so với fallback Python).
- **Kiến trúc Layer-Aware `B-Core` & Cổng an toàn (`src/astrostack/ai/spatial_deconv.py`):** Chạy `SPLIT_LAYER` (nối tuyến tính qua hook `post_separation_fn` trong `NAFNetStarlessSeparator.separate_dual_range` trước GHS/DeepStretch/ExactUnscreen) cho `HDR_CORE`, `REFLECTION_CLUSTER`, `FAINT_EMISSION_LP`, và `SINGLE_LAYER` Sky-Isolated cho `COMPACT_GALAXY_STARFIELD`. Tự động bỏ qua an toàn với nhánh `SKIP_NYQUIST` (`G <= 2.15 & corner <= 2.30` hoặc `min(G,B) <= 1.85`), `SKIP_UNCERTAIN`, `SKIP_NO_PSF`, bảo toàn sàn `>= 1.80 px` và bảo toàn nguyên vẹn mask `NaN` rìa dither.
- **Tích hợp Production & Provenance (`0` lượt đọc đĩa thêm Chronos Đ4):** Nối vào `integration/services.py`, `pilot/run.py` (`plan_audit["spatial_deconv"]`, `left_out_by`, stamp FITS `AP41MODE`/`AP41FWHI`/`AP41FWHO`/`AP41ABRN`/`AP41SKIP`), `ai/agent.py`, `cli_advanced.py` (`--spatial-deconv` / `--no-spatial-deconv`), và GUI `main_window.py` + `session_state.py` (checkbox *"Khử chập PSF 4 góc (AP-41)"*, tôn trọng user pin và giữ mặc định OFF khi `scene_regime_auto=False`).

### Kiểm định & E2E 7 Master Thật
- `cargo clippy --offline -- -D warnings`: `0` cảnh báo | `cargo test --offline --no-default-features`: `28 passed, 0 failed`.
- `pytest` (7 bộ hồi quy, `QT_QPA_PLATFORM=offscreen ASTROSTACK_DISABLE_RUST=0`): `80 passed, 0 failed, 0 skipped`.
- E2E 4K thật (`M 42`, `M 45`, `M 31`, `M 87`, `NGC 7293`, `C34_LP`, `NGC 7023`): `0/51` sao trung-sáng `[10k..52k]` bị Gibbs ring (`ring_idx_max <= 0.89`), `seam_excess = 0.00000 ADU`, `|dFWHM_RG| <= 0.134 px`, `pcc_drift <= 0.0167 mag`, `fwd_RMSE_Poisson = 0.769–1.735`, giảm độ dẹt 4 góc `38.2%–63.7%` trên các mục tiêu kích hoạt (`M 31` `SKIP_NYQUIST`, `NGC 7293` `SKIP_UNCERTAIN`).

---

## [AP-40] — AI Scene/Regime Classifier (< 5 ms, Chronos Đ4) (2026-12-06)

### Nổi bật (Release Highlights)
- **Phân loại ngữ cảnh thiên thể siêu nhẹ trên RAM (`< 5 ms`, `0` lượt đọc đĩa thêm):** Đóng gói mô hình `ModelA-MLP16` ([ap40_regime_mlp16.json](src/astrostack/models/ap40_regime_mlp16.json), `492` tham số, `tau = 0.62`, `T = 2.70`, `d_lim = 3.20`) phân tách 4 nhóm `{HDR_CORE, REFLECTION_CLUSTER, FAINT_EMISSION_LP, COMPACT_GALAXY_STARFIELD}` kèm nhánh fallback bảo thủ `UNCERTAIN` khi `conf < tau`, sai lệch phân phối (`d_ood > d_lim`), `band in {"unknown", "mixed"}`, hoặc lỗi toàn vẹn tín hiệu/mono/`NaN > 50%`.
- **Hạt nhân song trùng Rust/Python (`|Rust - Python| <= 2.38e-7`):** Triển khai `ap40_extract_and_infer_rs` trong `rust/astrostack_core_rs/src/finish.rs` (`#![deny(unsafe_code)]`, `rayon` + mạng chọn trung vị 5×5 8-lane SIMD Batcher + zero-copy `(3,H,W)`/`(H,W,3)`) cùng fallback thuần Python trong `src/astrostack/pilot/scene_classifier.py` (`3.25–3.53 ms` median / `3.71–3.97 ms` P95 trên 4K CPU).
- **Điều phối có chọn lọc, tôn trọng pin người dùng & tách độc lập Wavelet HDR:** Nối qua `services.py`, `pilot/run.py`, `ai/agent.py`, `cli_advanced.py`, `gui/main_window.py` và `ai/nafnet_starless.py`; chỉ tự kích hoạt `NAFNet Starless v3c.1` cho `{HDR_CORE, REFLECTION_CLUSTER, FAINT_EMISSION_LP}`, giữ `COMPACT_GALAXY_STARFIELD` (`M 31`, `M 87`, `M 33`, `C 6`) tắt NAFNet mặc định và tách cổng `gamut_ceiling_wavelet_hdr(..., auto_only=True)` độc lập, giữ `UNCERTAIN` bit-identical với mặc định và ghi provenance `AP40CLS`/`AP40CONF`/`AP40MOD` + `plan.json`.

---

## [AP-36c.1] — NAFNet Starless v3c-polish, Signal-Gated Deep Stretch & Rust Core (2026-12-05)

### Nổi bật (Release Highlights)
- **Tách sao sạch hơn trên sao bão hòa mạnh và tinh vân phản xạ:** Đóng gói mô hình `src/astrostack/models/nafnet_starless_v3c.onnx` kết hợp bộ sửa lõi cục bộ bảo toàn hướng sợi khí (`Wide-Halo Azimuthal-Aware Repair`), xử lý dứt điểm hố donut tâm M 45 Alcyone và vết mắt bò đỏ / đĩa quầng tròn quanh 52 Cygni.
- **Kéo sâu tinh vân yếu mà vẫn giữ nền trời sạch:** Cơ chế `Signal-Gated Local Deep Stretch` tự động tách mặt nạ tín hiệu khi nền trời có nhiễu mây yếu (`delta_d` toàn cục bị khóa bởi `sig_eff`), giúp nổi khối vành tinh vân (`NGC 7293`, `C34_LP`) trong khi giữ độ lệch chuẩn 4 góc gần như ổn định.
- **Bảo vệ vi tương phản lõi HDR:** Bổ sung `HDR Core Roll-Off` trên kênh kết hợp luminance–maxRGB, giữ nguyên cấu trúc sợi cận lõi M 42 Trapezium (`clip99 = 0.00%`) đồng thời kéo sâu dải bụi ngoại vi.
- **Tăng tốc 4K bằng Rust an toàn bộ nhớ:** Thêm kernel `masked_lerp_01_rs` vào `astrostack_core_rs` (cùng `build_6ch_dual_range_rs` và `exact_unscreen_recompose_rs`, `#![deny(unsafe_code)]`, song song hóa `rayon`), giữ tổng 5 chặng chính 4K ở mức `5.4714 s`.

### Chi tiết kỹ thuật (`v3c` / `v3c.1`)
- **Mô hình & Định lượng (`nafnet_starless_v3c.onnx`, 11,950,976 bytes, `allow_tf32=False`):**
  - Val PSNR: `52.19 dB` | SSIM: `0.99677` | `G8 onnx_cuda_parity = 6.56e-7` | `G9_4K = 2.566 s` | `G10 seam_512 = 0.3862 ADU`.
  - Bảo toàn thiên thể hard-negative: `M 87 = 99.37%`, `NGC 7023 = 99.43%`.
  - M 42 HDR: `clip >= 0.99 = 0.00%`, tương phản cục bộ Cột 4 / Anchor đạt `94.94%` (`GradX`) và `95.47%` (`Laplacian`).
- **Xử lý cục bộ sao siêu bão hòa lệch trần (`src/astrostack/ai/nafnet_starless.py`):**
  - `_repair_wide_halo_filament_patch`: Pha A trừ bệ quầng đối xứng tâm `P25(r)` trên `r = 0..64 px` (giữ nguyên bit pixel ngoài `r >= 64 px`); Pha B lấp lõi định hướng theo điều hòa góc bậc `m = 2` (`r <= 18 px`, feather cosine `12..22 px`) kèm tổng hợp `sky-grain` đồng phổ.
  - Trên `C34_LP` (52 Cygni): `off-filament halo(16..34) = -0.13 ADU` (`span = 0.15`), `off-filament core(0..12) = +0.31 ADU` (`span = 0.36`), sai lệch dọc sợi `1.0%`, thời gian thực thi `35.62 ms`.
  - `repaired_stars = 0` trên `M 45`, `M 42`, `NGC 7293`, `M 87` và `NGC 7023`.
- **Rust Core & Hiệu năng 4K (`3840x2160`, `tile=768`, `overlap=32`, `bright_repass=True`, `starless_deep=True`):**
  - Parity `|Rust - Python| <= 1e-5` cho cả 3 kernel trong `rust/astrostack_core_rs/src/finish.rs` (`build_6ch_dual_range_rs`, `exact_unscreen_recompose_rs`, `masked_lerp_01_rs`).
  - Rust ON (`ASTROSTACK_DISABLE_RUST=0`, kích hoạt `repass = 3`): tổng 5 chặng chính `timings_s.total_s = 5.4714 s` (`prep_6ch = 0.4924 s`, `onnx_main = 1.7869 s`, `repass = 1.1952 s`, `starless_deep_ghs = 1.1283 s`, `recompose = 0.8686 s`), tổng thời gian thực trọn hàm `separate_dual_range` (`wall_s`, bao gồm hoàn nguyên tuyến tính, `radial_chroma_clamped_core_repair`, `scnr_green`, `sl_anchor_01`) là `7.1112 s`.

### Kiểm định
- `starless_lab_v1/tests/test_starless_lab.py`: `15 passed, 0 failed`.
- `AstroStack/tests/test_ap36_hdr_nafnet.py` + `tests/test_finish_crop_border.py`: `14 passed, 0 failed` (0 `RuntimeWarning`).
- Toàn bộ `AstroStack/tests/`: `2,333 passed, 25 skipped, 0 failed` (0 phát sinh `RuntimeWarning` từ `nafnet_starless.py` hoặc `hdr_wavelet.py`).

---

## [AP-36b (v3b)] — Dual-Range Runtime, Vá thượng nguồn & Vệ sinh biên (tiền nhiệm `v3c`)

Các thay đổi nền tảng được hợp nhất từ nhánh `AP-36b v3b` sau tag `single-layer-v1-clean` (`6acc356`):
- **Dual-Range ONNX Runtime & Recomposition (`src/astrostack/ai/nafnet_starless.py`, `rust/astrostack_core_rs/src/finish.rs`):** Thêm biến đổi 6 kênh `build_6ch_dual_range_chw` / `build_6ch_dual_range_rs`, Bright-Star Centered Re-Pass trên sao bão hòa gần ranh tile, `Exact Unscreen` (`exact_unscreen_recompose_rs`), và khung nền `stretch_starless_deep` giới hạn mây nền `30–120 px`.
- **Vá thượng nguồn & Vệ sinh biên:**
  - Cập nhật `_detect_legacy_edge_trim` (`src/astrostack/integration/services.py`) để làm sạch dải viền lệch màu trước bước nền.
  - Chuyển padding `reflect` sang `edge` tại `src/astrostack/ai/alcyone_v10.py` và `nafnet_starless.py`.
  - Chặn cảnh báo `RuntimeWarning: divide by zero` trong `src/astrostack/hdr_wavelet.py` theo mục Radar #3.
