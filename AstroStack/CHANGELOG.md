# Changelog

Tài liệu ghi nhận các mốc thay đổi chính kể từ tag `single-layer-v1-clean` (`6acc356`).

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
