# HANDOFF — phiên làm việc tiếp theo

> Ngày: 2026-11-05 (tối) · Mục đích: chuyển giao toàn bộ trạng thái để phiên sau
> tiếp tục không cần đoán. Đọc trước: `README.md`, `08_PROGRESS.md`,
> `12_TEST_PLAN.md`, `reports/acceptance_825/RESEARCH_ARCHITECTURE_PERF.md`,
> `reports/acceptance_825/RESEARCH_CLEANING_PROTECTION.md`.

## 1. Trạng thái repo (chốt cuối phiên)

| Hạng mục | Giá trị |
|---|---|
| Git | HEAD = `0cfbaa3`; working tree: chỉ còn file báo cáo chưa commit (xem §5) |
| Full suite | `py -3.13 -m pytest -q` → **750 passed / 2 skipped / 0 failed** |
| Runtime chính | `py -3.13` (numba 0.68.1, cupy-cuda12x, PySide6) |
| Hardware | Ryzen 9 8940HX (16c/32t) · RAM 15.3GB · RTX 5060 8GB |
| Lệnh cấm | `python` thường (dép-less 3.13). Dùng `py -3.13` |

## 2. Chuỗi commit gần đây (tất cả đã verify)

| Commit | Nội dung |
|---|---|
| `7c4b43c` | star-recovery temporal gates (spread + median gap), soft priors, bounded batching |
| `59eb896` | integrate research-backed faint-signal (sp-hp/MTF render, PSF+FDR detection, opt_wmean+wavelet, inject-recover) |
| `7ab13a6` | **ROOT CAUSE fix**: registration highpass clip kills 60px shifts → smear 41px; sRGB encode; wavelet 60× |
| `76c8ddf` | **S5 fix**: color-coherent recovery (blobs 6810→217); cubic warp; research digests |
| `3795e7c` | **Gỡ native C/C++** (không build/không dùng; giữ trong history) |
| `0cfbaa3` | **Adaptive wave**: backend policy, hierarchical registration, Numba kernels |

## 3. Kết quả đo (đáng tin, để so sánh sau)

- Registration root cause: FWHM 41→4px; grid zero-offset vs Siril (158 pairs, top-50 48/50).
- S5 chroma blobs: 6810→217 (baseline S4 = 209); stars vẫn phục hồi (23k 5σ).
- Numba kernels (CPU): median 51/4K 164s→0.20s (~800×); à trous 3.28s→0.62s; fused rejection 30×4K 105s→1.64s.
- Registration hierarchical: 137→56ms/frame (parity 0.000px).
- CPU-only stack 50f: ~3m37s (pre-opt). Benchmark mới (post-opt) chưa đạt kỳ vọng — xem §4.
- Suite: 688→750 tests (62 mới).

## 4. VẤN ĐỀ MỞ (ưu tiên)

1. **Stack CPU registration chậm ~30× so với gọi trực tiếp** (16.4s/frame trong stack vs 0.5s/frame direct `_estimate_registrations`). Ghi nhận qua telemetry `phase_registration_s`; chưa tìm ra nguyên nhân (nghi: GIL/thread-pool/OpenBLAS oversubscription). **Cần điều tra trước khi tin vào benchmark CPU.**
2. **`detect_mode="psf_fdr"` chậm** (~40 phút/150 frames — 2 pass + mesh/PSF conv full-res). Cần GPU hóa (CuPy) hoặc giảm chi phí.
3. **Triển khai thiết kế signal-safe cleaning/protection** (từ `RESEARCH_CLEANING_PROTECTION.md`):
   - CR rejection (astroscrappy L.A.Cosmic, sigclip 4.5–5)
   - Streak mask (Hough/Radon: dài ≥20px, rộng ≤3px)
   - Hot-pixel temporal persistence (≥70% frames cùng tọa độ sensor)
   - Stack winsorize ±3σ (không xóa), weighted mean khi N≥30
   - Sky mesh ≥64px (có mask; cấm local aggressive)
   - Wavelet joint R/G/B mask
   - (Optional) GalDenoise U-Net self-supervised + gating robust stack
   - Group joint-fit (DAOPHOT-style) bảo vệ sao lân cận; residual → `uncertain`, không xóa
   - Mỗi bước kèm injection–recovery gate (ε(5σ)≥90%, CR≥97%, Δcolor<0.05 mag)
4. **Full-825 validation** với toàn bộ fix (v21 150-frame đã OK, chưa chạy 825 mới).
5. Adaptive policy: đã có `adaptive_backend` + `recommend_threads`; cần wire dùng thực tế trong từng op (hiện mới áp dụng ở lựa chọn device).

## 5. File mới / chưa commit

- `reports/acceptance_825/stepwise_50.py` (chuỗi S1–S5: S1–S4 sạch, S5 đã fix)
- `reports/acceptance_825/calibrate_noise_model.py` (gain 19.42 ADU/e-, bias 1018.3)
- `reports/acceptance_825/run_v21_validate.py` (render + ring SNR + xcheck)
- `reports/acceptance_825/RESEARCH_ARCHITECTURE_PERF.md`, `RESEARCH_CLEANING_PROTECTION.md`
- `docs/12_TEST_PLAN.md` (kế hoạch test tuần tự)
- `reports/acceptance_825/FINAL_v21_full.png` / `_ring.png`; `XCHECK_STARS.md/png` mới
- Các file lộn xộn chưa stage (proto_*.jpg, open_3d_architecture.bat, A/BIT_*.md...) — xem xét dọn.

## 6. Lệnh nhanh

```
py -3.13 -m pytest -q
PYTHONPATH=src py -3.13 -m astrostack.cli stack <frames> <out> --device cuda \
    --tile-mb 256 --workers 16 --overwrite --register-grbg --cfa-pattern GRBG \
    --registration-model translation --normalize addscale --combine opt_wmean \
    --opt-gain 19.4183 --opt-bias 1018.3 --opt-read-noise 0.0 \
    --star-recovery --star-recovery-detect-mode legacy
python scripts/render_master.py <master> <out.png> --subtract-bg 100   # default mtf + sRGB
```

## 7. Quy ước bắt buộc

- Cập nhật `08_PROGRESS.md` mỗi phiên; không `git add` FITS; chạy full suite trước khi báo xong.
- **GPU batch check** cho mọi phương pháp mới (directive — xem memory `gpu-batch-check-directive`).
- Test ≤150 frames (test150 staged); không chạy GPU tests trùng GPU stack.
