# Research Card — Master denoise: N2V rework vs classical (BM3D)

- Date: 2026-11-08 · Status: **rev 2** (neutral-duyệt: DUAL-MODE runtime — user tự chọn traditional hoặc N2V)
- Target phase: P4 · Plan ref: §2.14 + items 20-23 tail (denoise C36)
- Primary digests: `reports/research_20261108/digest_n2v_research_a1.md` (web/SOTA,
  14 refs), `..._a2.md` (local audit), `..._a3_redteam.md` (critique).

---

## 0. Executive summary (đọc nhanh)

1. **Hỏi đúng câu**: mục tiêu là denoise MASTER (stack linear) giữ tín hiệu
   mờ — KHÔNG phải phục hồi sao bị Seestar AI xóa (bài toán khác: recovery).
   **Confound đã ghi nhận**: Seestar per-frame AI star suppression (~13% sao còn
   nguyên) có thể làm nhiễu gate flux — control bắt buộc (§8).
2. **Bằng chứng văn liệu trùng khớp lỗi của ta**: PAU Survey (arXiv:2611.05447,
   preprint ~1 tuần) ghi nhận N2V chuẩn làm **underestimate flux sao mờ thật** —
   đúng mode "OOD ăn tín hiệu mờ". Fix: bounded-output + flux-aware loss +
   đánh giá photometric. **Cảnh báo red-team**: mức độ chuyển dịch recipe chỉ ở
   mức abstract; `flux_weight=0.3` là placeholder → thay bằng grid TBD (Q2).
3. **SOTA 2024-2026** không có ứng viên áp dụng trực tiếp cho master đã stack.
4. **Classical còn dư địa**: BM3D reference non-learning; **nhưng giả định
   Gaussian σ vô hướng mâu thuẫn dữ liệu Poisson/read-noise-0** → cần kế hoạch
   sigma-map/VST tại §2.2 (measure-first, không chỉ citation).
5. **Trình tự thay đổi (theo red-team)**: KHÔNG fund song song (A)+(B). Chỉ
   làm **(B) khi Phase-0 discriminator (§2.5) chứng minh (A) chưa đủ**.
   **rev 2 (user quyết định)**: sản phẩm cuối là **DUAL-MODE runtime** — người
   dùng chọn `--denoise-mode traditional` (wavelet + NL-means + BM3D) hoặc
   `--denoise-mode n2v` (ONNX đã train) ngay trong CLI/GUI; cả hai đường đều
   phải qua gates §8. Thứ tự triển khai: sliver (A) + harness trước, (B) khi
   có tổng thể gian + dữ liệu train.
6. **Mô hình N2V hiện tại CHẾT âm thầm** + onnxruntime CPU-only (xem §0 cũ).

## 1. Goal

Quyết định và triển khai denoise master tốt nhất với bằng chứng:
- **(A) Giữ classical, thêm BM3D** làm default nếu vượt gate.
- **(B) N2V rework theo recipe PAU** (bounded-output + flux-aware loss + validation
  + augment + fix scale) chỉ khi (A) chưa đủ và gate photometric đạt.
- Cả hai đều không được ăn sao thật / ring (gates §8).

## 2. Algorithms

### 2.1 Baseline hiện tại (A2 §2)
a-trous wavelet W1-W3 (postprocess.py), NL-means `nlmeans_denoise`, epf. Thứ tự
bắt buộc: N2V/denoise trên linear TRƯỚC background extraction (NaN/OOD đã ghi).

### 2.2 (A) BM3D trên linear
- BM3D: collaborative filtering, chuẩn reference non-learning; VBM3D cho video.
- Triển khai: kiểm tra gói (bm3d/pybm3d) license + API; dự kiến module
  `denoise/bm3d.py` wrapper. **Sigma KHÔNG phải vô hướng Gaussian**: dữ liệu
  Poisson-limited + read-noise-0 (noise model: gain 19.42 ADU/e-, bias 1018.3)
  → dùng sigma-map theo vùng (per-tile σ ước lượng từ noise model + residual)
  hoặc xét VST (Anscombe) như ngưỡng; probe đo trước khi freeze (Q3).
- Gate: ring SNR ≥ baseline, star flux hard gate, σ background không tăng (mới).

### 2.5 Phase-0 discriminator (bắt buộc TRƯ�ỚC khi fund (B))
- Kéo dài `scripts/inject_recover_ring.py` — hiện chỉ hỗ trợ `off|wavelet` —
  thêm nhánh `bm3d` (và `n2v` tái dùng model hiện có nếu muốn) để chạy 1
  phép đo rẻ: ring SNR + faint-flux recovery trên cùng fixture.
- **Exit criteria**: nếu BM3D + wavelet đạt gates §8 → chốt (A), đóng (B).
  Chỉ khi (A) thất bại gate photometric → mở (B) N2V rework theo PAU.

**Kết quả Phase-0 đã đo (2026-11-08, 10 frames mean-combine, sigma 58, seeds 3):**

| amp | wavelet frac / SNR_den | bm3d(np) frac / SNR_den |
|---|---|---|
| 8 | **0.931** / 107.7 | 0.866 / 204.6 |
| 16 | 1.100 / 268.3 | **1.112** / 597.8 |
| 32 | 0.980 / 450.9 | **0.991** / 892.6 |

- Wavelet đạt gate faint-fraction ≥0.90 tại 8 ADU; BM3D cho SNR ~2× nhưng
  **trượt faint (0.866)** tại 8 ADU (profile refilter/vn/lc không cải thiện —
  np là fair pick).
- Kết luận: KHÔNG chốt một chiều — dual-mode giữ cả hai: `wavelet` = default
  (zero-regression, giữ faint), `bm3d` = tùy chọn SNR-cao. Mở (B) N2V vẫn
  cần Phase-0 mở rộng (faint-fraction gate của BM3D thất bại là động lực,
  nhưng evidence hiện tại chưa đủ để fund training).

### 2.3 (B) N2V rework (PAU recipe + gaps A2) — CHỈ khi Phase-0 cho phép
- Bounded-output layer (sigmoid/tanh trên output hoặc clamp learnable) — ngăn
  NaN/OOD.
- Loss flux-aware: phạt sai lệch tổng flux/ring trên mask blind-spot (photometric,
  không chỉ MSE). **Dạng loss TBD — grid `flux_weight ∈ {0.1,0.3,0.5}` + kiểm
  tra tính hợp lệ toán học (red-team: blind-spot total-flux loss "sketchy").**
- Fix scale: thay global 99.9th-pct (nén cấu trúc mờ) bằng per-crop robust scale
  + sidecar (đã có) + local normalization cho faint.
- Validation split + augmentations (flip/rot90, crop diversity), multi-stack
  pretrain → finetune per-target.
- Fix mono/2D crash (n2v.py:116 broadcast).
- Export ONNX + **bắt buộc onnxruntime_gpu** (hiện CPU-only silent — fallback
  policy §10).

### 2.4 Loại trừ
- DIP: không (chi phí/iter, không cải thiện đã biết).
- ASTERIS: không (cần multi-exposure, không hợp master đã stack).

## 3. Data flow

| Stage | Input → Output | Ghi chú |
|---|---|---|
| train | stack linear (channels-first) → crops 128/256 | từ `bench_siril/in/` 50× NGC7293 GRBG master hoá opt_wmean + M45 221-frame (cross-field) |
| N2V | crop → denoise → mask blind-spot loss | trước BE |
| ONNX | net.eval() → ONNX dynamic axes | kèm sidecar scale/source/version |
| inference | master → tile 512 luma → trả lại | trước BE, chỉ khi sidecar khớp, else loud |
| BM3D | master linear → denoise | deterministic, không cần train |

## 4. File map

| File | Thay đổi |
|---|---|
| `src/astrostack/ai/n2v.py` | rework §2.3 (giữ signature train_n2v, thêm flags) |
| `src/astrostack/denoise/bm3d.py` (mới) | wrapper BM3D chuẩn hoá |
| `src/astrostack/ai/onnx_denoise.py` + `model_manager.py` | route `onnxruntime_gpu`; loại silent CPU fallback |
| `src/astrostack/postprocess.py` | thêm mode `bm3d`; thứ tự trước BE |
| `src/astrostack/cli.py` | `--denoise-mode bm3d|n2v|wavelet|nlmeans` |
| `scripts/inject_recover_ring.py` | thêm flag denoiser-mode (A2 §5) |
| `tests/test_denoise_ab.py` (mới) | A/B gates §8 |

## 5. Interfaces (pure, xp-compatible)

```python
# n2v.py
def train_n2v(stack_path, out_path=None, iterations=400, batch=8, crop=128,
              seed=0, validate_split=0.1, augment=True, flux_weight=0.3,
              bounded_output=True) -> Path
# denoise/bm3d.py
def bm3d_denoise(image, sigma, *, tile=64, step=16) -> np.ndarray
# postprocess
def denoise_master(image, mode="bm3d", sigma=None, ...) -> np.ndarray
```

## 6. Params & defaults

| Param | Default | Nguồn |
|---|---|---|
| `flux_weight` | 0.3 | PAU recipe (cần khảo sát) |
| `bounded_output` | True | PAU (arXiv:2611.05447) |
| `validate_split` | 0.1 | mới |
| BM3D sigma | từ noise model (Ước lượng §2.2) | đo |
| `--denoise-mode` | `wavelet` (giữ nguyên) | zero-regression |

## 7. Edge cases

1. **Mono/2D** stack: n2v.py hiện crash → fix hoặc reject loud.
2. **OOD** (BE xong mới denoise): cấm bằng thứ tự + gate.
3. **Sidecar miss/lệch**: pipeline auto phải **loud** (đã ghi ở §0.6), không
   silent fallback.
4. **ONNX EP**: không có onnxruntime_gpu phù hợp → raise thay vì chạy CPU.
5. Ring/sao: hard gates §8 không cho phép đánh đổi.

## 8. Test plan (executable — mọi gate phải có nguồn dữ liệu chạy được)

| Gate | Công cụ | Pass |
|---|---|---|
| Ring SNR | inject_recover_ring (+denoiser-mode: bm3d/n2v) trên fixture synth | ≥ baseline hiện tại (ring SNR 0.931 scoreboard) |
| Faint-flux recovery | inject_recover_ring amp recovery | ≥0.90 (off-arm) |
| Sao thật (canary) | **Dữ liệu nguồn mới**: master từ `bench_siril/in/` 50× NGC7293 (opt_wmean) — F50 cũ đã bị dọn | flux ratios 0.8–1.2 |
| Confound Seestar | control: chèn sao đã biết (injection) trên master + so sánh giữa vùng xung quanh sao bị suppression giả lập | không lệch >5% |
| ΔE2000 | **Định nghĩa lại**: không tính trên linear pre-WB — áp sau WB/neutralize (hoặc bỏ qua giai đoạn denoise, giữ cho stretch) | median ≤2 (post-WB) |
| σ background | đo σ vùng sky trước/sau denoise | không tăng >10% |
| Cross-field σ | M45 subset vs NGC7293 master | không tái hiện blow-up 6.16→9.35 |
| Hot pixels | đếm hạt nóng (top-0.1%) | không tăng |
| Cost | wall/đổi | báo cáo |

## 9. Perf budget

- BM3D 4K: ~i vài giây/khung CPU (đo trước freeze).
- N2V train 10k iters ≈ 320s GPU (A2); ONNX tile 512 luma ≈ ms.
- Không cần gate riêng (denoise ≪ stack).

## 10. Fallback policy (no-silent-fallback)

1. Thiếu model/sidecar → `StackError` loud kèm hướng dẫn train.
2. Thiếu onnxruntime_gpu → raise (không rơi CPU).
3. mọi mode sai → ValueError.

## 11. Open questions

| # | Hỏi | Bằng chứng cần | Blocks |
|---|---|---|---|
| Q1 | Dữ liệu train đủ chưa (50× NGC7293 + M45 cross-field)? | A/B valid | (B) |
| Q2 | Dạng flux-aware loss + `flux_weight` grid — hợp lệ toán học? | injection-recovery num | (B) |
| Q3 | BM3D impl nào (license/API) + sigma-map/VST chuẩn? | probe Phase-0 | (A) |
| Q4 | Có nên ship model do ta train làm default? | gates §8 | default |
| Q5 | ΔE2000 sau WB có đạt ≤2 dưới denoise không | đo | (A)/(B) |

*Card 55 rev 1. Sources: digest A1 (arXiv:2611.05447, 2412.04648, 2404.09389, 2602.17205, Noise2Self) + digest A2 (audit file:line) + digest A3 (red-team). Red-team verdict: skeleton sound; gates làm executable + measure-first trước user review — đã khắc phục ở rev 1.*
