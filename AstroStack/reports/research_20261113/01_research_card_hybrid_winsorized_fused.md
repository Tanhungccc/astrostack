# Research card S4 — Hybrid moments-winsorized estimator cho fused (phiên bản "cao cấp" của kappa)

Ngày: 2026-11-13 · Trạng thái: DRAFT (chưa code) · Cha: ADR 33 amendment (F41), Canon F32/F35
Ngữ cảnh: user chốt hướng — **không hạ chất lượng để đổi tốc độ**; muốn phương pháp hybrid
vượt kappa thường, không trả giá RAM của winsorized O(N)-sort (bằng chứng bất khả thi streaming: ADR 33).

## 1. Domain contract

- Vào: batch CFA frames đã debayer → RGB `(H, W, 3)` float32 per frame, warp Keys-cubic về canvas
  reference (fused frame-major, card S3). N frames (thực tế 20–987).
- Ra: master `(H, W, 3)` float32 + telemetry NREJPIX-style; header `STACKMTH` mới.
- Ràng buộc: O(1) bộ nhớ per-pixel (chỉ accumulator `(H,W)`), bit-deterministic, resume-compatible
  (F34 contract), không sort bao giờ.

## 2. Thuật toán — "Analytic-bounds winsorization" (clamped mean, 3 pass)

Thay vì tìm biên winsorize bằng **sort từng pixel** (nguyên nhân O(N·logN) RAM/CPU của tiled
winsorized), biên được ước lượng **từ moment** của chính pixel, theo 2 vòng tự-hợp:

```
Pass 1 (đã có — F27/F31):  Σx, Σx², c   → µ₀ = Σx/c,  σ₀ = √(Σx²/c − µ₀²)
Pass 2 (đã có — kappa):    chấp nhận A = [µ₀−κσ₀, µ₀+κσ₀];  Σx', Σx²', c' trên mẫu đã chấp nhận
                           → µ₁, σ₁  (biên ROBUST: σ₀ bị nhiễm outlier, σ₁ sạch)
Pass 3 (MỚI):              y = clamp(x, µ₁−κσ₁, µ₁+κσ₁) trên MỌI mẫu;
                           master = Σy / c   (winsorized-mean với biên phân tích)
```

- **Không loại mẫu nào** ở pass 3 — mẫu gắt bị KẸP về biên (giữ flux, giữ SNR — đúng bản chất
  winsorized đã đo được ở F32/F35: kappa mất ~3% peak sao vì LOẠI, winsorized giữ vì KẸP).
- κ dùng chung 3.0/3.0 (nguồn: hợp đồng hiện tại của fused kappa, khớp Siril default).
- Tài liệu tương đương: đây là *sigma-clipped mean với replacement thay vì rejection*
  (PixInsight ImageIntegration gọi linear-clipping family; astropy `sigma_clip` + `winlimits`).

## 3. Công thức

```text
µ₁ = Σx' / c'                    (trên tập đã clip pass 2)
σ₁ = √(Σx²'/c' − µ₁²)            (σ của tập sạch — self-consistent)
y_i = min(max(x_i, µ₁−κσ₁), µ₁+κσ₁)
ŷ   = (Σᵢ y_i) / c               (c = số mẫu hữu hạn, không đổi ở pass 3)
Biên: NaN → không góp; c = 0 → pixel NaN master (giữ hợp đồng hiện tại).
```

## 4. References

- Siril `core/sigma_clipping.h/.c` (kappa schedule) — hợp đồng 3/3 đã pin trong fused.
- PixInsight ImageIntegration docs: *linear clipping / winsorized clipping* (ý niệm kẹp thay vì loại).
- Astropy `astropy.stats.sigma_clip` (cenfunc/stdfunc iterative — cùng họ tự-hợp 2 vòng).
- F32/F35: đo đạc nội bộ — kappa vs winsorized verdict-neutral, peak ratio 0,9686/0,9910.
- ADR 33 §Hệ quả: winsorized-sort streaming O(1) bất khả thi → Card này là đường đi lòng quanh.

## 5. Parameters

| Tham số | Giá trị | Nguồn |
|---|---|---|
| κ low/high | 3.0 / 3.0 | hợp đồng fused kappa hiện tại (Siril default) |
| Số pass | 3 (2 sweep warp: pass 1+2 gộp một sweep? — xem Open Q1) | thiết kế |
| combine CLI | `--combine hybrid` (hoặc `sigma-clip` nâng cấp?) | quyết định CLI khi implement |
| Checkpoint | cần thêm stage lưu µ₁,σ₁ map (~200 MB @4K f32) tại biên pass 2→3 | F34 |

## 6. File map

- `src/astrostack/stacking/fused_gpu.py` — pass 3 kernel (RawKernel clamp+accumulate), stage mới
  `winsor` sau `clip`; checkpoint mở rộng (meta thêm stage id — KHÔNG đổi layout cũ, append-only).
- `src/astrostack/cli.py` — eligible list + `_fused_unsupported` + header `STACKMTH=HYBRID`.
- CPU reference (golden anchor): `src/astrostack/stacking/winsorized.py` thêm `_reference_moments_winsorized`.

## 7. Pure interface

```python
def moments_winsorized_ref(
    samples: xp.ndarray,          # (N,) giá trị 1 pixel, float64
    kappa: float = 3.0,
) -> float:                        # xp-compatible, không I/O, deterministic
```

## 8. Golden tests

| Test | Input | Kỳ vọng | Tolerance |
|---|---|---|---|
| golden-Gaussian | N=50 × N(100, 5) + 2 outlier +2000 | µ_true ± 0.5σ/√N; KHÔNG mất flux | abs 0.2 |
| golden-train | satellite track synthetic 20× sky, 3/987 frame | track bị KẸP về biên, không lún vào master | p99 |
| parity | CPU ref vs fused GPU cùng frame | bit-equal hoặc ≤1e-6 | 1e-6 |
| resume | crash giữa pass 3 | output ≡ chạy liền (F34) | bit-equal |
| vs-golden-tiled | NGC7293 + NGC7023 vs tiled winsorized master | peak ratio ≥ 0.99, |Δ| median ≤ 1 ADU | gate |
| edge | pixel c=1 (đơn mẫu) | = mẫu đó, không NaN | — |

## 9. Perf budget

- Chi phí pass 3 ≈ 1 sweep warp thêm: fused-sigma 10,2 s → dự kiến ~15–16 s (50×4K).
- Gate ADR-32: ≥2× so tiled-winsorized (7m26s → ta đo được ~28×, dư đa).
- Gate chất lượng: **peak-ratio so tiled-winsorized ≥ 0,99** (kappa thường chỉ 0,9686) — đây là
  bằng chứng "cao cấp hơn kappa", nếu fail = reject card.

## 10. Fallback

- GPU fail giữa pass 3 → StackError loud (không silent-CPU), resume từ checkpoint stage `winsor`.
- Kernel compile fail → BackendError(`nvrtc_compile_failed`) như warp hiện tại.

## 11. Open questions

1. **Pass 1+2 gộp 1 sweep?** Pass 2 cần µ₀,σ₀ toàn map → phải chạy SAU pass 1 → 3 sweep warp
   (1,8 s × 3 ≈ OK cho 50×4K nhưng M33 987 frame thì mỗi sweep ~1 phút). Có thể gộp pass 2 vào
   pass 3 (tính µ₁,σ₁ rồi clamp ngay trong cùng sweep, chấp nhận biên hơi kém robust hơn) → 2 sweep.
   Quyết định khi implement, đo trước.
2. Checkpoint lưu µ₁,σ₁ (200 MB) hay cho phép re-chạy pass 2 khi resume (đơn giản hơn, +1 sweep
   chỉ khi resume)? Đơn giản hơn: **re-run pass 2 từ stage boundary**, checkpoint chỉ cần thêm
   stage-id `winsor` + boundary sau pass 2.
3. Tên CLI: `hybrid` vs `winsorized-hybrid` vs nâng cấp tại chỗ `sigma-clip`? (Đề xuất: mode mới
   `hybrid`, giữ kappa nguyên vẹn để A/B.)

## Liên kết

- [[10_Architecture/Fused engine (frame-major)]] · [[00_Index/Canon — Đã chốt]] (F32, F35, F41)
- [[50_Lessons/Nợ kỹ thuật và rủi ro]] (R5: band màu — card này KHÔNG sửa band, band là bệnh
  normalize-per-frame; xem R5)
