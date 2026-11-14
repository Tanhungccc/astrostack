# Research Card — Unclip (saturation recovery PSF-model) cho AstroStack

- Date: 2026-11-07 · Status: draft (sẵn sàng code)
- Target phase: P5 (post/recovery) · Plan ref: BUILD_PLAN_FROM_SCRATCH.md §2.11/§2.14 (mục 4 decision synthesis)
- Primary sources: `R2_Risks_and_AB_design.md`, `R4_internet_fringe_scnr_sat.md`, `R5_papers_color_psf.md` (reports/research_20261107/); Siril `src/filters/synthstar.c:666-848` (reprofile_saturated_stars); Lupton 2004 (arXiv:astro-ph/0312483) §III; Trujillo 2001 (arXiv:astro-ph/0109067); GLACiAR (arXiv:1805.08985).

Team rule: *research kĩ lưỡng rồi mới code* — implementation bắt đầu sau card này được duyệt.

---

## 1. Goal

Phục hồi sao **bão hòa (saturated, 65535 trên uint16 / clip float)** trong master/recovery bằng mô hình PSF — thay thế core clip bằng Gaussian fit `lum−bg` + blend mượt, **không** rescale toàn ảnh (bug Siril), có gate injection-recovery. Mục tiêu: M45 65535-heavy (hàng trăm/frame) không còn core phẳng trắng, flux ±3% / peak ±5%.

## 2. Algorithms

### 2.1 Pipeline (từ Siril `reprofile_saturated_stars`, đã sửa bug)

1. Detect stars (cơ chế star_finder hiện có của AstroStack — reuse, không port peaker).
2. Với mỗi sao `has_saturated`:
   - `size = 5 × max(fwhmx, fwhmy)` (odd, cap 1024) — `synthstar.c:774-778`.
   - Gaussian kernel: `makegaussian(size, fwhmx, lum−bg, xoff, yoff, ratio, angle)` — `:785`.
   - Blend phần > sat — `replace_sat_star_in_buffer` `:226-308`:
     - `synthfactor = (orig < sat) ? 1 − (sat−orig)/sat : 1`
     - `new = max(synth×synthfactor + orig×(1−synthfactor) − sat, 0)`
   - **SỬA BUG**: median-blur 3×3 (`median9f`) trên vòng `2/3·half` — Siril có loop copy-back **dead code** `for(psfx=size*2/3; psfx<size*2/3;…)` = 0 iteration (`synthstar.c:292-300`) → phải implement copy-back thật (hoặc chọn không blur — quyết định ở Q2).
3. **BỎ bug rescale toàn ảnh** (`synthstar.c:801-813`: `if bufmax>1: buf /= bufmax` → dim 30–70%) — thay bằng: kernel đã clamp tại `sat`; nếu max sau blend vẫn >1 → chỉ rescale **kernel local** (hoặc gate fail → telemetry).
4. Per-channel: chỉ sửa channel bão hòa (`:730-790`) — ⚠️ sao 1-channel saturated (cam) bị thay core đỏ không cân bằng → **guard**: nếu chỉ 1 channel sat → dùng màu annulus (Lupton 2004, Q3).

### 2.2 Moffat convention (chốt — R5)

- Siril `α = 0.6667 × FWHM` **không khớp** `FWHM = 2α√(2^(1/β)−1)` cho β=4.765 → chọn convention: **Moffat chuẩn**: `I(r) = A·(1+(r/α)²)^(−β)`, `FWHM = 2α·√(2^(1/β)−1)`. α deriv từ FWHM + β.
- β: fit tự do từng sao (dải 2.5–4.7); default 4.765 (Trujillo 2001 best fit) nếu fit degenerate.

## 3. Data flow

| Stage | Tensor | Shape | dtype | Notes |
|---|---|---|---|---|
| in | master + star params | `(3,H,W)` / `(H,W)` | float32 (linear) | star list từ detection hiện có |
| per-sat-star | kernel | `size×size` | float32 | size = 5×FWHM, odd, cap 1024 |
| blend | copy local window | `(3, size, size)` | float32 | chỉ vùng kernel, không chạm toàn ảnh |
| out | master đã sửa | `(3,H,W)` | float32 | không thay đổi ngoài vùng sao |

## 4. File map

| File | Thay đổi |
|---|---|
| `src/astrostack/star_recovery.py` | AMEND: thêm `unclip_saturated_stars` (hoặc tích hợp vào recovery flow) |
| `src/astrostack/psf.py` (nếu có) / mới | `make_gaussian_kernel`, `make_moffat_kernel`, `moffat_alpha_from_fwhm` |
| `tests/test_unclip.py` | NEW: golden + injection-recovery |
| `src/astrostack/cli.py` | flag `--unclip` (nếu cần) |

## 5. Interfaces (pure, xp-compatible)

```python
@dataclass(frozen=True)
class UnclipParams:
    size_fwhm_factor: float = 5.0     # Siril :774
    kernel_cap: int = 1024
    beta_default: float = 4.765        # Trujillo 2001; dải 2.5–4.7
    use_median_join: bool = True       # sửa dead-code Siril; Q2
    rescale_policy: str = "local"      # "local" | "reject" (KHÔNG "global")
    annulus_single_channel: bool = True  # Lupton 2004

def unclip_saturated_stars(rgb: xp.ndarray, stars: StarList, *,
                           params: UnclipParams = UnclipParams()) -> xp.ndarray: ...
```

## 6. Params & defaults

| Param | Default | Source |
|---|---|---|
| size_fwhm_factor | 5.0 | Siril `synthstar.c:774` |
| kernel_cap | 1024 | `:778` |
| beta_default | 4.765 | Trujillo 2001 best fit (R5) |
| β range | 2.5–4.7 | theory + DAOPHOT/IRAF defaults |
| use_median_join | True | Siril intent (bug fix) — xác nhận Q2 |
| rescale_policy | local | reject Siril global (R2 dim 30–70%) |
| annulus_single_channel | True | Lupton 2004 |

## 7. Edge cases

1. Sao không saturated → skip (không đụng).
2. `A < 0` → clamp 0 (`synthstar.c:764-765`).
3. FWHM xấu → size > 1024 → skip star (không crash).
4. NaN/Inf → xử lý tường minh (fill/med, không để lan).
5. Chỉ 1 channel sat → màu annulus (Lupton), không tô core đỏ.
6. 16-bit vs 32-bit → scale bởi normalized value (BZERO 32768).
7. Sau blend max > 1 → rescale local (path tới sat), không dim toàn ảnh.

## 8. Test plan

- Golden: ảnh RGB synthetic 2 sao (1 saturated) → core được phục hồi, flux ±3%, peak ±5% (injection-recovery).
- Dead-code regression: check copy-back median join thật sự chạy (golden có thể kiểm tra mượt join).
- Rescale: không đổi nền (mean background giữ nguyên ±0.1σ).
- Annulus: 1-channel sat → không tạo "sao đổi màu" cam-đỏ (ΔE2000 ≤ 3).
- Parity CPU/GPU (nếu có GPU path) ≤ 1e-6.

## 9. Perf budget

- Per saturated star: kernel ≤ 64×64 → ~4k op (vectorized). 500 sao sat/frame → < 10 ms. Không đáng kể trong recovery flow.

## 10. Fallback policy

- Nếu detection không có star → skip, log.
- Nếu blend fail trên 1 sao → giữ nguyên pixel (không âm thầm đổi), log reason.
- Không bao giờ rescale toàn ảnh.

## 11. Open questions

| # | Question | Evidence needed | Blocks |
|---|---|---|---|
| Q1 | Có nên tái tạo vùng sat bằng Gaussian thuần hay Moffat (β fit) cho sao M45? | A/B F50 sat stars: flux/peak recovery | chốt kernel model |
| Q2 | median-blur join có ích hay tạo nhòe (Siril dead-code có thể là hint)? | golden visual + injection | use_median_join default |
| Q3 | Annulus hue (Lupton) cho 1-channel sat có đủ tốt với astro? | injection-recovery ΔE | annulus_single_channel |

---

*End of card 30. Read-only research; no source file modified (ngoài card này).*
