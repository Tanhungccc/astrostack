# Research Card — Siril star/color filters (synthstar / unpurple / scnr) cho AstroStack

- Date: 2026-11-07 · Status: draft (chờ team review)
- Target phase: P5 (post/recovery) · Plan ref: BUILD_PLAN_FROM_SCRATCH.md §2.11/§2.14 (mục "synthstar + unpurple" ưu tiên nhất)
- Primary source: `D:\tapcode\research\astro-stackers\siril\src\filters\synthstar.c` (848 dòng), `unpurple.c` (256), `scnr.c` (179) — read-only research, không code.

Team rule: *research kĩ lưỡng rồi mới code* — no implementation before its card.

---

## 1. Goal

Hiểu chính xác 3 filter Siril liên quan trực tiếp 2 artifact đang mở của AstroStack — (a) **sao đổi màu / chromatic-suspect** (6/252 trên F50, S5b) và (b) **spawn sao giả** (S5 chroma blobs) — để quyết định:
1. AstroStack có nên chuyển star-recovery blend từ *per-plane amplitude refit* sang *HSL-preserving synthstar* (giữ H/S gốc, tổng hợp L) không?
2. Có nên thêm `unpurple` (hue-band 0.40–0.99) làm gate/repair kênh "sao đổi màu" không?
3. `scnr` có đáng port không (chống gradient xanh lá)?

## 2. Algorithms (dịch từ C sang Python semantics, dẫn file:line nguồn)

### 2.1 synthstar — generate_synthstars (`synthstar.c:339-662`)

Pipeline:
1. Detect stars (`findstar_worker` / `peaker`, cùng cơ chế star_finder). Nếu không có stars → error, không làm gì.
2. Với mỗi star:
   - `lum = A` (peak amplitude từ PSF fit), `xoff/yoff = xpos − floor(xpos)` (subpixel).
   - `size = 5 × max(fwhmx, fwhmy)`; nếu profile Moffat non-free → `size ×= 10/beta`; nếu chẵn → +1; `size > 1024` → skip (`synthstar.c:510-517`).
   - PSF kernel: `makemoffat` (β từ fit, hoặc avg β; α = 0.6667·FWHM, anisotropic ratio+angle) nếu `profile == PSF_MOFFAT_BFREE`; ngược lại `makegaussian`; nếu `has_saturated` → ép Gaussian (`synthstar.c:532-535`).
   - Có sẵn `makeairy` (Airy disk: Bessel j1, central obstruction) và `makedisc` — **chưa dùng** trong main flow.
3. **RGB path (mấu chốt):** convert ảnh gốc sang **HSL** (`rgb_to_hsl_float_sat`). GIỮ H (hue) và S (saturation) nguyên vẹn từ ảnh gốc; `Lsynth` được CỘNG DỒN các PSF tổng hợp (`add_star_to_rgb_buffer`, `synthstar.c:178-202`). Sau đó `hsl_to_rgb(Hsynth, Ssynth, Lsynth)` + trap NaN/Inf/âm → 0 (`:575-582`).
   → **Nghĩa là: màu của sao phục hồi = màu gốc của ảnh (H/S), chỉ độ sáng là tổng hợp. Đây CHÍNH XÁC là "copy hue/sat từ sao gốc" mà memory ta đã ghi là fix cộng đồng.**
4. Mono path: cộng Lsynth trực tiếp (`add_star_to_mono_buffer`).
5. Normalize toàn buffer về max = 1 trước khi convert (`:455-463`); 16-bit: scale bởi `get_normalized_value`.

### 2.2 unclip — reprofile_saturated_stars (`synthstar.c:666-848`)

1. Detect stars **theo từng channel** (RGB: mỗi kênh riêng; chỉ xử lý `has_saturated`).
2. Với star saturated: `size = 5×max(fwhmx,fwhmy)` (cap 1024), tạo Gaussian PSF: `makegaussian(size, fwhmx, lum−bg, xoff, yoff, ratio, angle)` (`:785`).
3. Replace phần > sat (`replace_sat_star_in_buffer`, `:226-308`):
   - `synthfactor = (orig < sat) ? 1 − (sat−orig)/sat : 1`
   - `Lsynth += max(synth×synthfactor + orig×(1−synthfactor) − sat, 0)`
   - **Median-blur 3×3 (median9f) trên vòng 2/3 half-kernel** để làm mượt đường nối (join) (`:263-286`).
4. Rescale toàn ảnh nếu max > 1 (`:801-813`).

### 2.3 unpurple (`unpurple.c:71-246`)

1. Purple detector: `is_purple` = HSV **hue ∈ [0.40, 0.99]** (không cần check s/v — luôn true) (`:71-76`).
2. Chỉ sửa pixel purple nếu `(withstarmask && starmask>0) || (!withstarmask && luminance > thresh)`, luminance = 0.299R+0.587G+0.114B.
3. `mod_b < 1`: `target_blue = green×(0.587/0.114)`; `blue = blue×mod_b + target_blue×(1−mod_b)`; sau đó `blue ×= (mod_b×luminance_factor + mod_b)` với `luminance_factor = green` (chống "bloated from chromatic aberration") (`:216-223`).
4. Starmask: disk quanh star, bán kính `sqrt(size² + fringe²)`, `fringe = 10 + threshold×size^1.5` (`:141-143`).

### 2.4 SCNR (`scnr.c:81-169`)

1. 4 mode, tất cả chỉ tác động lên **G** so với m từ R/B:
   - AVERAGE_NEUTRAL: `m = 0.5(R+B)`, `G = min(G, m)`
   - MAXIMUM_NEUTRAL: `m = max(R,B)`, `G = min(G, m)`
   - MAXIMUM_MASK: `m = max(R,B)`, `G = G(1−amount)(1−m) + mG`
   - ADDITIVE_MASK: `m = min(1, R+B)`, `G = G(1−amount)(1−m) + mG`
2. `preserve` (optional): linRGB→XYZ→LAB, giữ L, recompute a,b sau khi đổi G, back (`:114-117,137-145`).

## 3. Data flow

| Stage | Tensor | Shape | dtype | Notes |
|---|---|---|---|---|
| in | ảnh (RGB/mono) | `(3,H,W)` / `(H,W)` | uint16 hoặc float32 | normalize về [0,1] trước |
| stars | `psf_star[]` | N stars | struct | từ findstar_worker/peaker (cùng cơ chế star_finder hiện có) |
| PSF kernel | per-star | `size×size` float32 | size = 5×FWHM (odd, cap 1024) | Moffat/Gaussian/Airy/Disc |
| RGB synth | H/S gốc + L tổng hợp | `(3,H,W)` float32 | H/S copy nguyên, chỉ L = Σ PSF |
| out | ảnh sau blend | `(3,H,W)` | clip NaN/Inf/âm→0 |

## 4. File map (cho AstroStack — chưa tạo, chỉ định hướng)

| File | Thay đổi tiềm năng |
|---|---|
| `src/astrostack/star_recovery.py` (hiện có) | AMEND: thêm chế độ `blend_mode="hsl_preserve"` — giữ H/S từ ảnh gốc, tổng hợp L bằng PSF (thay vì per-plane refit); dùng `cf` hiện có |
| `src/astrostack/filters/unpurple.py` | NEW: port `is_purple` + mod_b blend + starmask |
| `src/astrostack/filters/scnr.py` | NEW (nếu chốt): 4 mode + preserve lightness |
| `tests/test_star_recovery_hsl.py` | NEW: golden vectors + parity |

## 5. Interfaces (pure, xp-compatible)

```python
# star_recovery.py — thêm
@dataclass(frozen=True)
class HSLPreserveParams:
    beta_default: float = 8.0        # Siril synthstar.c:524
    size_fwhm_factor: float = 5.0    # synthstar.c:510
    low_beta_size_factor: float = 10.0  # synthstar.c:512
    kernel_cap: int = 1024            # synthstar.c:515
    use_gaussian_if_saturated: bool = True  # synthstar.c:532

def blend_hsl_preserve(rgb: xp.ndarray, stars: StarList, *,
                       params: HSLPreserveParams = HSLPreserveParams()) -> xp.ndarray: ...

# filters/unpurple.py
def is_purple(rgb: xp.ndarray) -> xp.ndarray:  # hue ∈ [0.40, 0.99]
def unpurple(rgb: xp.ndarray, mod_b: float, *, starmask: xp.ndarray | None = None,
             threshold: float = 0.0) -> xp.ndarray: ...
```

## 6. Params & defaults

| Param | Default | Source |
|---|---|---|
| hue band purple | [0.40, 0.99] | Siril `unpurple.c:75` |
| mod_b | < 1 (VD 0.4) | Siril UI; target_blue = G×0.587/0.114 |
| starmask fringe | `10 + threshold×size^1.5` | `unpurple.c:141-143` |
| PSF size | `5×FWHM`, odd, cap 1024 | `synthstar.c:510-517` |
| Moffat α | `0.6667×FWHM` | `synthstar.c:96` |
| SCNR modes | average/maximum neutral (min-form) | `scnr.c:120-127` |
| preserve lightness | OFF default (optional) | `scnr.c:114` |

## 7. Edge cases

1. Star `A < 0` → clamp 0 (`synthstar.c:503-504`).
2. FWHM xấu → size vượt 1024 → skip star (`:515-517`) — không crash.
3. NaN/Inf sau HSL→RGB → 0 (`:579-581`).
4. RGB vs mono → branch riêng.
5. 16-bit vs 32-bit → scale bởi `get_normalized_value` (BZERO 32768).
6. Saturated: Gaussian ép, có unclip riêng (median-blur join).
7. `hsl_to_rgb_float_sat` — độ bão hòa được giữ (không re-saturate).

## 8. Test plan

- Golden: ảnh RGB synthetic 3 sao (chạm A) → blend HSL → hue/sat của sao = gốc, L = PSF; no NaN.
- Moffat vs Gaussian: β đúng (so với công thức α=0.6667FWHM).
- Unclip: sat star → peak sau = A, không clip, join mượt (median-blur).
- Unpurple: pixel hue 0.6 → xanh/lam không đổi, only purple giảm.
- SCNR: green gradient giảm, R/B giữ.

## 9. Perf budget

- 1 ảnh 4K RGB, N≈1000 sao → tạo kernel + blend ≈ O(N·size²); kernel 5×FWHM ≈ 10×10–50×50, N=1000 → ~10⁶–10⁷ ops — không đáng kể; dùng vectorized + `np.roll`-free slices.
- Unpurple: scan 1 pass, cheap. SCNR: 1 pass + optional LAB round-trip (≈2×, only nếu preserve).

## 10. Fallback policy

- Nếu `blend_hsl_preserve` fail trên ảnh thiếu H/S hợp lệ → fallback chế độ hiện tại (per-plane refit), log reason.
- Unpurple/SCNR: filter độc lập, không fallback chéo.
- Không bao giờ âm thầm trả về ảnh không đổi.

## 11. Open questions

| # | Question | Evidence needed | Blocks |
|---|---|---|---|
| Q1 | HSL-preserve có giảm chroma blobs (6810→217 hiện tại) hơn nữa không? | A/B trên F50 thật: chroma blobs count + canary flux | chốt blend_mode default |
| Q2 | `unpurple` hue band có loại nhầm sao xanh/đỏ thật không (H 0.40–0.99)? | injection-recovery trên sao xanh/đỏ/trắng | bật default? |
| Q3 | `scnr` có cần cho Seestar (GRBG, green cast đã đo)? | đo green cast F50 hiện tại | thêm vào pipeline? |
| Q4 | Unclip có phục hồi sao M45 65535 tốt hơn second-max hiện tại không? | A/B M45 sat stars | thay/ghép? |

---

*End of card 29. Read-only research; no source file modified (ngoài card này).*
