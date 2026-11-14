# R1 — An toàn màu sắc của kỹ thuật HSL-preserve (Siril synthstar) cho AstroStack

- Date: 2026-11-07 · Author: AI1 (research/plan) · READ-ONLY (không sửa code, không chạy GPU/tests; chỉ numpy thuần trong temp)
- Liên quan: card 29 (`29_research_card_siril_star_color_filters.md`) — đề xuất chuyển star-recovery từ per-plane refit sang HSL-preserve
- Source đã đọc: `D:\tapcode\research\astro-stackers\siril\src\algos\colors.c` / `colors.h`; `D:\tapcode\research\astro-stackers\siril\src\filters\synthstar.c`; `D:\tapcode\AstroStack\src\astrostack\star_recovery.py`, `export.py`, `stretch.py`, `integration/pipeline.py`, `fits_io.py`, `cli.py`.
- Verdict ngắn: carry cơ chế "giữ H/S gốc" là đúng hướng và round-trip gần như lossless, NHƯNG port trực tiếp Siril vào AstroStack có 4 bẫy màu đã định lượng: (1) Siril synthstar **xóa toàn bộ nền** (L=0 ngoài kernel) — không tương thích với blend-giữ-nền của AstroStack; (2) không có gamma handling — port phải giữ linear (không decode/encode sRGB); (3) dữ liệu ngoài [0,1] (âm, >1, NaN) sinh S=±inf/NaN → đốm đen/trắng sai màu; (4) sao bão hòa có H/S lõi rác (Siril tự tuyên bố không tin H/S vùng sat — `synthstar.c:727-728`), và nền nhiễu có S≈0.08–0.21 → cánh PSF amplitude thấp sẽ thành chroma speckle nếu giữ H/S gốc không mask.

---

## 1. Công thức chính xác (Siril `colors.c`)

### 1.1 `rgb_to_hsl_float_sat(r, g, b, low, *h, *s, *l)` — `colors.c:145-183`

Không có ma trận, không có gamma conversion, không có clamp. Thuần coordinate transform trên giá trị đầu vào như đưa (comment giả định [0,1]).

```
v = max(r,g,b); m = min(r,g,b)
if (m + v < 2*low) { *l = 0; return; }        // :156-159 — sớm trả về, KHÔNG đụng h,s (caller phải zero sẵn)
*l = (m + v)/2                                  // :160
vm = v - m
if (vm > 0)  *s = vm / (*l <= 0.5 ? (v+m) : (2 - v - m))   // :164-167 — S có thể >1 / <0 / ±inf nếu input ngoài [0,1]
else return (s=0, h=0)
// hue, h ∈ [0,6] (KHÔNG chia 6!):
if (r == v)      h = (g == m ? 5 + b2 : 1 - g2)   // b2=(v-b)/vm, g2=(v-g)/vm
else if (g == v) h = (b == m ? 1 + r2 : 3 - b2)   // r2=(v-r)/vm
else             h = (r == m ? 3 + g2 : 5 - r2)   // :169-181
```

Chú ý: h trả về ∈ [0,6] (**đóng** ở 6 — ví dụ đỏ thuần (0.8,0.1,0.1) cho h=6.0 chính xác), trong khi cặp double `rgb_to_hsl` (`:258-292`) chia 6 (h∈[0,1]) và có `assert(h∈[0,1])` ở `hsl_to_rgb` (`:198`). Cặp `_float_sat` tự tương thích: `hsl_to_rgb_float_sat` fold `h>=6 → h-6` đúng 1 lần (`:84`).

### 1.2 `hsl_to_rgb_float_sat(h, sl, l, *r, *g, *b)` — `colors.c:80-135`

```
h = h >= 6 ? h-6 : h                          // :84 — chỉ fold h>=6; h<0 KHÔNG xử lý
v = l <= 0.5 ? l*(1+sl) : l + sl - l*sl      // :86
if (v <= 0) { r=g=b=0; }                     // :87-88
m = 2l - v; sv = (v-m)/v
sextant = (int)h; fract = h - sextant
vsf = v*sv*fract; mid1 = m+vsf; mid2 = v-vsf
switch(sextant): 0:(v,mid1,m) 1:(mid2,v,m) 2:(m,v,mid1) 3:(m,mid2,v) 4:(mid1,m,v) 5:(v,m,mid2)
```

Không clamp output (`:102-133`). Với input hợp lệ h,s,l ∈ [0,1], output tự nằm trong [0,1] (chứng minh: v≤1, m≥0). Cách `(int)h` với h<0 → switch không khớp → output giữ giá trị garbage (không thể xảy ra nếu h từ `rgb_to_hsl_float_sat`).

### 1.3 `merge_luminance` (LRGB compositing) — `colors.c:680-701`

Dùng cặp **double** `rgb_to_hsl`/`hsl_to_rgb` (h∈[0,1]). Comment `:678-679` xác nhận "all values in [0,1]; result may fall slightly outside for HSV/LAB — callers expected to clip". Đây là mô hình LRGB chuẩn của Siril (compositing), còn `_float_sat` là cặp dùng cho synthstar.

### 1.4 Gamma/linear

Các hàm HSL **không** làm gamma gì cả — khác hẳn `rgb_to_xyz` (`colors.c:472-484`) vốn decode sRGB (0.04045/12.92, pow 2.4). HSL thuần số học trên giá trị lưu trữ; "màu" mà nó giữ là tỷ lệ kênh trong không gian số hiện tại.

**Đánh giá:** tính toán của tôi (numpy faithful port, N=2e6, float32) — round-trip RGB→HSL→RGB: max|err| = **3.87e-7**, mean 5.6e-8, 0/2e6 điểm >1e-6. So với ngưỡng 16-bit (1/65535 ≈ 1.5e-5) và nhiễu đọc thực tế, round-trip là **lossless thực dụng** cho dữ liệu hợp lệ. SAI SỐ chỉ đến từ (a) float32 eps (~1e-7), (b) trường hợp bệnh lý ngoài [0,1] (mục 3), (c) tie-breaking hai kênh bằng nhau vẫn tái tạo chính xác (đã verify các trường hợp tie r==v&g==m v.v.).

---

## 2. Luồng synthstar thực tế (xác nhận từ nguồn) — `synthstar.c`

1. **Normalize toàn buffer theo max toàn cục** trước khi HSL (`:455-463`): `buf /= bufmax` (bufmax khởi tạo 1). Vì H/S là tỷ lệ, việc chia cùng số vô hướng không đổi H/S (tôi đã verify: max|ΔH|=0) nhưng **đổi L** và có thể đổi S nếu điểm ảnh lướt qua ngưỡng l=0.5 (đo được ΔS=0.99 khi qua ngưỡng).
2. H/S mỗi pixel từ ảnh gốc đã normalize (`:474-477`), gọi với `low=0.f` (nên gate m+v<0 ≈ không bao giờ chạm với dữ liệu ≥0).
3. Mỗi sao: PSF luminance `psfL` (amplitude `A` từ fit; Gaussian nếu `has_saturated` — `:532-535`; size 5×FWHM, lẻ, cap 1024 — `:510-517`); `add_star_to_rgb_buffer` (`:178-202`) copy H,S gốc vào Hsynth/Ssynth tại footprint kernel và **cộng dồn** psfL vào Lsynth.
4. Sau vòng lặp: **Lsynth /= max(Lsynth)** (`:562-570`) — đầu ra luôn rescale về max=1.
5. `hsl_to_rgb_float_sat(Hsynth, Ssynth, Lsynth)` + trap `isnan||isinf||<0 → 0` (`:575-582`). Ghi đè toàn bộ ảnh.

**Điểm khác biệt then chốt với AstroStack:** ở `:576-601`, kết quả RGB được xây **hoàn toàn từ Hsynth/Ssynth/Lsynth** — ngoài footprint kernel, Hsynth=Ssynth=Lsynth=0 (calloc) → **nền thành 0 (đen tuyền)**. Siril synthstar tạo *star-only mask/frame*, KHÔNG phải "sửa ảnh giữ nền". AstroStack `recover_suppressed_stars` thì blend **cộng dồn lên master** (`out = master.copy()`, `star_recovery.py:1068`; `np.add(region, addition, where=blend)` `:926`; ngoài patch giữ bit-identical). → Port trực tiếp sẽ xóa nền; cần thiết kế lại blend (mục 7).

**Lưu ý implementation:** `add_star_to_rgb_buffer` dùng index `xx + (dimy - yy)*dimx` (flip trục y, gốc dưới-trái) và biên **strict** `xx>0 && yy>0` (`:189`) — bỏ sót hàng/cột đầu (off-by-one của Siril). Port AstroStack không nên copy 2 chi tiết này; đó là bug, không phải contract.

---

## 3. Edge cases (đo bằng numpy faithful port)

| Input | H/S/L | Kết quả sau hsl_to_rgb | Ghi chú |
|---|---|---|---|
| (0,0,0) đen | 0/0/0 | (0,0,0) ✓ | an toàn |
| (1,1,1) trắng | 0/0/1 | (1,1,1) ✓ | S=0 → xám, đúng |
| gray (0.5,0.5,0.5) | 0/0/0.5 | (0.5,0.5,0.5) ✓ | |
| tie r==v,g==m (0.9,0.9,0.5) | 1/0.667/0.7 | (0.9,0.9,0.5) ✓ | h=1 đúng |
| đỏ thuần (0.8,0.1,0.1) | **6.0**/0.778/0.45 | (0.8,0.1,0.1) ✓ | h=6.0 (fold 1 lần vẫn đúng) |
| âm nhẹ (-0.1,0.4,0.7) | 3.375/1.333/0.3 | (-0.1,0.4,0.7) | S>1 — vẫn round-trip đúng nhưng S mất nghĩa |
| âm m+v<0 (-0.5,-0.2,0.1) | 0/0/**0** | (0,0,0) | early return `:156-159` → **bị ép đen** |
| >1 (1.2,0.9,0.8) | 0.25/−6.7e6/1 | (1,1,1) màu SAI | denom 2-v-m rất nhỏ → S khổng lồ → v=1,m=1 → trắng |
| >1 (1.5,0.5,0.5) | 6/∞/1 | (0,0,0) | denom =0 → S=inf → NaN → trap → đen |
| NaN (NaN,0.5,0.5) | 0/0/NaN | (0,0,0) | NaN lan → trap → đen |
| sao clip (1,1,1) | 0/0/1 | trắng | S=0 — đúng về mặt "không màu" nhưng mất màu thật |
| gần-clip (1,0.98,0.99) | **5.5**/1/0.99 | hue 5.5 (band magenta) | H/S lõi bão hòa = rác (mục 6) |
| nền nhiễu pedestal 0.02±0.002 | S p50=0.079, p99=0.21 | — | nhiễu ⇒ S luôn >0 |

**Tình huống AstroStack có thể gặp:**
- Nền 0/âm: sau `background_neutralization`/BE, một nửa bầu trời bị ép về 0 và pixel âm tồn tại (ghim tại 0 trong export — `export.py:281-282`). Pixel m+v<0 → L=0 (Siril) → nếu dùng làm nguồn H/S thì không sao (H=S=0), nhưng **nếu blend L tổng hợp lên vùng này bằng H/S gốc thì S=0 → chỉ sáng lên thành xám/trắng, không màu** — chấp nhận được, nhưng cần biết.
- Sao cháy 65535: giá trị sau normalize =1.0 → S=0 (trắng) hoặc hue rác ở các kênh lệch (mục 6).
- Giá trị >1: master float32 của AstroStack không cam kết ∈[0,1] (normalize default `"none"` — `fits_stack.py:3711`); nếu dữ liệu có vệt sáng/điểm >1 thì S→±inf/NaN → đốm đen/trắng. **Bắt buộc pre-clamp [0,1] (hoặc normalize như Siril) trước HSL.**

---

## 4. Gamma/linear

- Siril: xử lý trong chính không gian giá trị của buffer làm việc (thường đã demosaic + stretch-decision của user; không có cam kết linear). HSL không decode/encode gamma. Thực tế user Siril chạy synthstar trên ảnh đã stretch (do đầu ra là mask, không cần tuyến tính).
- AstroStack: **linear float32 tới cuối** (pipeline nội bộ channels-last, FITS channels-first — `pipeline.py:252-260`); gamma chỉ xuất hiện ngầm tại `cv2.imwrite` (JPEG coi giá trị như sRGB). Stretch ratio-preserving (một gain chung cho R,G,B — `export.py:35-37,90-100`; `photo_export` asinh `:293-297`).
- **Khuyến nghị: port giữ linear, KHÔNG decode/encode sRGB.** Lý do: H/S hay tỷ lệ kênh; nếu tính H/S trên dữ liệu linear thì màu tổng hợp nhất quán với toàn bộ dữ liệu linear xung quanh (mọi object khác cũng "linear hue"). Decode sRGB trước HSL rồi encode lại sẽ đổi tỷ lệ (hue khác) và khiến sao tổng hợp KHÔNG nhất quán với nebula/nền trong cùng ảnh linear. Nếu sau này có bước color-managed (ICC) chính thức thì mới cần xem lại. Chú ý: điều này khác Siril ở chỗ Siril không có "linear contract" — còn AstroStack có.

---

## 5. Gradient nền / H-S nhiễu → đốm màu mới?

**Có, nếu blend không mask.** Đo được: nền pedestal 0.02±σ0.002 ⇒ S phân bố p50=0.079, p99=0.21 (không bao giờ =0). Khi L tổng hợp (PSF cánh) được cộng lên pixel nền với biên độ ~ cỡ nhiễu, giữ H/S gốc sẽ render nhiễu chroma đó ở biên độ mới → speckle màu ngay trong footprint sao. So sánh:
- **Per-plane refit hiện tại** (`star_recovery.py:_apply_blend :899-927`): cộng profile neutr cùng amplitude vào các plane có evidence, gate `addition > 0.5σ` (`:923`) — không thể tạo chroma mới (bản chất neutral), nhưng đổi màu sao thành xám/trắng.
- **HSL-preserve không mask**: giữ màu thật nhưng mang theo nhiễu H/S cánh sao + toàn bộ noise nền trong footprint.
- **Giải pháp**: mask H/S chỉ dùng ở vùng có SNR đủ (ví dụ nơi `Lsynth > k·σ_local`), còn lại fallback về per-plane refit hoặc màu trung bình đo trên annulus không-bão-hòa của sao đó. Ngoài ra gradient nền (tilt) làm lệch H/S tuyệt đối theo vị trí — đo màu sao trên ảnh **đã trừ nền cục bộ** (không phải giá trị tuyệt đối) sẽ ổn định hơn.

---

## 6. Khi nào giữ H/S gốc đúng vs sai

**Đúng:** sao không bão hòa, SNR đủ, dữ liệu trong [0,1] — khi đó H/S gốc là màu thật của sao (đo được từ các frame còn giữ sao), và đây chính là điểm yếu của per-plane refit hiện tại (blend neutral → sao mất màu).
**Sai (đã định lượng):**
1. **Sao bão hòa**: lõi clip → (1,1,1) ⇒ S=0 ⇒ tổng hợp trắng; gần-clip (1,0.98,0.99) ⇒ H=5.5 ⇒ tím/magenta. Siril tự ghi: *"we can't rely on the hue and saturation within the saturated area, whereas the profiles will be accurate"* — `synthstar.c:727-728` (trong `reprofile_saturated_stars`, họ detect theo từng kênh và tổng hợp profile riêng từng kênh, không dùng H/S). M45 (65535) của AstroStack rơi đúng vào đây.
2. **Nền/nhiễu** (mục 5): H/S không có tín hiệu.
3. **Ngoài [0,1]**: âm/>1/NaN → S vô nghĩa hoặc NaN (mục 3).
4. **Không có bằng chứng plane** (hot pixel, CR 1 kênh): gate `min_color_planes` hiện tại (`star_recovery.py:1221`) vẫn nên giữ.

---

## 7. Đề xuất `blend_hsl_preserve` cho AstroStack + guard + golden tests

### Guards bắt buộc
1. **Pre-normalize/clamp**: trước khi tính HSL, `rgb = clip(rgb / max(rgb), 0, 1)` (hoặc normalize toàn cục như Siril `:455-463`) — chặn S=±inf/NaN từ >1/âm.
2. **NaN/Inf**: xử lý tường minh trước HSL (pixel không finite → bỏ qua, giữ nguyên master) — không dựa vào trap Siril (trap biến pixel thành đen — không phù hợp blend giữ-nền).
3. **Mask H/S theo SNR**: chỉ giữ H/S gốc nơi `Lsynth ≥ k·σ_local` (k≈2–3) HOẶC nơi pixel gốc vượt ngưỡng nhiễu; ngoài mask → fallback per-plane refit (giữ nguyên cơ chế hiện tại) hoặc màu annulus.
4. **Sao bão hòa**: nếu bất kỳ kênh nào chạm clip trong lõi → KHÔNG dùng H/S gốc cho core; dùng per-channel profile (như `reprofile_saturated_stars`) hoặc đo hue trên annulus.
5. **h wrap**: port `hsl_to_rgb_float_sat` cần `h = h % 6` (thay vì chỉ `if h>=6`), đề phòng h=6.0 và h bên ngoài do làm tròn.
6. **Trap output**: giữ trap `isnan/isinf/<0 → 0` — nhưng chỉ áp dụng trong vùng blend (không đụng pixel ngoài patch, để giữ bit-identical như contract hiện tại).
7. **Không clone off-by-one của Siril**: biên `xx>=0 && yy>=0` (dùng `_patch_window` của AstroStack `:276-283`), không flip y (AstroStack dùng tọa độ top-left).

### Blend semantics đề xuất
Không thay thế toàn ảnh; giữ `out = master.copy()`:
- Tại mỗi sao (footprint kernel): `L_synth` = PSF cộng dồn (như Siril), normalize từng sao theo amplitude refit (giữ hợp đồng flux của `_plane_blend_params` `:838-896`).
- `RGB_new = hsl_to_rgb(H_orig, S_orig, L_orig + L_synth·α)` với α từ mask, hoặc blend trọng số giữa `hsl_to_rgb(H,S,L_synth)` và master theo footprint. Mức **threshold gating `addition > 0.5σ` của `_apply_blend` (`:923`) nên được giữ.

### Golden tests nên có (đề xuất cho `tests/test_star_recovery_hsl.py`)
1. **Port-exactness**: bảng vector cố định (đỏ/cyan/xám/trắng/đen/tie) → H,S,L khớp công thức Siril (sai số ≤1e-6) — ghim công thức.
2. **Round-trip**: synthetic ngẫu nhiên [0,1]³ N≥1e6 → max|Δ|≤1e-5 (đã đo 3.9e-7).
3. **Edge contract**: (0,0,0), (1,1,1), S=0, L=0, L=1, tie, âm, >1, NaN → hành vi đã định (no NaN trong output; pixel không finite giữ nguyên).
4. **Scale-invariance**: ×k (k∈{0.1,0.25,4}) → H/S không đổi (chú ý điểm l=0.5) — parity cho 16-bit vs float.
5. **Hue-preservation**: inject sao màu (màu đã biết) vào nền gray → blend HSL → hue sao khôi phục = hue gốc ± dung sai; ngược lại per-plane refit cho chroma ~0 (trắng) — đây là A/B chứng minh giá trị.
6. **Saturated-star guard**: sao M45-like (peak 65535) → guard chuyển per-plane refit; không trắng/tím giả.
7. **Gradient/background**: synthetic gradient + sao → đo `chroma_sigma` (dùng logic `noise_report`/`photo_export` `:301-312`) sau blend ≤ trước blend + ngưỡng (không tạo đốm mới).
8. **Parity flux**: cùng sao, tổng flux blend HSL vs per-plane refit chênh ≤5% (đảm bảo không đổi cường độ).
9. **NaN propagation**: master có NaN → pixel đó giữ nguyên sau blend.

---

## 8. Tóm tắt rủi ro / quyết định

| # | Rủi ro | Mức | Giảm thiểu |
|---|---|---|---|
| 1 | Port Siril nguyên trạng xóa nền (L=0 ngoài kernel, `synthstar.c:551-601`) | Cao | Thiết kế lại blend giữ-nền (mục 7) |
| 2 | Không clamp → S=±inf/NaN (đo: (1.5,0.5,0.5)→đen; (1.2,0.9,0.8)→trắng sai màu) | Cao | Pre-clamp [0,1] |
| 3 | Sao bão hòa: H/S lõi rác (Siril `:727-728`) | Cao | Guard sat → per-channel/annulus |
| 4 | Nhiễu nền S≈0.08–0.21 → speckle chroma tại cánh PSF | Trung bình | Mask H/S theo SNR |
| 5 | Gamma: decode/encode sRGB sẽ vỡ nhất quán với dữ liệu linear | Trung bình | Giữ linear, không chuyển gamma |
| 6 | Round-trip loss (giới hạn float32) | Thấp | 3.9e-7 — không đáng kể |
| 7 | Off-by-one/trục y của Siril | Thấp | Không copy bug |

*Kết luận: đáng làm (đúng hướng, sửa được nhược điểm "sao trắng" của per-plane refit) nhưng KHÔNG được port copy-paste; cần đúng 4 guard ở mục 7 trước khi merge.*
