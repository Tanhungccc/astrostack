# 31 — Research Card: Unpurple — chroma local-difference (CIELab) thay hue-band cứng

- Date: 2026-11-07 · Status: draft (cho team review + approval trước khi code)
- Target phase: postprocess (finish/repair pipeline) · Plan ref: card 29 Q2 (thay `is_purple` hue-band), R4 §1.2/§1.5
- Primary digest(s): `R4_internet_fringe_scnr_sat.md` §1.2–§1.5; `R5_papers_color_psf.md` §1.2 (sao O/B/A hue ≈0.60–0.63 ⇒ band Siril [0.40,0.99] ăn nhầm); `R2_Risks_and_AB_design.md` §4.4 (starmask candidate-list gate)
- Source gốc: RawTherapee `rtengine/PF_correct_RT.cc` (dev branch, 2026-11-07), hàm `PF_correct_RT` (Lab) — algorithm Emil Martinec (2008–2010), tối ưu Ingo Weyrich (2013/2018). URL: https://github.com/RawTherapee/RawTherapee/blob/dev/rtengine/PF_correct_RT.cc
- So sánh: darktable `src/iop/defringe.c` (master, 2026-11-07) — module **deprecated**, derivative của chính thuật toán RT.

---

## 1. Goal

Thay detector hue-band cứng của Siril unpurple (`is_purple`, hue [0.40,0.99]) bằng detector **chroma local-difference trong CIELab** kiểu RawTherapee: flag pixel có chrominance a,b lệch cục bộ so với Gaussian-blur lân cận (không phụ thuộc hue), ngưỡng tương đối theo chroma trung bình toàn ảnh, **L giữ nguyên**, hue chỉ là modulation (default flat). Mục tiêu chất lượng: bỏ viền tím/cam do quang sai (LCA/fringe) trên master không hại đối tượng rộng chroma đồng nhất (tinh vân) và hạn chế tối đa đụng vào thân sao lam thật O/B/A.

## 2. Algorithms (working formula, dẫn file:line)

### 2.1 Core — `PF_correct_RT(LabImage* lab, double radius, int thresh)` (`PF_correct_RT.cc:51-214`)

Ký hiệu: `a,b` = chrominance CIELab (float), `ab` = bản Gaussian-blur với σ = `radius`; `C_i` = chroma-difference cục bộ; `C̄` = trung bình toàn ảnh.

**Bước 1 — Blur chroma** (`:73-74`): `ã = gaussianBlur(a, radius)`, `b̃ = gaussianBlur(b, radius)`. (Gaussian tách được; σ<0.25 → no-op `memcpy`, gauss.cc:1421; kernel 3×3/5×5/7×7 khi σ<0.6/0.84/1.15, gauss.cc:1374-1376; còn lại separable gaussHorizontal/Vertical, gauss.cc:1500+.)

**Bước 2 — Hue modulation (optional, default flat)** (`:99-115`, `:108`):
```
chparam = hueCurve( huelab_to_huehsv2( atan2(b,a) ) ) − 0.5
chparam < 0 ⇒ chparam *= 2
chromaChfactor = (1 + chparam)²
```
`huelab_to_huehsv2` = ánh xạ tuyến tính từng khúc Lab-hue (rad, [−π,π]) → HSV-hue [0,1] (`color.h:1914-1950`; 9 nhánh, e.g. blue-sky [−2.3,−0.9) → 0.58–0.75). Curve flat (getVal=0.5) ⇒ chparam=0 ⇒ factor=1 ⇒ **mọi hue đều được xét**.

**Bước 3 — Chroma map + C̄** (`:117-124`):
```
C_i = chromaChfactor_i · ((a_i − ã_i)² + (b_i − b̃_i)²)     // :117
C̄   = (1/N)·Σ C_i                                          // :118, :124 (accumulate double)
```

**Bước 4 — Postprocess & ngưỡng tương đối** (`:133-136`):
```
fringe_i = 1/(C_i + C̄)                                     // :133 (inverse-chroma weight map)
threshfactor = 1/( C̄·(1 + 5·(thresh/33)²) )                // :136
```
Flag pixel ⇔ `fringe_i < threshfactor` ⇔ **`C_i > 5·(thresh/33)² · C̄`** (tương đối so với chroma-diff trung bình ảnh; thresh=13 ⇒ factor 0.776; thresh=33 ⇒ 5·C̄).

**Bước 5 — Correction** (`:139-212`): copy `labOriginal = *lab` (`:139`); với pixel flag, thay:
```
a_i ← Σ_{w} wt_j·a_j / Σ_{w} wt_j      b_i ← Σ_{w} wt_j·b_j / Σ_{w} wt_j      // :168-169, :188-189, :208-209
w = {i−halfwin+1 … i+halfwin−1} × {j−halfwin+1 … j+halfwin−1}, clamp biên
wt_j = fringe_j = 1/(C_j + C̄)           // :162 (INVERSE chroma: neighbor chroma cao ⇒ đóng góp thấp)
halfwin = ceil(2·radius) + 1             // :137 (radius=2 ⇒ halfwin=5 ⇒ cửa sổ ≤9×9)
```
**L không bao giờ bị sửa.** Ghi chú sửa hiểu nhầm R4 §1.2: trọng số là **nghịch đảo** chroma (neighbor fringe-like càng nhẹ), không phải thuận — kết quả kéo màu pixel flag về màu lân cận ít chroma (nền/sky), đúng mục đích bỏ viền.

### 2.2 Gốc & bản quyền

- Author Emil Martinec (2008-2010), comments xác nhận mục đích: *"I guess it should have been 'Purple fringe correction' though it's not restricted to 'Purple'"* (`:12-13`).
- Không dùng hue làm selector; hue chỉ modulation. L giữ nguyên ⇒ không gây dịch độ sáng.

### 2.3 Vì sao chọn bản Lab thay vì CIECAM02

`PF_correct_RTcam` (`:217-431`) tương đương nhưng cần chuyển h_p/C_p (CIECAM02) — AstroStack không có CIECAM02; Lab đủ và đơn giản hơn. Không port `Badpixels*` (`:434`, `:867`) — hot/bad pixel đã có cosmetic pipeline riêng.

## 3. So sánh darktable defringe (`src/iop/defringe.c`)

| Tiêu chí | RawTherapee `PF_correct_RT` | darktable `defringe.c` |
|---|---|---|
| Trạng thái | active, dùng trong pipeline | **deprecated** — "please use the chromatic aberration module instead" (`:97-100`); module CA mới là hình học (dịch kênh) |
| Detect | full-window chroma-diff (Gaussian blur) | cùng ý tưởng (credits Martinec/RT, `:155-156`) + **Fibonacci lattice** (13–144 mẫu, `:133-151`, `:209-268`) thay vì full window |
| Ngưỡng | `C_i > 5·(T/33)²·C̄` (global, scale-invariant) | `thresh = max(0.1, 4·T·avg_edge_chroma/33)` global (`:287-291`) hoặc local (`:312-326`) hoặc static; **thêm điều kiện region-growing 8-neighbor** để dày mask (`:328-337`) |
| Trọng số sửa | inverse chroma, full window | inverse chroma trên lattice (`:356-361`) |
| Params | radius=2.0, threshold=13, huecurve (procparams.cc:1505-1506) | radius=4.0 (0.5–20), thresh=20.0 (0.5–128), mode=global (`:45-48`) |
| Magic constants | ít (33, 5, 0.5, 2) | nhiều hơn (MAGIC_THRESHOLD_COEFF 33, avg_radius=24+4r, sampleidx…) — chính tác giả ghi "most are chosen arbitrarily" (`:163-165`) |

**Verdict cho astro:** dùng thuật toán RT (full-window, ít magic, active). darktable lattice + region-growing là tối ưu tốc độ cho ảnh chụp thường, không mang lại lợi ích chất lượng cho astro, và module đã deprecated. Điểm cần chú ý khi port: window đầy đủ của RT tốn `O(N·(2·halfwin)²)` nhưng halfwin nhỏ (5) ⇒ vẫn rẻ trên GPU.

## 4. Data flow

- In: RGB linear master (channels-first `(3,H,W)` float32 — CLI stack; hoặc `(H,W,3)` GUI pipeline, convert trước khi gọi).
- Convert RGB → XYZ (D65) → CIELab: `L,a,b` float; a,b scale tự chọn nhưng **phải cố định & calibrate thresh theo scale đó** (xem §6 note scale-invariance).
- Intermediate: `ã,b̃` (2 × float32 H×W), `C` (float32 H×W), `fringe` (float32 H×W), `labOriginal` (copy a,b).
- Out: `L` không đổi; `a,b` mới; convert ngược Lab → RGB (channels-first/last theo caller).
- NaN/Inf: xử lý trước (xem §7).

## 5. File map

| File | Thay đổi |
|---|---|
| `src/astrostack/postprocess/unpurple_lab.py` | **NEW.** Pure xp-compatible core (numpy/cupy): `_rgb_to_lab`, `_lab_to_rgb`, `gaussian_blur_separable`, `_chroma_map`, `_relative_threshold_factor`, `_correct_flagged`, `unpurple_lab` |
| `src/astrostack/postprocess.py` (hoặc module postprocess hiện hữu) | EDIT. Đăng ký bước `unpurple` trong finish pipeline; thay/đặt cạnh Siril unpurple hue-band (giữ hue-band phía sau flag fallback-compat) |
| `src/astrostack/gpu/` | Nếu cần fast path: `unpurple_lab_gpu.py` (Parity gate, §9) |
| `tests/test_unpurple_lab.py` | **NEW.** Golden vectors (§8) |
| `reports/research_20261107/R4_*.md` | (không sửa — ghi nhận đính chính trọng số R4 §1.2 trong card này) |

Không đụng `fits_stack.py` stacking engines; module này là postprocess (không phải stacking).

## 6. Interfaces (pure, xp-compatible)

```python
@dataclass(frozen=True)
class UnpurpleParams:
    radius: float = 2.0           # σ Gaussian blur (RT default)
    thresh: int = 13              # giá trị RT; flag iff C_i > 5*(thresh/33)^2 * C_bar
    hue_curve: xp.ndarray | None = None   # (N,2) flat = None; chưa cần version đầu
    protect_blue_stars: bool = True        # starmask candidate-list gate (R2 §4.4)
    min_abs_chroma: float = 0.0  # gate phụ: bỏ qua pixel |(a,b)| quá nhỏ (noise)
    max_percent_pixels: float = 2.0  # tiêm chủng: >2% ảnh bị flag ⇒ raise (thresh sai)

def unpurple_lab(
    rgb: xp.ndarray,                 # (3,H,W) or (H,W,3), float32, linear
    params: UnpurpleParams = UnpurpleParams(),
    *,
    star_mask: xp.ndarray | None = None,  # bool (H,W) True=giữ nguyên (candidate stars)
    xp: module = np,
) -> xp.ndarray:                     # cùng shape/layout, L giữ nguyên
```

- Thuần, không I/O, không logging; raise `StackError` với reason string (`unpurple_flat_chroma`, `unpurple_too_many_flagged`, `unpurple_scale_mismatch`).
- Layout: nhận cả 2 layout, luôn trả về đúng layout đầu vào.

## 7. Params & defaults

| Param | Default | Nguồn |
|---|---|---|
| `radius` | 2.0 | RT default (procparams.cc:1505); halfwin=5 |
| `thresh` | 13 | RT default (procparams.cc:1506) ⇒ flag iff `C_i > 0.776·C̄`. **Cảnh báo:** scale a,b của RT ≠ scale AstroStack, nhưng công thức chỉ dùng tỷ lệ ⇒ nếu giữ công thức nguyên bản thì default có thể dùng thẳng; mọi khác biệt chỉ do hue curve + boundary. Cần A/B trên M45 |
| `hue_curve` | None (flat ⇒ factor 1) | R4 §1.2: flat để không có vùng hue cấm; hue curve user-tùy chọn sau |
| `protect_blue_stars` | True | R2 §4.4 (starmask candidate-list + gate ΔE) |
| Layout chuẩn hóa | a,b ∈ [−128,128] (Lab chuẩn, D65) | R5 §1.2; docs giữ invariance |

## 8. Edge cases

1. **Sao nhỏ (FWHM 2–3 px, Seestar)** — toàn bộ sao là gradient chroma ⇒ có thể bị flag ở rìa (xem §11 Q1). Mitigation mặc định: `protect_blue_stars` (starmask candidate-list, R2 §4.4) + gate min_abs_chroma.
2. **Đối tượng rộng chroma đồng nhất (tinh vân/HII)** — C_i ≈ 0 (blur ≈ gốc) ⇒ không flag ⇒ giữ nguyên (đây là cơ chế chống false-positive chính).
3. **Sao lam thật O/B/A** — thân/nền đồng nhất ⇒ không flag; chỉ rìa sao (gradient) có thể bị sửa nhẹ ⇒ bắt buộc test golden §8.2.
4. **Nền nhiễu S thấp** — C_i nhỏ ⇒ `fringe` lớn ⇒ không flag; nếu nhiễu mạnh C̄ lớn ⇒ threshold tự nâng ⇒ an toàn.
5. **NaN/Inf/0** — fill trước (median fill + inpaint, như `cfa.py:299-311` mô hình); ảnh toàn 0/NaN ⇒ raise `unpurple_flat_chroma`.
6. **Biên ảnh** — cửa sổ clamp (RT dùng clamp biên với kernel chuẩn hóa b0/b1, gauss.cc:1448-1456); không xử lý đặc biệt.
7. **Quá nhiều pixel flag (>2%)** — khả năng thresh sai/ảnh chưa cân bằng màu ⇒ raise (no silent fallback).
8. **Sao bão hòa 65535** — vùng clip đồng nhất ⇒ C_i≈0 ⇒ không bị sửa; nếu cần, gate saturation riêng (ngoài scope card này).

## 9. Test plan

### 9.1 Golden vectors (CPU pytest, `tests/test_unpurple_lab.py`)
1. **Fringe synthetic:** ảnh nền xám + 1 vòng magenta (a>0,b<0) quanh đĩa trắng → sau `unpurple_lab`: chroma vòng giảm ≥60%, `L` tại vòng không đổi (bit-exact), nền không đổi.
2. **False-positive sao lam (bảo vệ O/B/A):** sinh 3 sao (Moffat FWHM 2.5px, B−V theo P&M13/R5 §1.2: O (B−V≈−0.31), B (−0.15), A (0.0)) trên nền sky; đếm pixel bị flag trong bán kính 2×FWHM: phải ≤1% (hoặc 0 nếu `protect_blue_stars`).
3. **Threshold sensitivity:** sweep thresh ∈ {5,13,20,33} trên fixture 1: % pixel flag, Δchroma vòng; ghim curve (flag ≈ tỷ lệ nghịch thresh).
4. **Parity CPU/GPU:** cùng fixture, numpy vs cupy: `max|ΔL|==0` và `max|Δa,b| ≤ 1e-6`.
5. **Determinism:** 2 lần chạy cùng input → sha256 output giống nhau.
6. **Hue modulation:** với hue_curve đặt 0 toàn miền → không có pixel nào flag (factor=0).
7. **Layout:** `(3,H,W)` vs `(H,W,3)` cho cùng dữ liệu → kết quả tương đương ngược layout.

### 9.2 Gate tích hợp
- **E-gate:** chạy trên 5 raw M45 (câu lệnh AGENTS.md) → xác nhận không color cast mới, preview giữ cấu trúc; đếm % flagged (mục tiêu <1–2%).
- **Canary/regression:** suite hiện hữu 863 tests không đổi (module mới không sửa path cũ khi disabled).

## 10. Perf budget (machine: RTX 5060 8GB + Ryzen 9 8940HX)

| Item | Budget |
|---|---|
| CPU (numpy, full-window, 4K, radius=2) | ≤ 150 ms/frame (blur separable 2× + diff + window 9×9); anchor: đo trước merge |
| GPU (cupy) | ≤ 15 ms/frame (kernel fused); parity ≤1e-6 |
| VRAM | +4 buffer H×W float32 (~4×32MB@4K) trong pool cap |

## 11. Fallback policy (no silent fallback)

1. Mọi lỗi raise `StackError` có reason (danh sách §6) — không bao giờ trả về input nguyên vẹn mà không báo.
2. `protect_blue_stars=True` mặc định: nếu starmask không có sẵn ⇒ tự detect (giảm sensitivity) hoặc chạy không gate nhưng ghi telemetry `gain=unpurple_no_starmask`.
3. GPU lỗi ⇒ fallback CPU kèm log reason (không nuốt exception).
4. Hue curve chưa hỗ trợ trong version đầu ⇒ reject param khác None (chưa silent ignore).

## 12. Open questions

| # | Câu hỏi | Bằng chứng cần | Blocks |
|---|---|---|---|
| Q1 | Sao nhỏ Seestar (FWHM 2–3px) bị desaturate rìa bao nhiêu khi không có starmask? Có cần radius ≥ FWHM để tránh? | Golden 9.1.2 + A/B starmask on/off trên M45 | `protect_blue_stars` default |
| Q2 | Scale a,b nào cho AstroStack (std Lab D65 hay scale RT 0..65535) — default thresh=13 đúng trên scale nào? | A/B thresh sweep trên M45 thật so với visual consensus | thresh default freeze |
| Q3 | Có nên thêm gate "chỉ write nếu \|C_new\| < \|C_old\|" (soft clamp) — lệch nhỏ so với RT? | đo % pixel tăng chroma sau sửa trên M45 | thiết kế cuối |
| Q4 | Vị trí trong pipeline: trước hay sau stretch/white-balance? (RT chạy trên linear raw; R4 khuyến nghị sau color calibration nhưng trước stretch?) | A/B trên master M45 | file map + pipeline order |

---

*Research read-only (AI1). Source: RawTherapee `PF_correct_RT.cc:51-214` + `procparams.cc:1503-1527` + `gauss.cc:1372-1560` + `color.h:1914-1950`; darktable `defringe.c` (master). Chỉ file này được ghi; không sửa code.*
