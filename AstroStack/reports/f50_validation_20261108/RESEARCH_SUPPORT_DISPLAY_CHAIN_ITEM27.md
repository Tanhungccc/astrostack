# RESEARCH SUPPORT — Item 27 display chain (neutralize → SCNR → neutralize → MTF)

Ngày: 2026-11-08 · Nguồn: 2 subagent (Siril/PI algorithms + audit nội bộ code chưa commit). Read-only.

---

## 0. Trạng thái

Item 26 đã commit (`bc530cc`); falsif metrics giờ PASS 20/20 (dist 0.0, ratio ~1.0–1.07) — harness đã sửa ổn.
Session đang làm **item 27**: `stretch.py` thêm `neutralize_chain` (11:47), `render_master.py` (11:47), `tests/test_render_stretch.py` (11:49).

## 1. Thuật toán chuẩn (Siril/PixInsight) — verbatim

**Siril BN** (`siril\src\algos\colors.c:1139-1179`):
- Bắt buộc chọn **rectangle nền** (GUI từ chối nếu không chọn); KHÔNG phải whole-frame median.
- Reference = `(median_R + median_G + median_B)/3`; chỉnh **cộng trừ (additive)**: `offset_c = mean_c − ref`, `p' = p − offset_c`. Lưu ý: ref từ **median**, nhưng offset dùng **mean**.
- Float path KHÔNG clip âm; ushort clamp [0, 65535]. Stats loại zeros/NaN (bias nếu vùng chọn có border đen).

**SCNR** (Siril `filters/scnr.c:81-169`, port từ PixInsight SCNR / HLVG):
- `maximum neutral` (PI classic): `m = max(R,B)`, `G' = min(G, m)`.
- `average neutral`: `m = 0.5(R+B)`; mask variants: `G' = G·(1−amount·(1−m))`.
- Amount 0.4–0.6 là convention; giữ `preserve lightness` (Lab L*) khi cần.
- **SCNR chỉ hạ G, không bao giờ nâng** — không fix được tint đỏ/xanh dương.

**MTF black point** (Siril `mtf.h:12-13` + `mtf.c:299-365`): black = `median − 2.8σ`, σ = 1.4826·MAD → **black ≈ median − 4.15·MAD(raw)**.

**Order canonical**: Linear → (DBE/ABE) → **BN → ColorCalibration → stretch → SCNR (post-stretch, optional)**. BN phải trên data linear.

**Double-neutralize**: không có prior art chính thức. Về mặt số: `BN → SCNR → BN ≡ SCNR → BN` (một pass sau SCNR) tới mức clip/rounding. → **Alternative canonical: SCNR → 1 BN → stretch → sRGB** (ít ops hơn, cùng kết quả gray); hoặc giữ SCNR trễ + gentle.

## 2. Audit chain hiện tại (số đo thật)

- `background_neutralization` (`stretch.py:79-117`): pedestal = **histogram mode của nửa dưới median** (không phải median/MAD), rồi **trừ và clip cứng tại 0** (`:112`, `:171`).
- `scnr_green` (`:314-332`): `G' = (G + min(G, min(R,B)))/2` = maximum-method, amount 0.5. ✓ nằm trong vùng canonical; max-method bảo vệ G emission tốt hơn average-neutral.
- Đo trên scene test (sky 1000/1010/1030): P1=(999.13, 1009.25, 1029.50); **P2=(0.87, 0.20, 0.29)**; sky cuối (0.005, 0.229, 0.244) → **KHÔNG trả sky về ~0** như docstring nói (`:160-161`); residual cross-channel ~0.23 ADU.
- Spike-skip heuristic (`:67-75`) nhận nhầm **floor clip tại 0 hợp lệ** thành border no-data → bỏ qua khối lượng → P2 nằm trên đám.

**Vấn đề lớn nhất — plateau mid-grey:** sau BN, sky nửa khối lượng tại 0; MTF anchor black âm (lo = 0 − 2.8σ) → **floor bị kéo lên render ở 0.20 (xám, không phải đen)**; cấu trúc mờ dưới sky+1σ bị dẹt thành một plateau. Đây là quyết định cần đo bằng eye-gate trên faint ring (NGC7293).

**Phụ**: float64 → float32 tại neutralize (`stretch.py:164`); `Y = mean 3 kênh` (không phải Rec.709); `chroma_sigma=3` thêm chroma mượt; uint8 truncate (không round); **render_neutral.py chạy chain 2 lần + `subtract_bg=256`** trên crop ≤600px (σ ≫ ảnh → highpass artifact) → **6 PNG đã sinh không phản ánh đúng chain đơn** như docstring mô tả.

## 3. Rủi ro (theo mức)

| Mức | Rủi ro | Chỗ |
|---|---|---|
| Cao | Clip floor → plateau 0.20; mất cấu trúc mờ nhất | `stretch.py:112,171` + MTF anchors |
| Trung bình | P2 ≠ 0, docstring sai (sky "~0 exactly"); residual 0.23 ADU — đúng failure mode chain định loại | `stretch.py:160-171` |
| Trung bình | `render_neutral.py` double-neutralize + subtract_bg=256 → bằng chứng PNG không khớp chain mô tả | `render_neutral.py:63,77` |
| Thấp-TB | SCNR trên data đã clip dịch cấu trúc xanh mờ → tím | `stretch.py:168-169` |
| Thấp | float32 cast; silent default flip (`neutralize=True` đổi mọi output cũ); `--scnr-amount` không argparse guard; dead `_shared_normalise` lo/hi (ASIF không dùng) | `stretch.py:187-188,235-236` |

## 4. Khoảng trống test (test_render_stretch.py)

Chưa test: two-pass vs one-pass tương đương; magnitude residual cross-channel (bound 0.5 quá rộng); SCNR amount=0 / invalid; mono input; NaN/Inf/hot; determinism float32/64; full `render()` (sRGB+uint8+PNG) — hiện chỉ test `_render_array`; CLI flags; tái hiện claim "B/G 1.19 từ 0.7 ADU G dip" trên master thật (chỉ synthetic).

## 5. Khuyến nghị (ưu tiên)

1. **Đo trước khi chốt**: chạy `render_neutral.py` sửa lại (bỏ double-neutralize, bỏ subtract_bg) để có bằng chứng eye-gate thật; đo stage-wise (post-P1 / post-SCNR / post-P2) trên F50 master để xác minh claim 0.7 ADU → B/G 1.19.
2. **Đơn giản hóa chain**: `SCNR → 1 BN → MTF → sRGB` (tương đương về gray, ít ops, bớt double-clip). Nếu giữ hai-pass: sửa docstring + thêm test so sánh one-pass.
3. **Quyết định clip floor**: chọn giữa (a) không clip cứng trong BN (như Siril float path, giữ đuôi âm) + MTF black từ phân phối trước clip; (b) chấp nhận plateau nhưng có test faint-structure visibility; (c) black anchor ≠ median − 2.8σ. Kiểm tra convention: nếu dùng MAD raw chưa ×1.4826 thì black cạn hơn Siril (2.8 vs ~4.15·MAD) → sky còn lại nhiều hơn → dễ tint.
4. **Optional ROI sampling** (Siril/PI yêu cầu rectangle nền): probe so sánh pedestal whole-frame vs góc trống trên F50 (NGC7293 có nebula lớn — có thể bias).
5. **Đóng test list §4** trước khi commit item 27.

## Key files

- `src/astrostack/stretch.py` (`neutralize_chain:149-171`, `background_neutralization:79-117`, `scnr_green:314-332`, `_robust_anchors`)
- `scripts/render_master.py` (`render:237-255`, `_render_array:151-234`)
- `reports/f50_validation_20261108/render_neutral.py`
- `tests/test_render_stretch.py`
- Siril: `colors.c:1139-1179`, `scnr.c:81-169`, `mtf.c:299-365`/`mtf.h:12`, `siril.h:122` (MAD_NORM 1.4826)
