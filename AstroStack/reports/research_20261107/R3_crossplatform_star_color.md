# R3 — Khảo sát đa nền tảng: star synthesis / star recovery / color-preserving re-insertion

- Date: 2026-11-07 · Author: AI1 (research) · READ-ONLY + web research (không sửa code)
- Liên quan: card 29 (`29_research_card_siril_star_color_filters.md`), R1 (`R1_HSL_color_safety.md`) — quyết định: có nên chuyển per-plane amplitude refit → HSL-preserve không?
- Câu hỏi trọng tâm: các stacker/xử lý ảnh thiên văn khác giữ/tái tạo màu sao thế nào? Có công cụ nào dùng **Gaia/catalog colors (BP−RP)** để tô màu sao khôi phục không?

---

## 0. Verdict ngắn

1. **Không công cụ nào trong khảo sát tô màu sao khôi phục bằng catalog (Gaia BP−RP).** Mọi luồng "star re-insertion / recovery" hiện có đều lấy màu từ **chính pixel gốc** của ảnh (H/S từ ảnh nguồn, hoặc pixel trực tiếp của star-layer). Catalog (Gaia/APASS/B−V) chỉ được dùng cho **color calibration (cân bằng trắng/phép màu)** — không cho synthesis.
2. **Có 2 tiền lệ trực tiếp cho "catalog color → RGB" trong pipeline thật:**
   - **OriginStack** (open-source, GPL-3.0): "Colour calibration against Gaia — star colors fitted against Gaia BP-RP data" — khẳng định rõ Gaia BP−RP được fit để chuẩn màu.
   - **Siril PCC** (`photometric_cc.c`): đổi Johnson B−V → nhiệt độ → RGB qua ICC transform cho white balance.
   - **nightlight**: bảng `bv2rgb` (B−V → RGB) dùng để chọn white point / cân bằng theo màu sao trung bình.
3. **Tool duy nhất có "synthetic star" thực sự là StarTools Synth** — nhưng chỉ tổng hợp *nhiễu xạ/diffusion PSF* (spikes, ring) quanh sao đã có, không sinh sao mới, không dùng catalog, không đổi màu.
4. **Implied for AstroStack:** HSL-preserve (giữ H/S gốc từ raw frames, tổng hợp L bằng PSF) là phương án **khả thi nhất và khớp xu hướng ngành**; Gaia BP−RP chỉ nên đóng vai trò *anchor màu dự phòng* cho vùng bão hòa (core lõi), không phải nguồn màu chính.

---

## 1. Bảng so sánh tổng

| Công cụ | Cơ chế star recovery/synthesis | Giữ màu? | Nguồn màu | Ưu | Nhược | License |
|---|---|---|---|---|---|---|
| **Siril** | `synthstar` (generate_synthstars): PSF-fit từng sao, giữ H/S gốc, cộng dồn Lsynth, sau đó HSL→RGB. Có `star_remix` (recomposition: starless + stars-only kèm stretch riêng). Thuộc tính "unclip" (`reprofile_saturated_stars`): PSF Gaussian riêng từng kênh cho sao cháy | Có (H/S từ ảnh gốc) | Pixel gốc (H/S); sat → per-channel profile | Nguồn mở, đã chứng minh round-trip gần lossless (R1: 3.9e-7); xử lý sat rõ ràng | Xóa nền (mask-only); cần guard clamp [0,1]; H/S vùng sat là rác (synthstar.c:727-728) | GPL-3.0 |
| **DeepSkyStacker (DSS)** | Không có recovery/synthesis/deconvolution (kernel xác nhận) | — | — | Ổn định, cũ | Không giải quyết được sao mất màu | GPL-2.0 |
| **ASTAP** | Không recovery. Có `star_colour_smooth` (làm mượt màu sao sáng, giữ luminance) + `global_colour_smooth` | Có (giữ luminance, chỉ trộn màu) | Pixel gốc | Nhanh, tích hợp Gaia photometry (BP/RP→V) cho phép quang trắc | Không tái tạo sao mất | GPL-3.0 |
| **StarTools** | **Synth** (synthetic PSF: diffraction/diffusion theo virtual telescope model — thêm spikes/ring); **Repair** (warp/redistribute pixel gốc chống sao méo — "retains the star's exact appearance and color"); **Shrink** (tighten/dim + "Color Taming" — chủ động pha màu sao vào nền). Không sinh sao mới | Có (Repair giữ nguyên pixel; Shrink có thể *đổi* màu theo ý user) | Pixel gốc (không catalog) | Synth là duy nhất trên thị trường cho PSF synthesis; Repair xử lý sao méo giữ màu tuyệt đối | Synth chỉ tăng hiệu ứng, không khôi phục sao mất; sản phẩm đóng | Closed (freeware) |
| **PixInsight** | Không có synthesis tích hợp. Star isolation qua **StarMask** / MorphologicalTransformation / HDRComposition; star removal qua StarNet/StarXTerminator (3rd-party ML) → xử lý starless + stars-only riêng rồi **recombine bằng PixelMath/blend**. Color calibration qua **PhotometricColorCalibration (PCC)** / **SPCC** (photometry/Gaia) | Có (khi recombine: màu là pixel gốc của stars-only layer; mask bảo vệ) | Pixel gốc (stars-only); catalog chỉ dùng cho calibration | Hệ sinh thái lớn, workflow tách lớp rất phổ biến | Không tự động re-insert; thủ công; đắt | Closed (commercial) |
| **AstroPixelProcessor (APP)** | Không synthesis. Star analysis (centroid 0.05px), star color calibration tool, preview filter giảm stretch highlights ("less saturated star cores"), selective color tool, LRGB composite | Có (selective color trên linear data) | Pixel gốc | Tự động hóa cao, làm việc trên linear data | Không tái tạo sao | Closed (commercial) |
| **GraXpert** | Không recovery/synthesis. v3.0: AI denoise linear; **v3.1: AI "stellar deconvolution"** (deconvolve *sao* riêng, không đụng object) và "object deconvolution" (không đụng sao) | Không đụng (model tách lớp) | — | Tách biệt star/object deconv — rất khớp ý tưởng "chỉ đụng L" | Chỉ làm nét, không phục hồi màu | MIT (AI models riêng) |
| **dwarf3 / DwarfLab** | Không có bằng chứng công khai về star synthesis; app xử lý trên thiết bị (stacking + AI denoise/sharpening theo marketing) | Không rõ | — | Tích hợp sâu phần cứng | Không minh bạch thuật toán | Closed (app) |
| **HoshinoWeaver** | Stacking/star-trail/alignment (star alignment cải tiến từ star_alignment); "缩星" (star shrinkage). Không AI, không synthesis | Có (xử lý trên ảnh màu) | Pixel gốc | Python, streaming, DAG pipeline | Không recovery | MPL-2.0 |
| **OriginStack** | Không synthesis. **Star reduction** giữ "peak, colour and surrounding noise"; **star removal** ghi sidecar `_starless.fits`; galaxy-mode bảo vệ halo. **"Colour calibration against Gaia" — star colors fitted against Gaia BP-RP**; "Colour-preserving stretch" + gray-locus fallback | Có (star reduction giữ màu; stretch colour-preserving) | **Gaia BP−RP (calibration)** + pixel gốc (reduction) | Tích hợp Gaia trực tiếp; GPL; sinh ra từ cộng đồng Celestron Origin/Seestar | Calibration ≠ synthesis (không tô màu theo catalog) | GPL-3.0 (≤2.10.1 MIT) |
| **nightlight** | Không recovery. Bảng `bv2rgb` (B−V→RGB, nguồn vendian.org) dùng cho SetBlackWhitePoints (màu sao trung bình); color ops trong HSLuv/HCL (SCNR, hue rotate, desaturation theo hue) | Có | B−V catalog (cho WB) + pixel gốc | Go, xử lý màu hiện đại (OKLab/HSLuv) | Không synthesis | GPL-3.0 |
| **OpenSkyStacker / SerStacker / astra_lite** | Không recovery/synthesis/deconvolution (đã grep toàn bộ source) | — | — | — | — | MIT / MIT / MIT |

---

## 2. Chi tiết từng công cụ (kèm nguồn)

### 2.1 Siril (đã có bản phân tích sâu — R1/card 29)
- `synthstar.c` (`D:\tapcode\research\astro-stackers\siril\src\filters\synthstar.c`) — `rgb_to_hsl_float_sat`/`hsl_to_rgb_float_sat` trong `colors.c:145-183,80-135`; pipeline: detect star → PSF (Moffat/Gaussian; ép Gaussian nếu sat, `:532-535`) → giữ H/S gốc + cộng dồn Lsynth → normalize max=1 (`:562-570`) → HSL→RGB + trap NaN (`:575-582`). **Cơ chế này chính xác là "color-preserving re-insertion" mà AstroStack đang cân nhắc.**
- `reprofile_saturated_stars` (`:666-848`): star sat → phát hiện theo từng kênh, tạo Gaussian per-channel, replace vùng > sat, median-blur nối. **Chú ý:** Siril tự ghi không tin H/S trong vùng sat (`:727-728`).
- `star_remix` (`src/gui-gtk4/remixer.c`, `uifiles/dialog_star_remix.ui`): recompose từ **starless image + star mask image** (thường là đầu ra StarNet), mỗi ảnh stretch riêng; colour stretch model: evenly-weighted luminance / human-weighted luminance / independent channels. **Nghĩa là Siril cũng có paradigm "re-insertion qua layer" như PI, màu lấy từ star-mask image.**
- `photometric_cc.c` (PCC): `BV_to_T(bv)` → `TempK2rgb(..., TempK, ICC transform)` (`:127`, `:786-791`) — **Johnson B−V → nhiệt độ → RGB**, dùng cho white balance. Đây là tiền lệ "catalog color → RGB" trong Siril (calibration, không phải synthesis).
- Nguồn web: https://siril.org (chính thức); local repo như trên.

### 2.2 DeepSkyStacker
- Kernel `DeepSkyStackerKernel/` (local clone) — không có deconvolution/PSF/star recovery (grep rỗng). Star mask chỉ dùng cho registration/stacking. Channel alignment (`CChannelAlign::AlignChannels`) để chống CA/drift màu, không phải recovery.
- Nguồn: local `D:\tapcode\research\astro-stackers\DSS`; https://www.deepskystacker.org

### 2.3 ASTAP
- Post-processing: `osc_colour_fix`/`lrgb_colour_fix` (`unit_stack.pas:13274/13315`), `global_colour_smooth` (`unit_stack.pas:1172` — "Bright star colour smooth. Combine color values of wide x wide pixels, keep luminance intact"), UI có `star_colour_smooth` (đường kính, số sao).
- Gaia: `unit_online_gaia.pas` — `transform_gaia` (BP/RP→Johnson V, nguồn EDR3 photRelations) chỉ phục vụ **photometry/plate solving**, không render màu.
- `astap_main.pas:5290` — build synthetic 16-bit image (background gradient + shot noise) chỉ phục vụ test codec/camera, mono, không phải sao màu.
- Nguồn: local `D:\tapcode\research\astro-stackers\ASTAP`; https://www.hnsky.org (ASTAP official mirror) — project page: https://astap.sourceforge.net

### 2.4 StarTools (web — https://www.startools.org/modules)
- **Synth**: "generates physically correct diffraction and diffusion of point lights (such as stars) in your image, based on a virtual telescope model"; "can physically model and emulate most real optical systems"; cảnh báo abuse (Hubble Heritage dùng cho aesthetic). Không đề cập màu/catalog — synthesis chỉ là PSF optics.
- **Repair**: "attempts to detect and automatically repair stars that have been affected by optical or guiding aberrations"; Warp (reverse-warp pixel gốc) / Redistribute (recalculate appearance như point light); **"retains the star's exact appearance and color"** — minh chứng "dùng pixel gốc để giữ màu" rõ nhất.
- **Shrink**: Tighten/Dim + "Color Taming" ("forces stars to progressively adopt the colouring of their surroundings") — ngược lại với giữ màu: đây là lựa chọn chủ động.
- License: closed freeware (trang chủ không công bố license mở).

### 2.5 PixInsight
- Không có process synthesis tích hợp trong tài liệu công khai. Workflow phổ biến (cộng đồng): StarMask cô lập sao → xử lý riêng → recombine. Star removal phổ biến nhất qua **StarXTerminator** (ML, tạo `_starless` + stars-only; "allows separate processing of stars and background objects" — https://rc-astro.com/resources/StarXTerminator/). Màu khi recombine = pixel gốc của stars-only.
- **Color calibration**: tutorial chính thức "Photometry-Based Color Calibration in PixInsight" (Vicent Peris & Juan Conejero): "PhotometricColorCalibration (PCC), a new tool to apply a white balance to deep-sky images based on photometry measurements of stars" (https://pixinsight.com/tutorials/). PCC/SPCC dùng photometry (Gaia EDR3 options) — nhưng đây là **calibration toàn cục**, không tô màu sao riêng.
- Sửa sao cháy: không có process riêng; cộng đồng dùng HDRComposition / clone stamp / MT; không có nguồn chính thức trích dẫn được ở đây (web chặn bot).

### 2.6 AstroPixelProcessor
- https://www.astropixelprocessor.com (verified): "accurate star analysis ... 0.05 pixel (Intensity Weighted Centroiding)", "tool for star color calibration", preview filter "reduce the stretch in the highlights, giving tighter stars and less saturated star cores", "selective color tool", "RGB composite tool with Luminance implementation (LRGB, LHaRGB, SHO)". Không có synthesis.
- License: closed commercial.

### 2.7 GraXpert
- https://github.com/Steffenhir/GraXpert (README, verified): gradient removal (RBF/Splines/Kriging + AI). 
- Releases (https://github.com/Steffenhir/GraXpert/releases): **3.0.0**: AI denoise linear; **3.1.0rc2**: "Added an ai model for stellar deconvolution. That is, deconvolving stars. The actual object (galaxy, nebulosity, ...) should not be affected"; **3.1.0rc1**: object deconvolution tách biệt. → **Khớp ý tưởng: tách "star shaping" khỏi object; không đụng màu.**
- License: MIT (AI models đóng gói ONNX riêng).

### 2.8 dwarf3 / DwarfLab
- https://dwarflab.com (homepage, verified) chỉ liệt kê đặc tính phần cứng; help center (https://help.dwarflab.com) không công bố chi tiết thuật toán. **Không có bằng chứng công khai về star synthesis hay nguồn màu.** Đánh dấu "unknown" thay vì suy diễn.

### 2.9 HoshinoWeaver
- https://github.com/S-T-A-R-Laboratory/HoshinoWeaver (README, verified): "general-purpose image preprocessing tool", star-trail (max-value + noise equalization), "缩星" (star shrinkage), star-point aligned stacking (perspective/distortion models), time-lapse aligned denoise; **không AI, không synthesis**; OpenMP + optional GPU; MPL-2.0. Cảnh giác: tên gây hiểu lầm "Weaver" nhưng không phải tool sinh sao.

### 2.10 OriginStack
- https://github.com/hd152/originstack (README, verified): "full-featured Python pipeline (quality analysis → registration → stacking → post-processing)" cho Celestron Origin, Seestar S50/S50 Pro và OSC/DSLR bất kỳ.
- Trích dẫn chính: **"Colour calibration against Gaia" — star colors fitted against Gaia BP-RP data**; fallback "gray-locus method"; "Colour-preserving stretch"; "Star reduction (narrows each star's profile, keeping its peak, colour and the surrounding noise)"; "Star removal (writes a _starless.fits sidecar; main output keeps stars)"; "Halo subtraction anchored on Gaia"; "PSF tilt equalisation".
- License: GPL-3.0 (≤2.10.1: MIT).
- **→ Đây là minh chứng mạnh nhất: Gaia BP−RP đã được dùng trong thực tế để chuẩn màu ảnh; nhưng vẫn KHÔNG dùng để tô màu sao khôi phục (reduction giữ màu từ pixel).**

### 2.11 nightlight
- https://github.com/mlnoga/nightlight (local clone + `_reports/nightlight.md`): `internal/fits/bv.go` — bảng `bv2rgb` (B−V từ -0.4..2.0 → RGB, interpolate từ vendian.org starcolor) dùng trong `SetBlackWhitePoints` (màu sao trung bình → white point); color ops trong HSLuv/HCL (`pixelops.go`).

### 2.12 OpenSkyStacker / SerStacker / astra_lite
- Cả ba: không deconvolution/PSF/star recovery (grep toàn bộ source rỗng — xác nhận trong `_reports`). OSS có sky-background subtraction nội bộ cho detection thôi.

---

## 3. Đặc biệt: "catalog colors (Gaia BP−RP)" được dùng ở đâu?

| Điểm dùng | Công cụ | Vai trò | Có tô màu sao? |
|---|---|---|---|
| Gaia BP−RP fit | **OriginStack** | Colour calibration (fit WB từ màu sao so với Gaia) | Không |
| Photometry (Gaia/APASS) | **PixInsight PCC/SPCC** | White balance theo photometry sao | Không |
| Johnson B−V → TempK → ICC | **Siril PCC** | White balance | Không |
| B−V → RGB table | **nightlight** | White point / cân bằng theo màu sao | Không (chỉ WB) |
| Gaia BP/RP → Johnson V | **ASTAP** | Photometry/plate solving | Không |
| Synthetic stars từ catalog | — | Không tìm thấy trong khảo sát | — |

**Kết luận mục này:** chưa có công cụ nào dùng Gaia/catalog để *tô màu sao khôi phục*. Catalog màu chỉ được dùng cho calibration — và calibration toàn cục **không giải quyết được** vấn đề của AstroStack (sao mất màu vì blend neutral), vì nó chỉ đổi trắng/cân bằng tổng thể, không sửa từng sao.

---

## 4. Đề xuất cho AstroStack

### 4.1 Phương án khả thi nhất: **raw-frame H/S (HSL-preserve), có mask SNR + guard bão hòa** — khớp xu hướng ngành
- Lý do: (i) 100% công cụ có recovery đều dùng pixel gốc làm nguồn màu (Siril, StarTools Repair, PI/StarXTerminator, APP, OriginStack); (ii) R1 đã chứng minh round-trip gần lossless; (iii) AstroStack có sẵn raw frames còn giữ sao (AI-suppress chỉ xóa khỏi master) → nguồn H/S luôn có.
- Phải giữ 4 guard của R1: pre-clamp [0,1]; NaN/Inf xử lý tường minh; **mask H/S theo SNR** (Lsynth ≥ k·σ_local, k≈2–3; ngoài mask → fallback per-plane refit); saturated-star guard → màu annulus hoặc per-channel profile (như Siril `reprofile_saturated_stars`).

### 4.2 Gaia BP−RP: dùng làm **anchor màu dự phòng**, không làm nguồn chính
- Kịch bản đáng giá nhất: sao bão hòa hoặc sao mất hẳn khỏi raw (hiếm) → không có H/S gốc đáng tin. Khi đó: Gaia BP−RP của sao đó (nếu đã có plate solve + tra cứu) → B−V → nhiệt độ → RGB (đường đi đã có sẵn: Siril `BV_to_T`+ICC, nightlight `bv2rgb`, hoặc Planckian locus) → dùng làm màu thay thế cho core.
- **Rủi ro:** (1) Gaia cho *màu khoa học* (BP−RP) trong hệ Gaia, không phải màu camera; cần transform sang hệ camera (QE sensor + filter), nếu không sẽ lệch hue (đặc biệt sao đỏ M/K, SED khác Planck); (2) độ chính xác phụ thuộc plate solve + file catalog (cần offline cache — AstroStack đã có kinh nghiệm Gaia TAP); (3) màu từ catalog không "đồng nhất" với khí quyển/độ cao/tắt dần (extinction) — khi chụp ở horizon thấp màu sẽ khác; (4) extra complexity: cần magnitude/RaDec cho từng sao → không miễn phí về I/O.
- Nhẹ hơn: dùng **B−V trung bình theo lớp quang phổ** hoặc "G2V-like" neutral anchor (như SPCC dùng G2V reference) cho trường hợp không tra cứu được.

### 4.3 Cat-based (tô màu toàn bộ theo catalog): không khuyến nghị
- Mất "địa phương hóa" (local color response), chi phí cao, và chưa có tool nào làm — rủi ro mới mà không có tiền lệ.

### 4.4 Tóm tắt quyết định đề xuất
| Phương án | Khả thi | Chi phí | Rủi ro | Đề xuất |
|---|---|---|---|---|
| HSL-preserve từ raw frames + guard | Cao | Thấp (đã có code path, chỉ thêm blend) | Thấp-vừa (đã định lượng ở R1) | **Primary** |
| Gaia BP−RP anchor cho sat core | Vừa | Vừa (tra cứu + transform) | Vừa (màu chuẩn khác hệ camera) | Secondary/fallback |
| Cat-based toàn bộ | Thấp | Cao | Cao (chưa có tiền lệ) | Không |

---

## 5. Nguồn (URL)

- Siril: local `D:\tapcode\research\astro-stackers\siril\src\filters\synthstar.c`, `src\algos\colors.c`, `src\algos\photometric_cc.c`, `src\gui-gtk4\remixer.c`; web: https://siril.org
- DSS: local `D:\tapcode\research\astro-stackers\DSS`; https://www.deepskystacker.org
- ASTAP: local `D:\tapcode\research\astro-stackers\ASTAP` (`unit_stack.pas:1172`, `astap_main.pas:5290`, `unit_online_gaia.pas`); https://astap.sourceforge.net
- StarTools: https://www.startools.org/modules/synth · /modules/repair · /modules/stars · /modules
- PixInsight: https://pixinsight.com/tutorials/ (Photometry-Based Color Calibration — Peris & Conejero); https://rc-astro.com/resources/StarXTerminator/
- AstroPixelProcessor: https://www.astropixelprocessor.com
- GraXpert: https://github.com/Steffenhir/GraXpert · https://github.com/Steffenhir/GraXpert/releases (3.0.0 / 3.1.0rc2)
- dwarf3: https://dwarflab.com · https://help.dwarflab.com (không có chi tiết thuật toán)
- HoshinoWeaver: https://github.com/S-T-A-R-Laboratory/HoshinoWeaver
- OriginStack: https://github.com/hd152/originstack
- nightlight: https://github.com/mlnoga/nightlight (`internal/fits/bv.go`)
- OpenSkyStacker/SerStacker/astra_lite: local `D:\tapcode\research\astro-stackers\{OpenSkyStacker,SerStacker,astra_lite}` + `_reports/*.md`

---

*End of R3. Read-only research; không file nguồn nào bị sửa (ngoài card/report này).*
