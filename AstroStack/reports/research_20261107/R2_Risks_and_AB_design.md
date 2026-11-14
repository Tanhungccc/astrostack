# R2 — Red-team: Risk predictions & A/B F50 design for unpurple / SCNR / unclip (Siril) integration

- Date: 2026-11-07 · Role: AI3 red-team (read-only) · Scope: card 29 (`29_research_card_siril_star_color_filters.md`) Q1–Q4.
- Method: source read-only (Siril `unpurple.c` / `scnr.c` / `synthstar.c`; AstroStack `star_recovery.py` / `export.py`; metrics scripts `stepwise_50.py`, `canary_survival.py`, `s5_gaia_crosscheck.py`, `inject_recover_ring.py`; gates `docs/12_TEST_PLAN.md`, `reports/acceptance_825/STAR_RECOVERY_TEMPORAL_GATES.md`, `docs/17_STAR_RECOVERY_GATES.md`, `docs/08_PROGRESS.md`). No code modified, no GPU run, no tests run.

---

## 0. Reference index (file:line)

| # | Anchor | Ý nghĩa |
|---|---|---|
| R1 | `siril/src/filters/unpurple.c:71-76` | `is_purple`: HSV hue ∈ [0.40, 0.99], s/v **không được kiểm tra** |
| R2 | `unpurple.c:207` | luminance = 0.299R+0.587G+0.114B |
| R3 | `unpurple.c:210-213` | gate: starmask>0 hoặc luminance>thresh; thresh=0 ⇒ mọi pixel dương |
| R4 | `unpurple.c:216-223` | mod_b blend: target_blue=G·0.587/0.114 ≈ 5.15·G; blue=0.4b+3.09G (mod_b=0.4); rồi ×(mod_b·G+mod_b) |
| R5 | `unpurple.c:137-143` | starmask: size=2·max(fwhm); fringe=10+threshold·size^1.5; radius=√(size²+fringe²) |
| R6 | `siril/src/filters/scnr.c:119-135` | 4 mode; MIN-form: G=min(G, max(R,B)) |
| R7 | `scnr.c:114-145` | preserve lightness: linRGB→XYZ→LAB→đổi G→LAB→XYZ→linRGB; đếm vượt 1 (nb_above_1) và truncate |
| R8 | `siril/src/filters/synthstar.c:226-308` | `replace_sat_star_in_buffer`: synthfactor = (orig<sat)? orig/sat : 1; L += max(synth·synthfactor+orig·(1−synthfactor)−sat, 0) |
| R9 | `synthstar.c:263-286` | median-blur 9 điểm trên vòng 2/3–4/3 half-kernel (join) |
| R10 | `synthstar.c:292-300` | **copy-back resbuf→Lsynth có loop `for(psfx=size·2/3; psfx<size·2/3; …)` ⇒ 0 iteration — median blur là dead code** |
| R11 | `synthstar.c:801-813` | rescale toàn ảnh ÷ bufmax nếu max>1 (đổi flux tuyệt đối) |
| R12 | `synthstar.c:785` | unclip dùng `makegaussian(size, fwhmx, lum−bg, …)` — chỉ channel bão hòa |
| R13 | `synthstar.c:178-202` | H/S copy **từ ảnh gốc** tại pixel (không phải từ sao riêng) |
| R14 | `AstroStack/src/astrostack/star_recovery.py:96-111` | raw frames debayer → (3,H,W); master không có sao (AI-suppress) |
| R15 | `star_recovery.py:1097-1105, 1223-1247` | S5 color-coherent: shared detection + median amplitude + per-plane gate 2σ |
| R16 | `star_recovery.py:176` | amplitude cap 3× patch peak |
| R17 | `export.py:80-91` | chroma_blobs metric: \|r−g\|>250 hoặc \|b−g\|>250 & ~core(lum>sky+2500) |
| R18 | `reports/acceptance_825/stepwise_50.py:80-91` | cùng metric (nguồn chạy S1–S5) |
| R19 | `stepwise_50.py:71-77` | ring SNR ≈ (median ring 55–85px − median annulus 150–250px)/MAD |
| R20 | `stepwise_50.py:94-99` | star_count(5σ): median31 bg-subtract, res>5σ |
| R21 | `reports/acceptance_825/canary_survival.py:89-115` | aperture_flux: flux 9×9 trừ median bg 29×29, tìm local max ±14px |
| R22 | `reports/acceptance_825/s5_gaia_crosscheck.py:184-215` | recovered stars = S5−S4 excess > 6σMAD; chromatic-suspect = unmatched & max(exc)−min(exc)>150 ADU |
| R23 | `docs/08_PROGRESS.md:60-62` | S5: chroma 194→216 (gate ≤1.05× baseline), 6/252 chromatic-suspect, canary ±0%; S5b wall 1593s |
| R24 | `docs/17_STAR_RECOVERY_GATES.md:5` | slice-5 gates: G1 20/20 ≤1px, G2 no phantom, G3 aperture flux median 0.823 |
| R25 | `docs/12_TEST_PLAN.md:29-45` | metric/gate framework; injection-recovery ring 8/16/32 ADU ≥0.90; ΔE2000/FWHM/roundness gates |

---

## 1. Failure modes — unpurple (Q2)

### 1.1 (a) Hue band 0.40–0.99 ăn nhầm sao xanh/đỏ thật — ƯỚC LƯỢNG TỪ VẬT LÝ SAO

HSV hue (0–1): đỏ 0/1, vàng 0.167, lục 0.333, cyan 0.5, lam 0.667, magenta 0.833. Band [0.40, 0.99] phủ **cyan → lam → tím → magenta → cận-đỏ**, tức "mọi màu lạnh + mọng" — KHÔNG phải riêng tím (comment `unpurple.c:70` "we still need a better purple detector" xác nhận).

Ánh xạ màu sao thật (WB chuẩn nền trời, như AstroStack render):
- Sao O/B/A (T≥10.000K, B−V ≤ 0.0): trắng-lam → hue ≈ 0.55–0.68 ⇒ **TRONG band**.
- Sao F/G (Sun-like, B−V ≈ 0.65): vàng-trắng → hue ≈ 0.12–0.15 ⇒ ngoài band.
- Sao K/M (Aгcturus, Betelgeuse, B−V ≥ 1.2): cam-đỏ → hue ≈ 0.02–0.10 ⇒ ngoài band.

**Kết luận:** detector không phân biệt "tím do quang sai" với "lam do vật lý"; toàn bộ sao lam thật (O/B/A, cả sao lùn trắng) bị sửa B về 5.15·G → dịch sang cyan/lục, biến sao lam thành "sao đổi màu" mới. Ước lượng tần suất: trường NGC 7293 (b=−57°, halo) ~5–10% số sao sáng có B−V<0.3; với 252 sao recovered → kỳ vọng 12–25 sao lam bị đụng. **Severity: HIGH** — đúng vào artifact "sao đổi màu" mà Q2 muốn sửa, nhưng theo hướng tạo mới.
- Sự kiện phụ: band không kiểm tra saturation (R1) ⇒ pixel nền xám có hue nhiễu lọt band + luminance>0 (R3) cũng bị sửa.

### 1.2 (b) `mod_b × luminance_factor(=green)` khuếch đại nhiễu vùng tối

Công thức (R4), với mod_b=0.4:
- `blue = 0.4·blue + 3.09·G` (bước 1: pha B theo G).
- `blue = blue·(0.4·G + 0.4)` (bước 2: nhân theo green).

Đạo hàm theo nhiễu (giả σR≈σG≈σB=σ):
- Vùng tối (G≈0.4–0.6): hệ số 2 ≈ 0.56–0.64 ⇒ blue″ ≈ 0.24b + 1.85G ⇒ nhiễu B trở thành hầu hết do G: σB″ ≈ 1.85σ (cùng bậc nhưng **tương quan chéo R–B bị đổi dấu/dạng** — có thể tăng chroma_sigma vùng nền).
- Vùng sáng trung bình (G≈0.8–1.0): hệ số 2 ≈ 0.72–0.80 ⇒ blue″ ≈ 0.32b + 2.47G ⇒ **thổi B lên ~2.5×G**: mọi pixel lục (nebula OIII, nền) bị phủ cyan, có nguy cơ clip >1 khi write (ushort path nhân USHRT_MAX — `unpurple.c:226-228`, không clamp).
- Hàm không đơn điệu và không idempotent: lặp 2 lần với G cố định hội tụ B→5.15G (cyan đậm); 2 lần ≈ áp 2 lần filter (Q1d). **Severity: HIGH** trên vùng sáng, MEDIUM trên nền.

### 1.3 (c) Tương tác starmask fringe (bán kính 10+threshold·size^1.5)

Công thức (R5): radius = √((2·fwhm)² + (10 + threshold·(2·fwhm)^1.5)²).
- threshold=0: fringe=10 → radius ≈ 2·fwhm + 25/fwhm (khiêm tốn).
- threshold=0.5, fwhm=4: fringe=10+0.5·8^1.5=10+11.3=21.3 → radius=√(64+454)≈22.8px → **đĩa 45px/sao**. NGC7293 có ~5000 sao recovered (STARNSRC 5104, R23) → mask disk chồng phủ → phủ gần toàn ảnh → không khác gì "bỏ starmask".
- threshold=1.0, fwhm=3: fringe=10+1·6^1.5=10+14.7=24.7 → radius≈26px → 52px đĩa. Cấp số nhân với size^1.5 ⇒ **cấm tỷ lệ với diện tích ảnh lớn**: với khung 4K, 1 sao sáng phủ ~0.02% ảnh nhưng 5000 sao phủ ~toàn ảnh.
- **Severity: HIGH** nếu port nguyên công thức + threshold>0; MEDIUM nếu threshold=0 (fringe hằng 10) hoặc dùng chính candidate list recovery thay vì re-detect.

### 1.4 (d) Áp 2 lần với filter hiện có

Pipeline hiện tại: `photo_export` đã có `chroma_flatten` (R: `export.py:258-277`) khử speckle <32px bằng block-mean R−G/B−G. Nếu thêm unpurple **trước** export rồi `photo_export` lại flatten chroma → hai cơ chế chồng: unpurple dịch B theo G (tạo cyan) → chroma_flatten kéo lại 1 phần → màu cuối phụ thuộc thứ tự, không tái lập; với `save_jpg_preview` saturation_boost>1 (export.py:143-151) cyan bị đẩy thêm. Khuyến nghị: unpurple chỉ chạy 1 lần **sau** star-recovery, **trước** stretch, và KHÔNG kết hợp với chroma_flatten trong cùng ảnh (chọn 1 trong 2) — hoặc gate bằng test đơn vị: áp 2 lần phải cho output giống 1 lần (hiện không đúng, R4 không idempotent).

---

## 2. Failure modes — SCNR (Q3)

### 2.1 Ăn nhầm tín hiệu xanh lá thật

MIN-form (R6) chỉ giữ G khi G≤max(R,B). Tín hiệu thật có G>max(R,B):
- **Tinh vân hành tinh / teal OIII**: Helix (NGC 7293) — vòng chính phát OIII 500.7nm + Hβ ⇒ teal/cyan: G cao hơn R và B ở vòng sáng. Đây CHÍNH là target của ring-SNR gate (R19) — SCNR sẽ cắt đỉnh G trên vòng ⇒ giảm ring SNR và làm lệch màu vòng.
- **Sao phát xạ / đôi quang phổ** (Wolf-Rayet, P Cygni, YSO): hiếm trong F50 nhưng không phải 0.
- **Nhiễu thuần**: với 3 kênh nhiễu Gaussian độc lập, P(G>max(R,B)) = 1/3 ⇒ ~1/3 số pixel nền bị kéo G xuống max(R,B) < G ⇒ phân phối G bị skew âm, median G tụt ~0.17σ (ước lượng: E[max(R,B)]=0.564σ; E[G−max|G>max]≈0.5σ; ×1/3). Với σ≈62 ADU (AGENTS noise 62) ⇒ lệch ~10 ADU trên nền ⇒ tạo thiên kiến magenta + nhiễu G tương quan nghịch với R/B ⇒ có thể **tăng** chroma_sigma chứ không giảm. **Severity: MEDIUM-HIGH** nếu dùng full-strength min-form trên nền có nhiễu mạnh; nên dùng mask mode có `amount` hoặc gate chỉ áp vùng có G cao bền vững (không nhất thời).
- Lưu ý: Seestar GRBG green cast đã đo (card Q3) — nhưng cast nền thì min-form cũng cắt nền (không phân biệt cast vs tín hiệu); cần đo green cast TRÊN nền (median G−max(R,B) vùng sky) trước khi quyết định.

### 2.2 `m=max(R,B)` với nền thiên về đỏ/lam

Nền thiên vị (vignetting đỏ, gradient đỏ hoặc lam) làm max(R,B) lớn hơn G ⇒ SCNR ít cắt (vô hại) nhưng cũng không sửa được cast; ngược lại nền thiên về lục (cast xanh lá) bị cắt thẳng về max(R,B) — nếu max(R,B) cũng cao do gradient cũng cắt; vậy hiệu lực phụ thuộc cast tương đối chứ không chuẩn hóa. Kết: **MIN-form là công cụ chống cast lục thuần, không phải chống speckle** — đừng kỳ vọng giảm chroma blobs (R17) vì blob là speckle hai chiều.

### 2.3 Preserve lightness qua LAB có đắt/rủi ro không

R7: round-trip linRGB→XYZ→LAB→XYZ→linRGB mỗi pixel: 2× linrgb_to_xyz + 2× xyz_to_LAB + 1× LAB_to_xyz + 1× xyz_to_linrgb ≈ 6 ma trận/hàm chuyển đổi trên 24.9M px (4K RGB). So với MIN-form 1 so sánh: ~5–8× chi phí; trên GPU CuPy vẫn <10s; trên CPU numpy ~30–60s. Rủi ro: (1) out-of-gamut — code tự đếm và truncate >1 (`scnr.c:143-144, 165-166`) và clamp ~0 (float path `scnr.c:159-161`): màu bão hòa (sao) có thể bị xoay hue ở biên gamut; (2) quantization 16-bit round_to_WORD (`scnr.c:153-155`) sau vòng tròn mất ~1–2 ADU; (3) hue của pixel đã SCNR-an (G giảm) giữ nguyên L nhưng a,b đổi ⇒ mắt nhìn thấy "lightness preserve" nhưng không bảo toàn màu cảm nhận ở vùng bão hòa. **Kết luận: preserve lightness KHÔNG đáng làm default** (chi phí ~8×, lợi ích không đo được qua chroma_sigma); để optional, không gate.

---

## 3. Failure modes — unclip (Q4)

### 3.1 Áp cho sao không saturated

`reprofile_saturated_stars` chỉ xử lý `has_saturated` (`synthstar.c:760`); sao không bão hòa không đụng → an toàn *nếu* reset `has_saturated` đúng. Rủi ro phụ: `has_saturated` được detect **theo từng channel** (`synthstar.c:730-743`): sao sáng 1 channel (sao cam: R bão hòa, G/B chưa) bị thay core chỉ riêng channel đó → core synthetic Gaussian (lum−bg) của R vs core phẳng-clip của G/B ⇒ **lệch màu trung tâm** (đỏ không cân bằng) tại join. Đây là failure mode tạo "sao đổi màu" mới đúng dạng Q2 muốn xóa. **Severity: HIGH** cho sao 1-channel saturated (phổ biến ở sao đỏ sáng).

### 3.2 Ring artifact quanh đĩa sao

- Công thức (R8): tại biên (orig→sat), addition → synth−sat; nếu Gaussian synthetic tại bán kính đó > sat (peak lum−bg > sat) ⇒ overshoot dương quanh đĩa → gờ/ring.
- **Phát hiện code quan trọng:** median-blur join (R9) được tính vào `resbuf` nhưng KHÔNG BAO GIỜ copy-back (R10) — loop `for(psfx=size*2/3; psfx<size*2/3; …)` có init==bound ⇒ 0 iteration. ⇒ **join smoothing là dead code trong Siril**: rìa sắc vẫn còn nguyên, chỉ "bề ngoài" được làm mượt trên buffer không dùng. Port sang AstroStack KHÔNG nên copy bug này; ngược lại, nếu chỉ "port đúng source" sẽ giữ ring artifact.
- Ước lượng kích thước: size=5·FWHM (cap 1024); Gaussian peak= lum−bg; nếu lum−bg > sat (thường đúng với sao bão hòa sâu) thì bán kính overshoot ≈ nơi Gaussian=sat. Với FWHM 4px, sat tương đương 80% peak → bán kính đó ≈ 0.45·FWHM ≈ 2px ⇒ vòng gờ 1–2px quanh đĩa, cường độ đến (lum−bg−sat)·tỷ lệ blend — đo được bằng residual profile.

### 3.3 Thay đổi flux tổng

R11: nếu bất kỳ pixel synthetic > 1 sau khi đổi thì **toàn ảnh bị chia cho bufmax**: mọi pixel (kể cả nền, nebula, sao khác) giảm cùng tỷ lệ 1/bufmax. Hệ quả:
- Flux tuyệt đối thay đổi tới (bufmax−1)/bufmax; với sao bão hòa sâu (A lớn) bufmax có thể 1.5–3 ⇒ master mờ đi 30–70% ⇒ canary flux (R21) và stars_5sig (R20) giảm mạnh — **đây là lý do bắt buộc kiểm chứng injection-recovery** để phân biệt "phục hồi profile" vs "dim toàn cục".
- Nếu master đã qua star-recovery với amplitude cap 3× patch peak (R16), bão hòa có thể đã được thay bởi synthetic compact ⇒ unclip trên master này fit lại trên sao synthetic (chúng trông như sao) ⇒ double-modeling.
- **Severity: HIGH** nếu không stabilize; cần so sánh pre/post với cùng chuẩn flux (injection-recovery 8/16/32 ADU như R25).

---

## 4. Thiết kế A/B F50 (Q1–Q4)

### 4.1 Nguyên tắc chung
- **KHÔNG re-stack lại mọi arm**: Q1 chỉ cần re-run *star-recovery* trên cùng master S4 + cùng `frames50`; Q2/Q3 chạy trên output cố định `w50_S5_plus_recovery.fits` (đã tồn tại, R23); Q4 dùng M45 stack riêng. Tiết kiệm ~15–26 phút/arm so với full pipeline.
- Các arm phải dùng **cùng input hash** (frames50 staged: `reports/acceptance_825/frames50`), cùng seed, cùng máy, cùng `--device cuda`; chạy tuần tự, **không song song GPU** (xung đột VRAM đã ghi nhận — `RISK_AUDIT_FIRST_STEP.md:50`; policy hiện tại: test suite và GPU runs không đồng thời).
- Interleave ABBA để triệt batch effect (thermal/OS drift).

### 4.2 Dữ liệu
| Arm | Dataset | Lý do |
|---|---|---|
| Q1 | `frames50` (NGC7293 50f 2160×3840) + master `w50_S4_optwmean.fits` | F50 thật; recovery re-run |
| Q2 | master `w50_S5_plus_recovery.fits` + synthetic injected stars (tests/synth/frames.py `recovery_truth` / `write_recovery_lights`) | F50 thật cho ảnh hưởng toàn cục; synthetic cho truth màu (B−V series) |
| Q3 | master `w50_S5_plus_recovery.fits` + ring–SNR (R19) | đo trực tiếp lên vòng teal Helix |
| Q4 | M45: 5-frame smoke (`test5` theo AGENTS) → 50-frame (loại 38f dawn ramp nếu dùng 221f) | M45 sat 65535 nhiều (BUILD_PLAN §[16]) |

### 4.3 Metric & sensitivity
| Metric | Định nghĩa (nguồn) | Nhạy với | Đơn vị |
|---|---|---|---|
| chroma_blobs | `stepwise_50.py:80-91` (R17) | Q1/Q2 ảnh hưởng toàn cục | count |
| chromatic-suspect | `s5_gaia_crosscheck.py:184-215` (R22) | Q2/Q4 màu sao | count (6/252 hiện tại) |
| canary flux % | `canary_survival.py:89-115` (R21) | Q4 rescale (3.3); Q1 flux | % raw |
| ring SNR | `stepwise_50.py:71-77` (R19) | Q3 cắt OIII; Q4 dim toàn cục | unitless (baseline 0.934–0.937) |
| stars_5sig | `stepwise_50.py:94-99` (R20) | Q4 dim; Q1 | count (baseline 14349) |
| ΔE2000 median/p95 | **mới cần thêm**: đo trên N sao matched (giải tangent-plane như s5_gaia_crosscheck, score 12.2px) giữa master pre/post, trên patch 9×9 quanh sao (core + fringe) | Q2 (hue dịch), Q3 (G giảm) | ΔE units |
| star flux 5σ recovery | injection-recovery (R25): chèn sao biết trước A/FWHM/màu, đo recovered amplitude | Q4 | fraction |

ΔE2000: chưa có hàm trong repo (grep `ciede2000|deltaE|ΔE` không thấy trong src/scripts) → cần thêm tiện ích kiểm tra (dùng `skimage.color.deltaE_ciede2000` trên LAB; giữ fixed patch và mask để paired). Đây là metric bổ sung bắt buộc cho Q2 vì chroma_blobs không đo được hue-shift của sao riêng lẻ.

### 4.4 Arms & PASS/FAIL
| Q | Arm | Metric quyết định | Ngưỡng PASS |
|---|---|---|---|
| Q1 | A: baseline S5 (đã có). B: `blend_mode=hsl_preserve` (H/S lấy từ raw frames — xem §5.1) | chroma_blobs; canary flux; stars_5sig; ΔE2000 p95 | blobs(B) ≤ 1.05×blobs(A) (giữ gate R23); canary trong ±0.5%; p95 ΔE ≤ baseline+2 |
| Q2 | A: baseline. B: unpurple mod_b=0.4, threshold=0, **starmask từ candidate list recovery** (không re-detect) | chromatic-suspect (R22); ΔE2000 trên subset sao lam; blobs | suspect giảm ≥30% VÀ ΔE2000 median trên sao lam ≤3 (không xoay màu lam); blobs ≤1.05× |
| Q3 | A: baseline. B/C/D: SCNR max-neutral / max-mask amount=0.5 / additive-mask; mỗi mode ± preserve | ring SNR; median G shift trên nền; chroma_sigma | ring SNR thay đổi ≤0.5%; \|median(G′)−median(G)\| trên sky ≤0.1σ (≈6 ADU); không tăng chroma_sigma |
| Q4 | A: baseline M45 master (clip). B: unclip theo Siril chính xác (kể cả R10 bug); C: unclip + fix copy-back (so sánh B vs C để định lượng ring) | canary flux; star flux injection-recovery; ring residual; \|peak−A\| | flux per-star trong ±3% (injection-recovery); residual ring ≤0.3σ; peak sai ≤5%; nếu B vs C khác → ưu tiên C |

### 4.5 Sample size / power
- Q2 (liên tục paired trên sao lam, ΔE): cần n sao để detect δ=0.3ΔE với σ=0.5: n=(Zα/2+Zβ)²σ²/δ² = (1.96+0.84)²·0.25/0.09 ≈ 22. Trường NGC7293 kỳ vọng 12–25 sao lam trong 252 → **F50 đơn lẻ có thể THIẾU power**; nếu thiếu, mở rộng sang cả 825-frame hoặc dùng synthetic injection (chèn 40 sao màu biết trước vào frames50 — tests/synth/frames.py đã có hạ tầng). 
- Q2 (binomial paired, McNemar): detect p_diff=0.20 discordant pairs với n=50: z=(p_diff)/(√(p_diff/n)) = 0.2/√(0.004)=3.16 ⇒ đủ; p_diff=0.1 thì z=1.58 (không đủ) → threshold PASS dựa trên p_diff≥0.2 hoặc n≥80.
- Q3: effect lớn (cắt 1/3 nền) → n nhỏ: 1 master đủ để thấy shift 10 ADU >> 6 ADU threshold.
- Q4: paired t trên 5–20 sao saturated: detect δ=2% flux với σ=3% → n≈(2.8·3/2)²≈18; với 5-frame M45 có ít sao sat → dùng 50-frame M45 để đủ n hoặc dùng fraction-test (rescale toàn cục là 1 số → deterministic, không cần power).

### 4.6 Thứ tự chạy & thời gian (ước lượng từ đo thật)
| Bước | Nội dung | Thời gian |
|---|---|---|
| 0 | Cache Gaia query (s5_gaia_crosscheck gọi TAP trực tiếp — chạy offline trước) | 5–10 phút |
| 1 | Q4: stack M45 (50f, GPU) 1 lần | ~15–30 phút (full 50f ≈ 15–26 phút, R23; S5b 1593s) |
| 2 | Q1: recovery re-run B (1 arm) trên S4 + frames50 | ~3–10 phút |
| 3 | Q2/Q3: áp filter trên master cố định (mỗi config 1 pass) | ≤1 phút/config CPU, <10s GPU |
| 4 | Measurement: stepwise_50/measure, canary, s5_gaia_crosscheck, ΔE | ~2–5 phút/master |
| 5 | Lặp arm chọn lọc (ABBA) để ước lượng noise | +2 lần chạy chính |
| Tổng | ≈ 1.5–2.5 giờ (GPU serial, không song song; không chạy test suite cùng lúc) | |

Số liệu đo thật để calib: S5 full (0 frames) 15 phút (S5 16:02 − S4 15:47, R23); S5b psf_fdr 1593s ≈ 26.6 phút (R23) — psf_fdr không dùng trong A/B (giữ legacy); 150-frame psf_fdr ≈ 40 phút (open item). Mọi arm A/B KHÔNG re-stack nên chi phí GPU gộp nhỏ.

### 4.7 Xung đột GPU
- Chạy tuần tự; kiểm tra `nvidia-smi` trước mỗi run; giữ VRAM < 90% (tile auto 90% target). Không mở GUI/không chạy pytest trong lúc A/B. Nếu chạy vào giờ cao điểm đã có user dùng GPU → dời giờ (ghi vào log run).

---

## 5. Rủi ro thí nghiệm & phương án

| Rủi ro | Ảnh hưởng | Phương án |
|---|---|---|
| Metric không đủ nhạy (chroma_blobs là count toàn khung, không tách theo sao) | Q2 có thể "PASS" dù sao lam bị xoay | Bổ sung ΔE2000 paired per-star + subset sao lam (synthetic injection có màu biết trước) |
| Batch effect (frames50 staged nhưng thermal/OS drift) | sai lệch nhỏ giữa arm | interleave ABBA; lặp baseline 2 lần; hash input; cùng máy |
| Determinism: `s5_gaia_crosscheck.py` gọi Gaia TAP (network) | kết quả phụ thuộc network | cache trước offline (photometric_calib cache); nếu lỗi → dùng Gaia cache file |
| S5 baseline đã có `w50_S5_plus_recovery.fits` có thể khác bản "legacy" hiện tại nếu code đổi | so sánh không cùng gốc | tái tạo baseline 1 lần trong phiên A/B (cùng code commit) — thêm ~15 phút |
| Synthetic injection không đại diện cho starmask fringe thật | Q2 (c) đo thiếu | chạy thêm 1 arm threshold=0.5 trên F50 thật để đo % ảnh bị mask phủ (chỉ cần mask, không cần filter) |
| Rescale toàn cục (R11) làm che giấu effect | Q4 | luôn đo flux ratio pre/post trên cùng aperture và báo cả bufmax; dùng injection-recovery làm chuẩn |

---

## 6. Kết luận tích hợp (thứ tự ưu tiên)

1. **Unclip (Q4) — tích hợp SỚM NHẤT, có điều kiện**: cần (a) giữ nguyên median-blur **working** (sửa loop copy-back R10 — không copy bug Siril), (b) xử lý rescale bằng cách rescale **only affected channels/stars** hoặc báo bufmax trong header, (c) chỉ áp cho star có `has_saturated` ở ≥2 channel (tránh lệch màu 1-channel), (d) injection-recovery gate (flux ±3%, peak ±5%) trước khi default. Đây là fix trực tiếp "M45 sat 65535".
2. **Unpurple (Q2) — KHÔNG default; chỉ opt-in có starmask candidate-list và threshold=0**: hue band hiện tại ăn nhầm sao lam (1.1). Nếu tích hợp: (a) thêm check saturation (s > ngưỡng) để tránh nền, (b) dùng candidate list recovery làm starmask (không re-detect, tránh R5 scale), (c) gate ΔE trên sao lam. Cần thêm evidence: phân phối hue của sao thật trên F50 (đo nhanh bằng dice hue trên master) trước khi quyết định.
3. **SCNR (Q3) — REJECT ở dạng MIN-form full-strength** trên pipeline hiện tại: cắt 1/3 nền nhiễu, ăn vòng teal Helix, không sửa speckle. Chỉ xem xét lại dạng `max-mask` với amount thấp (0.3–0.5) **chỉ áp trên vùng nền lục cast** (mask từ green-cast map) — cần đo green cast F50 trước.
4. **HSL-preserve (Q1) — cần thiết kế lại nguồn H/S**: trong AstroStack master KHÔNG có sao (R14) nên "H/S từ ảnh gốc" (R13) sẽ lấy H/S của nền/nebula tại vị trí sao ⇒ sao recovered bị tô màu nền — phải lấy H/S từ **raw frames** (nơi sao còn sống sót ~13% frame) hoặc từ catalog màu (Gaia BP−RP). Nếu không giải quyết, Q1 có thể TĂNG chroma blobs thay vì giảm. Ưu tiên: chạy A/B Q1 sau khi quyết định nguồn H/S.

**Tóm tắt quyết định đề xuất:** tích hợp unclip (sửa copy-back, gate rescale) trước; unpurple opt-in có kiểm soát; SCNR reject; HSL-preserve chờ thêm evidence về nguồn H/S.

---

*Read-only research (AI3 red-team). Không sửa code, không chạy GPU/tests. Nguồn dẫn theo §0.*
