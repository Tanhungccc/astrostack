# 48 — Silent bugs: code mới 2026-11-06/07 + historical patterns tái phát trong cards 44-46

- Ngày: 2026-11-07 · Agent: S2 (red-team) · Status: DONE — research only, 0 dòng src sửa
- Scope (a): uncommitted working tree (diff vs `421360d`): `preview.py` +245, `main_window.py` +144,
  `stretch.py` +26, `post_worker.py` +8, `tests/test_preview.py` +206; plus `quality/tilt.py`,
  `fits_stack.py` weight path (đọc-only — fits_stack đang có edits concurrent).
- Scope (b): cards 44/45/46 + INDEX vs history specs (BUG_INVESTIGATION_2026-11-02,
  AUDIT_DATAFLOW/FALLBACK/WIRING, MICRO_COMPARE, 12_TEST_PLAN, STAR_RECOVERY_TEMPORAL_GATES, R2).
- Method: đọc line-by-line + probe số liệu `py -3.13` (script ngoài repo,
  `C:\Users\LENOVO\AppData\Local\Temp\s2probe\probe_asif.py`) — mọi finding P1/P2 dưới đây đều
  probe-verified hoặc trace trọn call-path. Suite `tests/test_preview.py` 19/19 PASS,
  `tests/ -k postprocess` 13/13 PASS → **toàn bộ bug dưới nằm ngoài lưới test**
  (bài học BUG_INVESTIGATION §1 lặp lại: "test đều xanh trong khi bug P1 tồn tại").

---

## PHẦN A — Silent bug thật trong code mới

### A1 · P1 · SILENT · Float/normalized FITS trong [0,1) → cả 3 mode mới render ĐEN TUYỀN
- **Cơ chế:** `render_display_asif` cast thẳng `src16 = np.clip(source,0,65535).astype(np.uint16)`
  (`preview.py:307`) mà không chuẩn hoá domain — mọi giá trị float < 1.0 (FITS normalized
  interchange, format trao đổi phổ biến nhất giữa các tool astro) → 0. Nhánh auto còn tệ: heuristic
  ×16 (`preview.py:335`, `med_est<4096`) chỉ scale domain **stats**, còn LUT input vẫn `src16*16 ≤ 16`
  → rơi vùng đen LUT; `asif_auto_params` thấy histogram gần rỗng (bin 0 bị exclude) → trả default
  `(0, 0.25, 1.0)`.
- **Trigger:** mở bất kỳ FITS float [0,1) với stretch mới **"auto" (DEFAULT mới)** / native / manual.
- **Probe (P1):** `max=0, mean=0.000` cho cả 3 mode; cùng file qua path legacy (ghs/linear) hiển thị bình thường.
- **Fix 1 dòng:** trước cast uint16, nếu `dtype` float và `finite.max() < 1.0` → scale
  `65535/finite.max()` (hoặc tái dùng percentile window của path legacy).

### A2 · P1 · SILENT · Path postprocess/CLAHE rơi ngược về legacy — 3 mode mới + mono/AWB/manual chết
- **Cơ chế:** `preview_postprocessed` (`post_worker.py:39-53`) build `base_kwargs` đủ (mono/awb/manual)
  nhưng call render thứ hai `render_display_uint8(bg_preview, stretch=stretch, ...)` (`post_worker.py:79-89`)
  — hàm này **không nhận** mono/awb/manual và không biết "auto"/"native"/"manual": rơi vào nhánh
  linear percentile 5/99.5 (`preview.py:553-564`).
- **Trigger:** bật Background-preview hoặc CLAHE ( bất kỳ `postprocess`/`clahe` dict) trong khi
  stretch="auto" — tức là **ngay cấu hình mặc định mới**. Ảnh đổi tính hiển thị hoàn toàn im lặng;
  checkbox Mono/Auto-WB + 2 slider manual thành no-op.
- **Chiều ngược của cùng lỗ hổng routing:** khi stretch ∈ {auto,native,manual}, nhánh asif
  (`preview.py:862-870`) **bỏ qua** q / GHS D / black slider / SCNR / starless — GUI vẫn hiện và
  enable các knob này (`main_window.py:1186-1298`) → "dead controls shipped as working"
  (đúng chủ đề (b) của BUG_INVESTIGATION §2-D, pattern F1/O10 cũ).
- **Fix:** route asif modes qua `render_display_asif(bg_preview, ...)` trong post_worker; `_render`
  disable/hide knob không áp dụng theo mode (như scnr_slider với palette).

### A3 · P1 · SILENT · AWB phá palette-mapped FITS — palette guard bị bypass trên path mặc định
- **Cơ chế:** `_load_fits_preview` set `scnr_amount=0; calibrate_color=False` khi `fits_palette(path)`
  (`preview.py:850-857`) nhưng nhánh asif (`preview.py:862-870`) **không dùng** 2 biến này — truyền
  `awb` nguyên trạng (DEFAULT True). `render_display_asif` gray-world rescale R/B theo channel means
  (`preview.py:283-295`) — chính class biến đổi màu mà palette guard tồn tại để chặn
  ("must never be colour-corrected"). GUI còn tự mâu thuẫn: `_render` disable SCNR slider kèm tooltip
  "colour correction would destroy the channel mapping" (`main_window.py:1494-1502`) trong khi AWB —
  biến đổi màu mạnh hơn — vẫn bật.
- **Trigger:** mở FITS SHO/HOO/FORAXX với default (auto + AWB). Palette bị un-map trên màn hình, không cảnh báo.
- **Fix:** `_load_fits_preview`: `awb = awb and not palette` (hoặc force `awb=False` khi palette) + disable `awb_check` như scnr_slider.

### A4 · P2 · SILENT · Mean AWB không mask non-finite → 1 pixel NaN Zero hóa R/B cả khung
- **Cơ chế:** `means = planes.reshape(-1,3).mean(axis=0)` (`preview.py:287`) không có finite mask.
  1 pixel NaN → gain NaN cho cả plane R và B → `clip(NaN)`→NaN → cast uint16 → 0 (toàn plane), G
  sống nhưng lum toàn NaN → auto params rơi default → ảnh gần đen.
- **Probe (P3):** 1 NaN pixel: max 76→15, mean 49.6→9.4 (R/B = 0 trên màn hình). Path legacy xử lý
  NaN cẩn thận (`np.where(isfinite...)`) — path mới không.
- **Fix:** `means` tính trên pixel finite (`nanmean`/mask); nếu 1 trong 3 mean non-finite → skip AWB + log.

### A5 · P3 · SILENT · `midtones=1` → LUT all-zero (frame bão hòa render đen thay vì trắng)
- **Cơ chế:** median 65535 + MAD lớn → black=0 → t=1 → `asif_midtones(1)=1` → mẫu số MTF triệt tiêu
  được guard 1e-12 → mọi entry LUT = 0 (`preview.py:242-245`).
- **Probe (P5):** frame median-65535 MAD-lớn → `LUT max=0`.
- **Fix:** clamp midtones về [0.02, 0.98] trong `asif_midtones` (Siril clamp tương tự).

### A6 · P2 · SILENT (perf/intent) · Cache linear-meta "per-FILE" bị bypass trên mọi knob tick
- **Cơ chế:** mọi knob (kể cả cfa_combo, stretch, mono, awb, manual spins) → `_stretch_changed` →
  timer 180ms → `_debounced_render` → **`show_fits`** (`main_window.py:1569-1571`) →
  `_load_linear_meta()` → full FITS reload + `channel_stats` (mean/std/min/max toàn mảng).
  Docstring `main_window.py:1456` tuyên bố "One reload per FILE, not per render" — nhưng path
  chính re-enter `show_fits` mỗi tick; cache chỉ còn dùng cho `refresh_post_view`. Chi phí mỗi tick
  còn **nặng hơn** fallback cũ (cộng mean/std 3 kênh).
- **Fix:** key cache trên `(path, cfa_override)` — chỉ recompute khi key đổi; `_debounced_render`
  gọi `_render()` trực tiếp thay vì `show_fits`.

### A7 · P3 · Docstring-parity sai: "median → screen 0.15" chỉ đúng khi black=0
- **Cơ chế:** `asif_auto_params` giải m từ `t = med_n − black` (`preview.py:225`) nhưng LUT feed
  MTF với `xp=(x−black)/(white−black)` (`preview.py:241-244`) → screen median thật =
  MTF(t/(1−black)) > 0.15 khi black>0. Probe (P8): median 1300 → screen 51/255 = 0.20 (claim 38/255).
  Doctrine §6: docstring là parity contract — hoặc sửa công thức solve (nếu REA xác nhận ASIF giải
  trên xp chuẩn hoá), hoặc sửa docstring. Kèm: `asif_auto_params` drop im lặng giá trị ngoài
  [0,65535] khỏi histogram (`np.histogram` range) — caller clip hôm nay, nhưng contract của hàm
  nên tự clip (probe P7: outlier 1e6 bị bỏ, params lệch 0.33→0.35).

### A8 · P3 · Params `shadows_value/highlights_value` hiện là dead code + fallback im lặng
- `color_preserving_stretch` (`stretch.py:210-211`) — **0 caller** trong src/tests (grep). Pair override
  degenerate (hi≤lo) rơi im lặng sang min/max (probe P9: yêu cầu (−5,−10) → nhận (1001,1999)) — nếu
  ASIF-auto mode sau này feed theo đúng docstring intent, một pair sai sẽ đổi semantics toàn bộ
  normalization mà không lỗi. Fix: validate pair đầu vào (raise) hoặc xoá params tới khi có caller.

### A9 · P3 · tilt.py `_estimate_fwhm` (đã biết SAI) — thêm chế độ chết im lặng: NaN
- `np.std(patch)` không mask NaN (`tilt.py:45-49`) → 1 NaN trong patch → FWHM NaN → `lstsq` NaN →
  dict trả `tilt_angle_deg: nan`, `tilted=False` im lặng (không crash, JSON report chứa NaN).
  Card 45 thay file này — port phải giữ NaN-guard + edge-clip (patch truncated ở mép làm std nhỏ sai).

### A10 · P3 · Weight path: họ silent-except ngoài 1990-1993 (card 44 đã hẹn xoá)
- `fits_stack.py:1986-1987` — FWHM helper fail → `fwhm=0.0` im lặng (trong cùng `_score_frame`);
  `:1990-1993` — toàn frame fail scoring → weight 0 (được AUDIT_FALLBACK #5 document là fallback
  chủ đích, nhưng gộp "không đọc được file" với "frame xấu" — 1 lỗi đọc tạm thời = frame tốt bị
  zero-weight vĩnh viễn, không telemetry per-frame). `:2042-2043` `_telemetry` best-effort — OK có docstring.
  Card 44 §4 đã schedule xoá 1990-1993; yêu cầu thêm: mỗi frame bị 0-weight phải có reason string
  trong telemetry (đúng fallback policy card 44 §10 đã hứa).

### Không-findings (đã probe, loại)
- **Dead-channel + AWB nổ trắng:** KHÔNG xảy ra — R mean 0 → gain lớn nhưng nhân với pixel 0 → vẫn 0 (probe P4).
- **`hi ≤ lo` trong manual window:** có guard `hi = lo+1` (`preview.py:318-319`). OK.
- **LUT index out-of-range:** `src_lut` uint16 → index an toàn vào mảng 65536. OK.
- **Mono+AWB:** awb bị skip đúng khi shape[2]==1 — checkbox no-op trong mono (UX, không sai số).

---

## PHẦN B — Historical conflict patterns → plan items 17-19 + display modes

| # | Pattern (nguồn lịch sử) | Plan item | Verdict | Bằng chứng / điều kiện bắt buộc |
|---|---|---|---|---|
| B1 | **"median-31 bg ăn sạch ring Helix"** — CẤM làm display/combine bg; CHỈ hợp lệ cho star detection khi kernel << vật thể (12_TEST_PLAN:15,51; đo 0.0000 vs 0.0028) | Card 46 — dmedsmooth halfbox=100 làm **detection background** | **⚠ TÁI-PHÁT-MỘT-PHẦN — guarded, 1 test còn thiếu** | Detection-only nằm trong whitelist của test plan; halfbox 100 = 3× kernel bị cấm 31 nhưng **2× window được sanction** (star_detection window 50) — chưa đo. Card có open Q3 + BE-quality gate + optional flag + default legacy (đủ handbrake). **Thiếu:** golden ring-edge detection completeness (inject_recover_ring style) trước khi bật — A/B M45 hiện tại không đo riêng vành ring. Điều kiện: giữ legacy default tới khi test này pass. |
| B2 | **"N2V-on-BE OOD → ăn tín hiệu mờ/NaN"** — LOẠI N2V (12_TEST_PLAN:28) | Card 46 — output dmedsmooth feed vào detection threshold | **KHÔNG-LIÊN-QUAN cơ chế** (median cổ điển, không NN-OOD) **nhưng NaN-contract còn hở** | Card pin NaN-masking cho dsigma estimator (edge case 4) nhưng không nói dmedsmooth output NaN (cell degenerate, border splice) chảy vào threshold chain thế nào. Thêm contract test: dmedsmooth trên frame có cell all-NaN/hệt border → output finite hoặc DetectionError loud. |
| B3 | **"White point cần star-ONLY mask"** (22_validation_standards; v6 display "white=max robust p99.99") | Display modes mới — stretch anchors | **✅ ĐÃ-TRÁNH phần lớn** | ASIF auto: white = absolute full scale (không percentile → không failure star-clip); black = median−2.8σ_MAD (robust với sao). Residual: preview GHS white anchor all-pixel p99.99 (`preview.py:382`, có comment đo) — trường Milky Way dày >0.01% pixel sáng vẫn clip sao; chấp nhận được, **không** hạ thấp hơn 99.99. |
| B4 | **"Hue band ăn nhầm sao lam thật"** — unpurple HIGH severity, yêu cầu starmask + ΔE gate (R2 §1.1, :196) | Display modes mới — **AWB gray-world default ON** | **⚠ TÁI-PHÁT dạng khác — display-only, chấp nhận có điều kiện** | AWB là biến đổi màu global: ép channel means bằng nhau → dịch màu sao thật (trường nhiều sao lam → sao bị reddened) — cùng class failure "biến sao thật thành sao đổi màu". Khác biệt: display-only, REA-faithful ASIFitsView, không đụng FITS, stats/QA đọc linear array riêng (đúng). Điều kiện: (a) AWB không bao giờ được feed vào path QA/annotation color (card 46 annotation hiển thị sẽ thấy màu AWB — ghi chú rõ), (b) giữ A3 fix (palette + AWB). |
| B5 | **"Strict shape priors: top-50 50→14/50"** (08_PROGRESS 2026-11-05; STAR_RECOVERY_TEMPORAL_GATES:12-22) | Card 44 — min_star_sep/crowd guard + weight `n_usable·snr/HFR²`; card 45 — min_stars=21 | **⚠ RỦI-RO-TÁI-PHÁT — handbrake có sẵn, 1 A/B bắt buộc** | Crowd guard mark unusable → `n_usable` giảm → weight bị phạt **cấu trúc** trên field đông sao (đúng hướng ASTAP n/HFD² nhưng "usable gating" là phần thêm mới — phần từng gây 50→14). Card 44 đã pin "min_star_sep = đo" + A/B F50; card 45 gate 21 sao trả empty report (loud, không đoán — tốt). Điều kiện: A/B weight **phải báo riêng delta frame-selection trên F50** (bài học 50→14) trước khi thay exp-weight; saturation exclusion (plateau ≥3px) cũng phải đo n_saturated tỉ lệ trên frames50 — Seestar M45 đã thấy 237px sat/frame. |
| B6 | **"PSF-fdr no benefit — keep legacy canonical"** (commit 9b3557d; INDEX) | Card 46 — simplexy borrow | **✅ PATTERN ĐƯỢC GUARD — nhưng phát sinh wiring risk mới** | Card có A/B completeness/FP injection-recovery + `--detect-mode` default legacy + `DetectionError` loud (không silent revert) — mirror đúng bài học psf_fdr. **Risk mới:** card 46 SỬA `detection/source_extraction.py` — module đang là **orphan** (AUDIT_WIRING O1: zero call-site). Không commit wiring thì sửa vào code chết (theme "tính năng chết ship như đang chạy"); có wiring thì repo có **4th star-detection impl** (D8: quality/star_detection, registration detect_stars, faint_detection psf_fdr) — vi phạm doctrine 7 nếu không có quyết định dedup. Card cần thêm dòng file-map: wiring point + disposition của 3 impl cũ. |
| B7 | **"highpass-clip → (0,0) drift"** — detection trả rác trên frame tối → downstream chết im lặng (12_TEST_PLAN:38 fix) | Card 46 — plim threshold trên frame tối → **0 sao** | **⚠ GAP — cần pin empty-set contract** | Card 46 edge cases có undersampled + NaN nhưng **không có zero-detection**. Từng consumer: card 44 đã xử lý (0 sao → weight 0 + warn); card 45 gate ≥21 → empty; nhưng registration seeding + `plate_solve.py:66-85` — `d.min(axis=0)` trên mảng rỗng **crash ngày hôm nay** nếu detection rỗng; log-odds verify thay median-NN phải giữ explicit empty guard. Điều kiện: card 46 thêm contract "0 detections = result hợp lệ + downstream route loud sang PC rung (PR2 V1 lock)" + test frame tối synth → 0 sao không crash, không chia 0. |
| B8 | **"Threshold 3σ không reject nổi n≤10"** / MAD-đơn-vị trap (BUG_INVESTIGATION A-P3, sigma_rejection double-convert) | Card 46 — plim=8 trên **16-bit domain**, saddle=5σ trên σ̂_smoothed | **✅ ĐÃ-TRÁNH (có ý thức)** | Card edge case 2 pin đúng bài học domain: "12-bit ×16: dsigma phải chạy đúng domain của data — test cả 2 domain"; plim có variant 8-bit/16-bit có nguồn simplexy.h. Giữ nguyên điều kiện này trong golden test. |

### Tóm lược phần B
- **Không finding nào trong cards 44-46 tái-intro nguyên văn một bug lịch sử** — cả 3 card đều
  mang handbrake measure-first + loud-fallback đúng doctrine.
- **3 điểm cần chốt trước khi code** (thêm vào card text, không đổi thuật toán):
  1. Card 46: ring-injection detection test cho dmedsmooth (B1) + empty-detection contract (B7) + wiring/dedup decision cho `detection/` orphan (B6).
  2. Card 44: A/B weight phải báo delta frame-selection F50 (B5); n_saturated đo trước.
  3. Card 46: NaN contract cho dmedsmooth output (B2).

---

## Phụ lục — Probe evidence (script `C:\Users\LENOVO\AppData\Local\Temp\s2probe\probe_asif.py`, `py -3.13 -I`)

| Probe | Kết quả |
|---|---|
| P1 float [0,1) × 3 modes | max=0 mọi mode — A1 xác nhận |
| P3 1 pixel NaN + AWB | max 76→15, R/B plane = 0 — A4 xác nhận |
| P4 dead-R + AWB | R screen max=0 (nhân với 0 giữ 0) — KHÔNG bug |
| P5 median 65535 + MAD lớn | LUT max=0 — A5 xác nhận |
| P7 outlier >65535 | bị drop khỏi histogram (0.327→0.348 khi bỏ outlier) — A7b |
| P8 median→screen | 51/255 = 0.20 ≠ 0.15 khi black=0.294 — A7a |
| P9 override (−5,−10) | fallback im lặng min/max (1001,1999) — A8 |
