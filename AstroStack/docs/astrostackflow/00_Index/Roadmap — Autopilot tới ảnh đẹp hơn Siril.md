---
tags: [hub, roadmap]
aliases: [Roadmap Autopilot, Danh sách việc, AP, Việc cần làm]
cap-nhat: 2026-11-16
nguon: [AGENTS.md, "src/astrostack/ai/agent.py", "src/astrostack/integration/pipeline.py", "docs/astrostackflow/50_Lessons/Nợ kỹ thuật và rủi ro.md", "docs/astrostackflow/60_Research/Kế hoạch PCC, WCS và plate solving.md", "reports/research_20261106/49_research_card_fused_probe_gate.md"]
---

# Roadmap — Autopilot tới ảnh đẹp hơn Siril

> [!summary] Một câu
> Đích của app: **một lệnh, không chỉnh gì, ra ảnh đẹp hơn Siril trên cùng dữ liệu**. GUI để làm **sau cùng**. Trang này là **nguồn sự thật duy nhất về thứ tự và trạng thái công việc**; mọi trang khác chỉ được *link* tới ID `AP-nn`, không tự mở danh sách riêng.

## 0. Hợp đồng chống quên, chống trùng (đọc trước khi sửa vault)

| Loại thông tin | Nơi duy nhất được ghi | Tiền tố ID |
|---|---|---|
| **Thứ tự + trạng thái công việc** | trang này, §4 | `AP-nn` |
| Nợ kỹ thuật, bug nền, rủi ro | [[Nợ kỹ thuật và rủi ro]] | `S##` |
| Thuật toán + số đo + quyết định kỹ thuật | `reports/research_*/NN_research_card_*.md` (index: [[Bản đồ báo cáo và research]]) | `card NN` |
| Hành vi code hiện tại (API, file, bẫy) | `20_Modules/*`, `30_Algorithms/*` | — |
| Chuyện đã xảy ra theo thời gian | [[Lịch sử và tiến trình]] + `70_Daily/` | — |
| Việc đã **chốt**, không bàn lại | [[Canon — Đã chốt]] | `F##` |

Quy tắc:

1. **Việc mới → thêm dòng vào §4 ở đây trước**, rồi mới nhắc ở trang khác (chỉ bằng `AP-nn`).
2. Trạng thái công việc **chỉ đổi ở §4**. Trang module/plan không được tự giữ list "còn làm".
3. Cuối mỗi phiên làm việc: cập nhật §6 "đang đứng ở đâu" + `cap-nhat` ở frontmatter.
4. Số đo thuật toán sống ở card, không copy vào nhiều trang (đây là lỗi đã sửa ngày 2026-11-16 khi 6 trang plan cùng giữ backlog).

## 1. "Đạt chỉ tiêu" là gì — thước chưa có, phải làm đầu tiên

Hiện repo **chưa có** định nghĩa đo được của "đẹp hơn Siril". `docs/03_PARITY/SIRIL_PARITY.md` là ma trận *tính năng* (có/không), không phải *chất lượng*. Vì vậy **AP-2** (thước đo) chặn mọi thứ phía sau: không có thước thì autopilot chỉ là "tự động theo cảm giác".

Bộ số đo đề xuất cho mỗi field (cùng dữ liệu, chạy qua Siril CLI `bench_siril/run.ssf`: `link → register -2pass → seqapplyreg → stack rej 3 3 -norm=addscale`):

| # | Số đo | Vì sao | Anti-self-deception bắt buộc |
|---|---|---|---|
| 1 | FWHM trung vị + elongation của sao cô lập | độ nét sau đăng ký | ≥30 px cách nhau, lề 24 px, không bão hòa (core 7×7 < 0.98·ceiling) |
| 2 | Số sao giữ được (peak > sky + 10·MAD) | đăng ký/xếp chồng có phá sao không | đếm **cực đại địa phương**, không đếm sample |
| 3 | SNR trên **đơn vị thời gian tích phân** | so sánh công bằng khi hai bên dùng số frame khác nhau | median ± SE(median) |
| 4 | ΔE của nền trời (R−G, B−G) | sai màu / cast | đo trên tile nền, không đo toàn ảnh |
| 5 | Tồn dư hot/warm sau cosmetic | defect còn sót | cùng mask cho hai bên |
| 6 | Gradient nền sau BGE | phẳng hay loang | một mặt nền chung |
| 7 | Số artifact (vòng ring, vệt, NaN hole) | lỗi hệ thống | NaN là trạng thái, không phải giá trị |
| 8 | **Số thao tác thủ công cần thiết** | đây là điểm bán chính | đếm knob phải chạm để ra ảnh đạt dùng được |

> [!question] Còn thiếu đúng một quyết định của user
> **Trọng số "đẹp"**: khi phải đánh đổi — (a) sao sắc nhất, (b) nền sạch nhất, (c) màu đúng nhất, (d) ít artifact nhất — cái nào ưu tiên? Chưa chốt thì AP-2 xuất **matrix trung tính 8 số**, không ra verdict tổng hợp.

## 2. Hiện trạng (đo ngày 2026-11-16): "não" đang nối sai ống

Autopilot **đã tồn tại** (~900 dòng `src/astrostack/ai/agent.py`) với thiết kế tốt: `auto_config` + `pinned` = user chỉnh control nào thì control đó miễn bị ghi đè (`gui/main_window.py:388`, `cli_advanced.py:425` bật mặc định). Vấn đề là nó điều khiển **đường ống cũ**.

| | Đường **có não** (`cli_advanced stack`, GUI) | Đường **có chất lượng** (`astrostack stack`) |
|---|---|---|
| Vào ảnh | `integration/pipeline.py::process()` — RAM toàn bộ | `fits_stack.stack_fits` — out-of-core tiled |
| Xếp chồng | `stacking/pipeline.py` + `gpu/stacking_gpu.py::StreamingStack` (**tự ghi non-parity** trong AGENTS) | tiled CPU/GPU, fused, drizzle v2 |
| Gate đăng ký (card 48b/49) | ❌ | ✅ enforce |
| `star_integrity` từ chối master không sao (card 47) | ❌ | ✅ |
| Provenance (`REGMETH/REGGATE`, HISTORY, telemetry) | ❌ | ✅ |
| Màu | chỉ star-WB (`pipeline.py:1183`) | PCC **v1** mặc định; v2 phải gõ `--pcc-engine v2` |

Ba lỗi trong chính đường autopilot:

1. **Silent-unaligned** — `integration/pipeline.py:430-435`: `except Exception: logger.warning("... using unaligned frame")` rồi vẫn chồng frame lệch. Đúng lớp lỗi card 48 (median 52.9 px, max 812 px) ngay trong đường tự động ⇒ ghi là **S24**.
2. **Ngưỡng không nguồn** (doctrine #9): `n_lights>=10 → sigma_clip`, `snr<10 → warm=0.5`, `threshold = quality − 1.0·q_std`, và `registration = "star"` **hardcode** (`ai/agent.py:464-491`) ⇒ "AUTO" registration chưa thực sự tự quyết. Chưa A/B cái nào.
3. **Não không chạm PCC**: màu chuẩn (v2, 10–25% K / scatter tới 2.9×, card 45–47) phải gõ tay ⇒ trái mục tiêu.

## 3. Ánh xạ ID cũ → AP (không bỏ sót gì)

| ID cũ (trang đang ghi) | Về |
|---|---|
| `P1.4` (plan PCC) | **AP-5** |
| `N-47a` estimator A/B | **AP-7** |
| `N-47b` white reference thành output, `N-47c` guardrail Δσ | **AP-5** (chính sách auto) + **AP-8** (self-check) |
| `N-47d` auto-select engine PCC | **AP-5** |
| `N-47e` `PROFILES_DIR` / key `RED/GREEN/BLUE` | **AP-11** |
| `N-47f` re-run Siril trên master sạch | **AP-2** / **AP-10** |
| `N-47g` golden test anti-(0,0) | ✅ xong (card 48b `eff2481`, 49 `6dd107b`) |
| `N-47h` autopilot one-command | **AP-9** |
| `N-47i` GUI / giảm knob | **AP-14** (deferred) |
| `N-48b` gate fused | ✅ xong (card 49) |
| `N-48c` auto registration model | **AP-6** |
| `N-48e` A/B registration mạnh hơn (FWHM/retention) | **AP-7** |
| `N-49a` fused acceptance ≥16 frame | **AP-12** |
| `N-50` định nghĩa + đo chỉ tiêu | **AP-2** |
| `S21` registration zero-lag | ✅ đóng ở cả 3 route (card 48/48b/49) |
| `S22` `star_integrity` NaN border | ✅ đóng (`2525e7d`) |
| `S23` `staged_upload` giết device twin | ✅ code xong (`4ae3058`); bằng chứng GPU → **AP-12** |
| (mới) silent-unaligned trong pipeline | **S24** → **AP-1** |
| A / B / C / D trong hội thoại 11-16 | AP-1 / AP-3+AP-4 / AP-5+6+7 / AP-2 |

## 4. Danh sách việc (nguồn sự thật duy nhất)

Trạng thái: ✅ xong · 🔵 mở (làm được ngay) · ⚪ chờ (có phụ thuộc) · 🔒 deferred.

| ID | Việc | Loại | Phụ thuộc | Xong khi | Trạng thái |
|---|---|---|---|---|---|
| **AP-1** | Bỏ silent-unaligned: `register_image_list` đi qua `registration/support.py` (override/cull/raise), không `except` nuốt lỗi | bug | — | test synthetic: frame lệch 60 px **không** vào stack; S24 đóng | 🔵 |
| **AP-2** | Harness head-to-head Siril, 8 số đo §1, ≥3 field thật, xuất JSON + lệnh tái lập | đo | — | mỗi field có matrix số; không cần verdict tổng hợp | 🔵 |
| **AP-3** | **Card 50**: thiết kế "one brain, one pipe" — interface policy layer, file map, test plan, perf budget, quy tắc `pinned` | card | AP-2 (để có gate) | card được duyệt, không có code trước đó | ⚪ |
| **AP-4** | Não điều khiển `fits_stack` (tiled/fused/drizzle v2 + gate 48b/49 + telemetry); `stack_image_arrays` chỉ còn cho preview RAM | code | AP-3 | `astrostack process` ra master **trùng khớp** `astrostack stack --engine tiled` (parity test, median \|Δ\| = 0) | ⚪ |
| **AP-5** | Auto-PCC: policy chọn v2 (khi `star_integrity.ok` + `assess_catalog_readiness` đạt) else v1, ghi `PCCFALLBACK=<reason>`; white reference cũng tự chọn | code | AP-4 | test headless ghim từng reason; **không** có selector mới | ⚪ |
| **AP-6** | Auto registration model: `unreliable` vượt ngưỡng → tự pre-pass star model, stamp `REGMODEL=AUTO→star` | code | AP-4 | Helix 825 stride 25: tự đổi model, giữ ≥95% sao, không raise đột ngột | ⚪ |
| **AP-7** | Nguồn hoá ngưỡng agent + estimator A/B: thay 4 hằng số chưa nguồn bằng số đo; bỏ hardcode `registration="star"` | đo+code | AP-2 | mỗi ngưỡng có comment nguồn + A/B trong card; gate scatter giảm ≥1.5×, \|ΔK\| ≤5% | ⚪ |
| **AP-8** | Self-check cuối chuỗi: không cho xuất ảnh hỏng (star_integrity, FWHM, bão hòa, ΔE nền, NaN) | code | AP-4 | vector master-starless bị chặn + in lý do | ⚪ |
| **AP-9** | **One-command** `astrostack process <dir> -o out.fits` = AP-4…AP-8 + báo cáo "đã chọn X vì Y" | code | AP-4,5,6,8 | 3 field, 0 tham số, ảnh đạt AP-2 gate | ⚪ |
| **AP-10** | Inventory stale master (`NGC7293_master{,_v2,_v3}`) + số head-to-head mới thay số đã rút | dữ liệu | AP-2 | page [[Dữ liệu thật và quy trình kiểm chứng]] cập nhật | 🔵 |
| **AP-11** | Vệ sinh API: `PROFILES_DIR`/`ASTROSTACK_SENSOR_PROFILES` thành hợp đồng; `load_sensor_profile` key `RED/GREEN/BLUE` | code | — | test resolve short-name; không còn "bench phải dẫn đường dẫn đầy đủ" | 🔵 |
| **AP-12** | Vỡ nợ GPU: fused acceptance ≥16 frame (card 49 §9) + `test_fused_warp_parity.py` khi GPU thật rảnh | đo | GPU rảnh | số sạch trong card 49 §12; S23 đóng bằng bằng chứng GPU | 🔒 (doctrine #10) |
| **AP-13** | Reconcile `reports/beauty_20261111/08_CANON.md` + `docs/09_HANDOFF.md` với F41–F47, card 40–49 | vault | — | canon không còn mâu thuẫn trang nào | 🔵 |
| **AP-14** | **Giai đoạn GUI**: nối GUI vào AP-9, 30 widget xuống *advanced/collapsible*, mặc định ẩn | GUI | AP-9 + AP-2 đạt | user không phải chạm knob nào mà vẫn ra ảnh đạt | 🔒 (user: GUI làm sau) |
| **AP-15** | P2 detector chung (`DetectedSource` + adapters cho quality/registration/detection) | code | — | một detector, ba nơi dùng, parity chứng minh | 🔵 (tuỳ chọn) |

## 5. Ba đợt, theo thứ tự

1. **Đợt 1 — trung thực trước đã** (không đụng kiến trúc): **AP-1** (bug đang phá ảnh), **AP-2** (cái thước), **AP-10/AP-11** (dọn số & API để đo đúng).
2. **Đợt 2 — một đường ống duy nhất**: **AP-3** (card) → **AP-4** → **AP-5/AP-6/AP-8** → **AP-7**. Đây là lúc "autopilot" thật sự tồn tại trên engine tốt.
3. **Đợt 3 — đóng gói**: **AP-9** one-command, rồi **AP-14** GUI, **AP-12** GPU fast path, **AP-13/AP-15** dọn dẹp.

## 6. Đang đứng ở đâu (cập nhật 2026-11-16, cuối phiên 5)

- Đã đóng hôm nay: **S21** (gate registration cả 3 route — card 48/48b/49), **S22** (`star_integrity` NaN), **S23** (`staged_upload` device twin). Suite **1625 passed / 23 skipped / 0 failed**.
- Việc **kế tiếp được chọn sẵn**: **AP-1** (nhỏ, là bug), rồi **AP-2** (mở card 50 = thước đo chỉ tiêu).
- Ràng buộc đang áp dụng: CPU trước — GPU sau (doctrine #10) ⇒ AP-12 🔒; GUI sau cùng (user directive) ⇒ AP-14 🔒.

## 7. Liên kết

[[AstroStack Brain]] · [[Nợ kỹ thuật và rủi ro]] · [[Lịch sử và tiến trình]] · [[Kế hoạch PCC, WCS và plate solving]] · [[Chiến lược vượt Siril]] · [[Kiểm kê thuật toán và kế hoạch vượt Siril]] · [[Bản đồ báo cáo và research]] · [[registration]] · [[celestial]]

> [!question]- Tự kiểm tra
> 1. Vì sao *không* cần viết autopilot từ đầu, và việc AP-1 sửa chỗ nào (file:line)?
> 2. "Đạt chỉ tiêu" hiện chưa có gì trong §1, và vì sao AP-2 chặn AP-7?
> 3. Một việc mới phát sinh giữa phiên phải được ghi ở đâu, và vì sao không được ghi vào trang module?
