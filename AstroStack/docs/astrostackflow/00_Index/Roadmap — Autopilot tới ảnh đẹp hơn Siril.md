---
tags: [hub, roadmap]
aliases: [Roadmap Autopilot, Danh sách việc, AP, Việc cần làm]
cap-nhat: 2026-11-16
nguon: [AGENTS.md, "src/astrostack/ai/agent.py", "src/astrostack/integration/pipeline.py", "docs/astrostackflow/50_Lessons/Nợ kỹ thuật và rủi ro.md", "docs/astrostackflow/60_Research/Kế hoạch PCC, WCS và plate solving.md", "reports/research_20261106/49_research_card_fused_probe_gate.md"]
---

# Roadmap — Autopilot tới ảnh đẹp hơn Siril

> [!note] Từ vựng & phương pháp: xem **[[Phương pháp của dự án]]** (5 bước Nghiên cứu → Đo → Nối → Chốt → Nhanh, và bảng tên chính thức: pipeline / stage / policy / gate / harness / card). Trang này chỉ giữ **danh sách việc + thứ tự + trạng thái**.

> [!summary] Một câu
> Đích của app: **một lệnh, không chỉnh gì, ra ảnh đẹp hơn Siril trên cùng dữ liệu**. GUI để làm **sau cùng**. Trang này là **nguồn sự thật duy nhất về thứ tự và trạng thái công việc**; mọi trang khác chỉ được *link* tới ID `AP-nn`, không tự mở danh sách riêng.

## 0. Hợp đồng chống quên, chống trùng (đọc trước khi sửa vault)

| Loại thông tin | Nơi duy nhất được ghi | Tiền tố ID |
|---|---|---|
| **Thứ tự + trạng thái công việc** | trang này, §4 | `AP-nn` |
| **Phương pháp + từ vựng chính thức** (tầng dòng chảy = **Chronos**, method = **Tuyển chọn theo đo lường**) | [[Phương pháp của dự án]] | `Đ1–Đ4`, `F51` |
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

1. ~~**Không có star-support veto trong đường autopilot**~~ → **đã sửa (AP-1, `c08164f`)**. Đường autopilot giờ từ chối frame mà shift phase-correlation không nối được sao, và ghi `reg_support`/`reg_state` vào báo cáo per-frame. Nghiệm thu thật (4 frame Helix LP, baseline +68/+108/+335 s, `--reg-method dft` để ép đúng rung dễ sập): **gate off → 4 frame, peak/sky 1.18, 0 đỉnh sao (NO STELLAR SIGNAL)** ↔ **gate on → 1 frame, peak/sky 13.76, 64 đỉnh**; star rung không đổi (4 frame, 7.07). Helper chết `register_image_list` (pattern nuốt lỗi) đã xoá. Ghi chú: veto chỉ áp cho **rung PC**; star rung giữ consensus gate riêng (inliers/residual) ⇒ repair shift tự động vẫn còn ở **AP-4**.
2. **Ngưỡng không nguồn** (doctrine #9): `n_lights>=10 → sigma_clip`, `snr<10 → warm=0.5`, `threshold = quality − 1.0·q_std`, và `registration = "star"` **hardcode** (`ai/agent.py:464-491`) ⇒ "AUTO" registration chưa thực sự tự quyết. Chưa A/B cái nào.
3. **Não không chạm PCC**: màu chuẩn (v2, 10–25% K / scatter tới 2.9×, card 45–47) phải gõ tay ⇒ trái mục tiêu.

### 2.5 Bản đồ **mọi phương pháp đã gom** → đường đi thực tế

Cột quyết định: một thuật toán chỉ có giá trị khi nó nằm trên **con đường mà lệnh tự động chạy**. ✅ = dùng được ngay · 🟡 = có trong lib nhưng phải gõ cờ / chưa validation · ❌ = không tới được.

| # | Phương pháp (code) | Lib | Đường chất lượng `astrostack stack` → `fits_stack` | Đường autopilot `agent` → `integration/pipeline` | Bằng chứng thật | Chặn ở |
|---|---|---|---|---|---|---|
| 1 | Cosmetic hot/warm pre-debayer σ=8 (`cosmetic.py`) | ✅ | ✅ `--warm-fraction` | ✅ não tự đặt (`agent.py:486-491`) | parity CPU/GPU + golden tests | ngưỡng chưa có nguồn → **AP-7** |
| 2 | Master bias/dark/flat + double-subtraction guard (`calibration.py`, `pipeline.py:563,641`) | ✅ | ✅ | ✅ | F-canon | — |
| 3 | **Chuẩn hoá IKSS** (parity Siril `-norm=addscale`) (`algorithms/statistics.py`) | ✅ | ✅ `--normalize` | ❌ **không có** (0 tham chiếu trong `integration/`) | gap 2.9 ADU đã đo (card 39 §12) | **AP-4** |
| 4 | Tự loại frame ramp/hỏng (`quality/auto_exclusion.py`, policy `ramp-v1`) | ✅ | ✅ mặc định, có telemetry | ❌ (RAM chỉ dùng `quality_threshold`) | measured | **AP-4** |
| 5 | Star-triangle registration + 2θ + ratio gate (`registration/`) | ✅ | ✅ (model star) | ✅ `register_images("star"→auto)` | card 41/43, F41/F42 | — |
| 6 | **Star-support gate** chống `(0,0)` (card 48/48b/49, `registration/support.py`) | ✅ | ✅ enforce trên cả 3 route **translation** | 🟡 **veto cho rung PC** (AP-1: từ chối frame, chưa repair, chưa `REGGATE`); ⚠️ **trơ khi `registration_model=star`** — đo 2026-11-16: `REG_GATE=on\|off\|warn` ra master **giống hệt từng bit** (gate chỉ trọng tài estimate translation), nên fit sao yếu (quality 0,19) chỉ còn che bởi plausibility check ở `registration/pipeline.py:624-636` | 139 + 77 cặp; A/B autopilot 1.18/0 đỉnh → 13.76/64 đỉnh | AP-4 |
| 7 | Homography / distortion (core+Numba+CUDA, 0.3a–c) | ✅ | 🟡 end-to-end WCS→pixel mở (P1.1/1.2) | ❌ | validation field còn thiếu | plan P3 |
| 8 | WCS bootstrap + plate solve + Gaia provider/readiness (`celestial/`) | ✅ | ✅ | 🟡 não có bật `catalog_assisted_registration` nhưng opt-in | card 44/45/46 | **AP-5** |
| 9 | **9 kiểu combine** (`--combine`: hybrid, winsorized-sigma, opt_wmean, linear-fit, weighted_sigma_clip…) | ✅ | ✅ | ❌ não chỉ chọn được **4/9** (`average/median/sigma_clip/weighted` — `agent.py:668-673`) | parity engine-tracked | **AP-4 + AP-7** |
| 10 | Tiled out-of-core + fused frame-major GPU (`fits_stack`, `fused_gpu.py`) | ✅ | ✅ `--engine auto` | ❌ (RAM: `StreamingStack` tự khai non-parity) | card 39; A/B 49 | **AP-4** |
| 11 | **Drizzle v2** cấu trúc-bất-biến (coverage/CFA/kappa-sigma/flux-conserving, 3-layer RGB, `--drizzle-engine v2`) | ✅ | ✅ | ❌ **autopilot dùng drizzle v1** (`stacking/pipeline.py:23` → `stacking/drizzle.py`) | acceptance 825 frame; bất biến có test | **AP-4** |
| 12 | CFA-split super-pixel narrowband + palette SHO/HOO (`--cfa-split`) | ✅ | ✅ | ✅ não tự nhận narrowband | canon F | — |
| 13 | BGE local-median + DBE/RBF (`postprocess`) | ✅ | ✅ | ✅ trong `auto_finish` | canon/progress | — |
| 14 | SCNR + chroma flatten + denoise **N2V ONNX** tự động (`ai/n2v.py`, `finish_denoiser="auto"`) | ✅ | 🟡 qua post-process | ✅ `auto_finish` | N2V luma-only (Ha rim 24→−2 ADU) | — |
| 15 | Star white-balance (`color_calib.color_calibrate`) | ✅ | ✅ | 🟡 **mặc định TẮT** (`pipeline.py:124 color_calibrate=False`) | canon | **AP-5** |
| 16 | **PCC v1** Gaia photometric colour (`photometric_calib`) | ✅ | ✅ `color-calibrate` | ❌ | card 40–42 | **AP-5** |
| 17 | **PCC v2** (PSF flux + synphot + preflight, 10–25% K, scatter tới 2.9×) (`calib/pcc_v2.py`) | ✅ | 🟡 phải gõ `--pcc-engine v2` (default **v1**) | ❌ | card 44–47 | **AP-5** |
| 18 | SPCC + sensor profile (`cmd_spcc`, `synphot`) | ✅ | ✅ | ❌ | card 44 | **AP-5 / AP-11** |
| 19 | White reference **tự chọn** (`teff:6500` ↔ galaxy SED, swing 18% K_R) | ❌ hardcode | ❌ | ❌ | đo card 47 | **AP-5** |
| 20 | RL deconv + TV, MTF pre-check, RL-MRS (`rl_iters`) | ✅ | ✅ có guard | ❌ não không bật (`rl_iters=None`, `agent.py` không set) | canon F | **AP-16** |
| 21 | Stretch GHS/asinh + 16-bit PNG + MTF export (`export.py`) | ✅ | ✅ | ✅ (export jpg trong finish) | F, S14/S18 chốt | — |
| 22 | Guard từ chối master không sao (`calib/star_integrity.py`, card 47) | ✅ | ✅ | ❌ | đo 5 field + S22 | **AP-8** |
| — | BM3D, StarNet star-removal, AI deconv M1/M2, coverage-aware coadd, X-Trans/Malvar/VNG, input RAW/SER | ❌ | ❌ | ❌ | — | **chưa tồn tại** ⇒ không phải việc wiring; muốn làm phải mở card |

Đọc bảng kiểu này: **cột autopilot mới là cột quyết định**. Sau AP-1: **✅ 7 · 🟡 3 · ❌ 12/22** — vẫn thiếu đúng những thứ làm nên chất lượng ảnh: IKSS (3), auto-exclude (4), 5/9 combine (9), fused/tiled (10), **drizzle v2 (11)**, PCC v1/v2/SPCC (16–18), white-ref tự chọn (19), RL (20), star-integrity guard (22) ⇒ AP-4 (nối não vào `fits_stack`) là việc có đòn bẩy lớn nhất; AP-2/AP-3 tồn tại để mở đường cho nó.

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
| `N-48e` A/B registration mạnh hơn (FWHM/retention) | **AP-7b** |
| `N-49a` fused acceptance ≥16 frame | **AP-12** |
| `N-50` định nghĩa + đo chỉ tiêu | **AP-2** |
| `S21` registration zero-lag | ✅ đóng ở cả 3 route (card 48/48b/49) |
| `S22` `star_integrity` NaN border | ✅ đóng (`2525e7d`) |
| `S23` `staged_upload` giết device twin | ✅ code xong (`4ae3058`); bằng chứng GPU → **AP-12** |
| (mới) autopilot thiếu star-support veto + helper chết nuốt lỗi registration | **S24** → **AP-1** |
| A / B / C / D trong hội thoại 11-16 | AP-1 / AP-3+AP-4 / AP-5+6+7 / AP-2 |

## 4. Danh sách việc (nguồn sự thật duy nhất)

Trạng thái: ✅ xong · 🔵 mở (làm được ngay) · ⚪ chờ (có phụ thuộc) · 🔒 deferred.

| ID | Việc | Loại | Phụ thuộc | Xong khi | Trạng thái |
|---|---|---|---|---|---|
| **AP-1** | ~~autopilot **không có star-support veto**~~ + xoá helper chết nuốt lỗi registration | bug | — | frame PC không nối được sao bị **từ chối có lý do**; đo thật peak/sky 1.18/0 đỉnh (off) → 13.76/64 (on) | ✅ **xong `c08164f`** |
| **AP-17** | `auto_finish` **chết đứng** khi ONNX không có CUDA EP: `StackError: onnxruntime session fell back to CPU…` bật *sau khi* đã stack xong ⇒ một lệnh tự động không bao giờ ra ảnh trên máy thiếu onnxruntime-gpu/CUDA_PATH. Cần fallback **có nhãn** (N2V-on-CPU hoặc NL-means + reason trong report) —loud, không im lặng (doctrine #5 cho phép fallback khi nó được đặt tên) | bug | — | `cli_advanced stack` chạy hết chuỗi trên máy CPU-only và in `denoise: <method> (reason=…)` | ✅ **xong (M3b/card 57, 2026-11-17)** — fallback có tên N2V-GPU→N2V-CPU→NL-means (reason in + dập `FINCHAIN`), guard chuỗi không cho cosmetic step giết master, `finish_denoiser="onnx"` vẫn fail lớn khi bị ép |
| **AP-2** | Harness head-to-head Siril + 8 số đo (`qc/beauty_metrics.py`, `scripts/bench_vs_siril_20261116.py`, card 50) | đo | — | 12 golden test + 4 field JSON có lệnh tái lập | ✅ **xong** (số ở §4.1) |
| **AP-18** | ~~truy nguồn `delta_e_sky`~~ **ĐÃ TÌM RA NGUYÊN NHÂN + CHỮA (card 54)**: sensor Seestar có sky **thiếu đỏ 2,1 %** ngay từ frame gốc (R/G=0,97922); `addscale` chỉ kéo được một nửa (→0,992), còn Siril chạy `calibrate -equalize_cfa` — bước **đã có trong engine ta** (`_equalize_cfa_gains`, R50) nhưng **không ai bật**, và plan còn hardcode `False` trong đơn drizzle-v2. Bật qua `recommend_config` ⇒ ΔE **1,243→0,0795** (helix_lp, thắng Siril 4,2×), **1,739→0,2551** (m45, thắng 2,6×); fwhm/n_stars nguyên, snr +1…3 % | đo+code | AP-2 | Đã loại trừ 3 nghi vấn thước: **bất biến tỉ lệ** ✓ (offset giống nhau cho ΔE giống nhau ở 1200 ADU và 0,018), gamma sRGB chỉ phóng độ lớn, không đổi hạng, **NaN viền bị bác** (0 tile >0,1 %) · qua chính cửa autopilot: `EQCFA=True`, ΔE 0,0864 / 0,2550 | 🟡 **2/3 field thắng; phần còn → AP-18b** | **[BUG LEAD 18-11, card 61 §11 + plan §14.21]** Đường **default** của `cli stack` đã áp một cơ chế gain lớp CFA *always-on* và **sửa quá tay ~1 pp theo CẢ HAI chiều**: M45 raw 0,9890 → default **1,0086** (đúng ra 1,0000), M42 raw 1,0039 → default **0,9941**; `--normalize none` = 1,0086 ≈ `addscale` ⇒ không phải normalize. Hệ quả người dùng: ΔE 1,859 (M45) / 0,691 (M42) so với **0,204 / 0,207** khi thêm `--equalize-cfa` và **0,196** của Siril 1.2.6 ⇒ mọi `stack` mặc định đang lệch màu ~1 %. Nghi `_estimate_frame_cfa_gains` (1/4-downsampled whole-frame medians) vs `_equalize_cfa_gains` (full-res medians, R50). Reproduce: stack 20 frame M45 `--register-grbg` ± `--equalize-cfa`, đo R/G trên sky mask.
| **AP-20** | **Regime-aware policy** (card 52, chưa mở): não phải biết *đang chụp loại gì* rồi mới quyết. Bốn lớp: (1) **do đạc regime** từ header + mẫu frame (OSC/mono/DSLR, narrowband vs broadband, sub dài/ngắn so với sky-limited, tracking so với alt-az rotation, FPN/static-pattern strength, dither hay đứng yên, mật độ sao/crowding, moonlight/sky glow); (2) **bảng quyết định theo regime** với ngưỡng *đã đo trên đúng dữ liệu regime đó* (không vay ngưỡng của Helix cho narrowband); (3) **arbitrate trong lúc chạy** (card 48/49/S24 là hình mẫu: rẻ để quyết, mắc để trả lời); (4) **verify sau chạy**: master phải nằm trong acceptance band của regime, lệch thì retry có trần (đổi model đăng ký / chỉnh combine) rồi *mới* tới tay người. Kèm loop nuôi corpus: telemetry ghi `(regime, plan, outcome)` để mỗi lần sai thành 1 golden vector | card+đo | AP-2 (thước), F48 | mỗi regime có ≥1 field đo thật trong `50_headtohead_*.json`; decision table không còn ô "borrowed threshold" | 🔵 **mở — điều kiện an toàn của F48** |
| **AP-23** | ~~Chữa over-reach của bước sửa cosmetic~~ **ĐÃ CHỮA (card 53 §7–§11)**: hai guard đo được — `WARM_MIN_EXCESS_SIGMA=4.0` (sàn tuyệt đối, diệt **đuôi nhiễu**) và `SPIKE_ISOLATION_RATIO=0.75` (ρ=(centre−cross)/(centre−same): 1,0 cho defect một điểm vs 0,17 cho **nhân sao undersampled**). Một quy tắc, **bốn bản sao** (numpy / CuPy đơn / CuPy batch / NVRTC) — literal của kernel giờ **inject từ constant Python** (`_guard_defines()`) nên không lệch được. `recommend_config` hết tăng warm khi SNR giảm: luôn 0.0 | code | card 53 → test `test_cosmetic_star_protection.py` (11 case, 8 đỏ trước khi sửa) | ✅ rate trên nhiễu thuần 1,78 % → **4,5e-5**; ⚠️ **giá thật**: line 1 px 0,32σ → 0,57σ (gate **từ chối** xóa vệt vệ tinh — đúng, sentinel mới là cơ chế, và test nay bắt buộc `resid > 0` vì số cũ là **scar âm**); ⚠️ ngoài mong đợi: stop gate hot ăn nhân sao cho **peak/sky 10,33 → 17,19 (+66 %)**, fwhm −2,6 % ngay tại warm=0 | ✅ **xong** |
| **AP-24** | **Bản đồ warm từ site lặp lại** — thay kiểm định per-frame (đã chứng minh bất khả thi ở card 53 §5): site bị flag ≥75 % số frame **cùng tọa độ detector** = nhiệt thật (đo 845 site/8 frame = 1,0e-4 khung hình; nhiễu không lặp lại được, sao thì trôi theo dither). Là nguồn warm-hậu mà plan thực sự cần, **không cần master dark**, và hợp **Đ4** của Chronos vì đi trên đúng stream đọc đã có | code | AP-23, AP-21 | false-rate ~0 (chứng minh bằng sequence không dither + frame đảo); fwhm/n_stars không lùi so với warm=0; header `WARMREP` + reason trong report | 🔵 **mới (card 53 §11)** |
| **AP-18b** | Phần còn lại của AP-18 **không phải lỗi màu toàn cục**: sau equalise, tỉ số trung bình của ta đã trung tính bằng Siril (R/G 0,99955 vs 0,99890); còn lại là **phân tán theo vị trí, dồn ở biên** (B/G sd edge 0,00246 vs centre 0,00176; tile tệ nhất ở góc (0,7), dev gấp 3,6× sd — Siril không có gradient biên). Chữ ký này là **vignetting pha sắc / bụi**, vô phương trình bằng mọi gain vô hướng per-frame | đo+code | card 54, AP-18 | hoặc **flat field** (chữa đúng bản chất) hoặc **mô hình sky 2-D riêng từng kênh** (nâng RBF card 35 từ 1 plane luminance lên 3 plane màu); helix_825 ΔE ≤ Siril | 🔵 **mới (card 54 §7)** |
| **AP-22** | **Model AI Alcyone chờ trong kho** (user 2026-11-16: "mình cũng có alcyone mà để làm sau"): `astro_models/alcyone.onnx` + `alcyone.json` đã train, **chưa** đi vào Chronos (denoise/deconv ở stage hoàn thiện). Ghi ở đây để khỏi thất lạc — làm sau khi đường ống đã đúng và đã nhanh. ⚠️ kiểm kê 2026-11-16 (plan §14.1): file kho là bản **v1 20k + KD** (canary@16 = −2,81 âm) — khi mở **không được gắn file này**; model tốt nhất là `run_v5_s11` (vẫn FAIL G1/G2/G6, thiếu G8). Train tiếp đang chạy ở **AP-25** | code+đo | **AP-25** (train) · AP-4, AP-21 (nối) | khi mở: thẻ riêng + gate ΔE/FWHM theo regime (bài học N2V: net sai có thể làm hỏng màu, đã đo Ha rim 24 → −2 ADU) | 🔒 **deferred** |
| **AP-26** | **Bóc tách processing modules của Seestar S30/S50 Pro** (user 2026-11-17): hiểu engine denoise/live-stack của máy — phục vụ (a) phản ví dụ D9 (Seestar ăn bụi/diffuse), (b) nguồn cặp train / threshold thật. **Kho artifact trống**: Downloads chỉ có SwinIR colorDN + RealESR (model khôi phục ảnh chung, không phải Seestar) — **chưa tải model AI của Seestar**. Cần artifact: APK app Seestar (APKPure/APKMirror hoặc copy từ phone) hoặc firmware (SSH root / upgrade .zip từ server ZWO, unpack binwalk). RE qua skill reverse-engineer-anything (Android route: JADX). Kết quả → card riêng + bảng so pipeline Seestar vs AstroStack (14 stage) | RE | — (AP-25 không bị chặn) | inventory model/tensor + pipeline stage Seestar đo được; ánh xạ sang D9 | 🔵 **mới (11-17) — chờ artifact** | **Kiến trúc bóc được (card 60, 17-11 tối):** firmware có **ONNX thật** `best_unet256_fp16.onnx` — 4,12 M params, UNet 5 mức, downsample **Conv 3×3 s2**, upsample **bilinear half_pixel**, LeakyReLU **α=0,2** encoder / ReLU decoder, **không BN**, chuẩn hoá I/O median/MAD, và **đầu ra TUYỆT ĐỐI + Tanh, không skip từ input** ⇒ net phải sinh lại ảnh = lý do *kiến trúc* cho faint 0,777/star 0,305 (card 57). Sáu điều dùng được cho Alcyone: (1) Conv-s2 thay MaxPool (nhiễu kurtosis 1e4), (2) Leaky 0,2 encoder, (3) crop 256 thay 128, (4) họ ship **5 biến thể theo chế độ nhiễu** ⇒ nếu v9 trượt thì **router ρ1**, (5) `process(Mat,Mat&,Mat&)` + `nativeStarComposition` = tách lớp signal/sao rồi ghép, (6) `nativeGenerateSkyMask`+`sky-seg` = tiền lệ cho AQC. Card `reports/research_20261117/60`.
| **AP-25** | **Train Alcyone ĐỘC LẬP trong lab riêng, không đụng `src/astrostack`** (user 2026-11-16: AstroStack chưa build xong nên chưa gắn được; train riêng bên ngoài). Lab `alcyone_lab/` = snapshot AstroStack **chỉ-đọc ghim commit `88d6337`** + trainer sửa trong lab; output `run_v6_*`. **Mục tiêu tiến hóa (user 17-11): denoise giữ được tín hiệu yếu nhất của tinh vân ⇒ gate D9 bắt buộc trong A7** (plan §0 + §14.6; baseline: identity control = 1,0000 cả 4; v4_s12 faint +3,3 % sát trần; chưa model nào ăn bụi trên M42). **Tiến triển: A1–A5 xong** (A5: 18/18 cặp N2N ok, σ 5,1–9,5 ADU); A3 — cấu hình v4 (σ4,0/corr0,72) thắng holdout thật M87 ⇒ drift v5 bị bác; A4 — s12 chết do nvlddmkm Event 153, patch L1; A6 **ÂM** — sweep cường độ (`_ab_n2n_strength.sh`) chứng minh hướng **N2N trên cặp half-stack là cụt**: lr 1e-4→5e-6 cho master faint 0,678→0,986 nhưng chỉ vì nó **tiến về INIT**, đổi lấy battery fwhm **1,447** (PSF nở 45 %); **0/4 arm đạt gate**, stop rule đã kích hoạt. Cơ chế đã cô lập: PSF của cặp (8,3–10,0 px) ≠ PSF triển khai (7,7 px) ⇒ net học "làm mượt" (`make_n2n_pairs.py` docstring đã cảnh báo đúng điều này). **Model tốt nhất vẫn là `run_v4_s12`** (D9 faint 1,033 · master star 1,009 / faint 1,038). Không đổ thêm GPU vào nhánh này — chờ chủ dự án chọn (a) denoise miền frame trước stack (giống `raw_denoise` của Seestar, card 54) hoặc (b) sửa 3 defect còn lại bằng synthetic-only. Chi tiết `PLAN_ALCYONE_FIRST.md` §14.7–14.9 | code+đo | — (độc lập với AstroStack) | ≥2 seed đạt D1–D9 **kèm master-domain** (mstar ≥0,98 · mfaint ≥0,98 · D9 noise ≤0,85) với CI; AP-22 chỉ nhận model từ run đạt gate | 🟡 **A1–A6 xong (A6 ÂM) · v7 BÁC checkerboard (arch v2 loại) · v8 (loss fix) xong — không sửa được · v9 (real-noise bank) đã dựng, DỪNG theo yêu cầu user** — Chuỗi nguyên nhân đo được: (1) v7: ρ1 −0,601→−0,576 ⇒ lattice **không** từ ConvTranspose2d, arch v2 tệ hơn ⇒ loại; (2) loss: `w_mf·MF` = **87,4 %** tổng loss, nhưng v8 giảm còn 0,1 + thêm structure 2/4/8 px **không** sửa noise master (0,80/1,00/0,95) dù dọn synthetic tốt lên (0,336) và fwhm đẹp hơn (1,008); (3) **NGUYÊN NHÂN GỐC = mô hình nhiễu sai**: train ρ1 **0,718** / kurtosis **3,05** vs master ρ1 **0,86–0,94** / kurtosis **9e3–3,5e4** ⇒ net coi nhiễu thật là cấu trúc. Fix đã dựng: `lab_noise.py` real-noise bank (180 patch) + trainer `--noise-bank` (smoke pass) → `run_v9_s12_noisebank` (một biến so với v8, dừng ở 1,2 %, không ckpt). Resume: `py -3.13 _launch.py _v9_bank.sh v9_run`. Plan §14.16 |
| **AP-27** | Gỡ xung đột card 54 tạo ra: `equalize_cfa` **bị fused từ chối** (`cli.py:1223`) và **chặn drizzle v2** (`cli.py:1717`) vì `stacking/*` chưa hề áp CFA gains ⇒ bật mặc định là đánh đổi thật, không phải lỗi cấu hình. Áp gains trong fused prep (nơi cosmetic đã chạy trên device theo frame) và trong đường warp của drizzle v2 | code | AP-21, card 54 | fused + equalise chạy được đồng thời; drizzle v2 không còn điều khoản equalise; parity ảnh không đổi | ✅ **xong (card 62, 18-11)** — gains đi đúng thứ tự calibrate→gains trên cả drizzle v2 (per-frame read) lẫn fused prep (host calibrate→gains→device prep, test CPU không cần GPU); 3 clause gỡ + mirror `choose_drizzle_engine` đồng bộ; equalise-off = byte-parity; fused e2e GPU acceptance còn treo (họ N-49a) |
| **AP-28** | **ZEPHYR** — engine tái cấu trúc/drizzle **độc lập** `src/zephyr/` (0 dòng đụng `src/astrostack`, user 17-11: build app chưa xong ⇒ phát triển riêng): FV-WENO6-SYM flux-conserving + drizzle drop chính xác + Blot gate lặp + SuShi/VTV. Hội đồng research 3 reviewer xong (card 04 §7): 15 findings đã vá + 17 test pin; claim: thắng Siril-clamped-default mọi trục đã đo, đánh đổi RMSE nội 1,3× vs L4-thô + thuế sắc nét 0,8–1,1×Nyquist. **(Hàng này bị mất lúc roadmap rewrite 18:24 17-11 — khôi phục.)** Hồ sơ + trạng thái dừng: [[2026-11-17]] phần ZEPHYR · card `reports/research_20261113/04` | code | — (độc lập) | acceptance-gate §7.4 vs Siril headless trên dữ liệu thật; nối app khi build xong | 🔵 **standalone; suite 80/80 xanh (speed-pass 1,67× về đích với bit-parity; đỏ 7/78 tối 17-11 đã giải = typo phi3, xem daily) · gate đang chạy** |
| **AP-21** | **Dựng Chronos** (tên user chốt — F51): tầng quản lý dòng chảy theo 4 luật Đ1–Đ4 của [[Phương pháp của dự án]] §1b — gộp lượt sàng khung vào dòng đọc chính (bỏ 1 lượt đọc-full-frame thừa = 42% thời gian run 12 frame), hàng đợi có trần theo RAM, dồn ngược khi chặng sau nghẽn, WCS bootstrap có điều kiện, cắt chi phí cố định CLI (~6,6 s cho 50 frame theo ADR 21). **Gate phải mạnh hơn median (S27)**: tile size là núm RAM theo thiết kế ⇒ phải chứng minh **tile-invariance** hoặc nêu chính sách biên đã đo, vì "median \|Δ\| = 0" đã từng đi kèm max 548 ADU  ⚠️ **card 55 đã đo bản đồ lượt đọc** (CPU, tile_mb=64, workers=1, 3 lần lặp xen kẽ, kết quả tất định): **mỗi frame được đọc 12 lần = 6,0× bytes trên đĩa** — `_prepare_aligned_tile` 9, `_frame_rejection_reason` 2 (chính là con số "42 %" trong `21_ADR_ENGINE_DEFAULT.md`), `_read_image` 1; `equalize_cfa` thêm đúng +1 (13 reads, 8,0×, +33,2 MB/frame). ⚠️ **sửa số của card 54**: chi phí wall *không phải hằng số* — CUDA/20 frame +13,1 %, nhưng CPU/4 frame đo cô-lập cache ra **−0,3 %** (33 MB nằm trong page cache); AP-21 phải lấy **reads/frame** làm chỉ tiêu, không lấy ms. **ĐƠN VỊ ĐÃ HIỆU ĐÍNH (card 55 §7)**: "12" là *số lần gọi* `_read_tile`, không phải số lượt duyệt — quy ra ~~3,01~~ **4,01 frame-equivalents/frame** (số 3,01 cũ THIẾU lượt đọc-full-frame của gate E25 — probe chỉ bọc `fits_stack._read_tile`, không thấy binding `read_tile` của `auto_exclusion` (card 56 §1, Nợ S34); 6,0× bytes-đĩa cũ cũng chỉ là uint16-đĩa vs float32-RAM): `prepare` 1,01 + `_read_image` 1,00 + screening 1,00 + gate/normalize-stats 1,00. **C1 đã thử → ĐÃ REVERT, và đó là kết quả có giá trị**: bỏ lượt đếm finite cho HDU nguyên (chứng minh được: BITPIX>0 không biểu diễn được NaN) + đọc strided thay vì duyệt toàn frame ⇒ I/O pixel giảm **1,00 → 0,25 eq**, parity ảnh cực mạnh (**max \|Δ\| = 0,0 trên 24.883.200 sample**), guard vẫn bắt frame đen — **nhưng wall chậm hơn**: đo xen kẽ 4 cặp = **+2,5 % (106 ms/frame)**, trong dải nhiễu 31,8–37,2 s; vi mô giải thích: sequential 8,29 Mpx = **24,5 ms** ↔ strided ¼ số pixel = **33,7 ms (1,38× chậm hơn)**, chỉ ở 1/9 mới hoà (18,9 ms). ⇒ **LUẬT: đọc ÍT pixel ≠ đọc RẺ**; strided đổi lượt duyệt tuần tự lấy nhiều seek. Hệ quả thiết kế: **C1 thay bằng C1b = ĐÃ LÀM (card 56, 2026-11-17)**: gộp thống kê của guard + gate E25 vào **một** lượt đọc contiguous ngay tại chỗ sàng lọc cũ ⇒ **4,01 → 3,01 frame-equivalents/frame**. **Lưu ý thiết kế quan trọng**: fold vào `read_green` như card 55 §7.3 dự kiến là SAI — đo lại bản đồ cho thấy `read_green` chạy SAU gate/normalize/auto-weight, tức frame rác sẽ lọt vào `M*` và có thể thành reference của normalize (vi phạm chính 2 bất biến); vì vậy fold đánh vào lượt đọc của gate E25 (chạy đúng vị trí, vốn đã là normalize-stats pass theo card 41 §B.1). Hai bất biến giữ nguyên vì verdict vẫn ra ở đúng vị trí sàng lọc cũ. **C2 cũng phải xem lại theo cùng lăng kính**: strided ¼ *chậm hơn* full read nó thay, nên chỉ đáng làm nếu gains đi nhờ lượt đọc đã có. Kế hoạch còn lại (C1b xong — card 56): **C2'** (gains riding, không re-sampling) · **C3** queue theo trần RAM + backpressure · **C4 tile-invariance trước khi biến tile size thành núm RAM**, vì C1b/C3 đổi *thứ tự và mảnh* đọc pixel trên engine chưa bất biến ⇒ gate là `max \|Δ\| = 0`, không phải median · **C5** WCS bootstrap cho ~6,6 s chi phí cố định | đo+code | — | 20 frame/4K ≤ Siril cùng máy; wall CLI 50 frame tiệm cận 1,9–3 s; **chỉ tiêu tính bằng frame-equivalents và wall đo xen kẽ** ( blocked repeats đã từng cho ra +8,5 % giả); parity \|Δ\| = 0 vẫn giữ | 🟡 **C1b ĐÃ LÀM (card 56)** — 4,01 → 3,01 eq; gate `max \|Δ\| 🟡 **C1b ĐÃ LÀM (card 56) + S27 ĐÓNG (card 61 §6, 18-11)** — đọc 4,01 → 3,01 eq; golden A–D + A/B 8 frame thật giữ nguyên; **tile-invariance đạt** (tripwire đảo `max \|Δ\| = 0`, 0 px ở cả 4 config; fix = halo `_COSMETIC_HALO=2` cho cửa sổ nguồn — root cause là cosmetic chạy trên biên cửa sổ, không phải warp) ⇒ **C3/C4 MỞ KHÓA**; còn C2' (gains riding) và C5 (WCS bootstrap) |
| **AP-19** | **`n_stars` ta thấp hơn Siril trên Helix** — card 53 tìm ra một thủ phạm và AP-23 đã diệt: warm 0,0→0,3 làm n_stars 163→81. Sau AP-23, **đo lại 4 field từ đầu**: helix_lp 279/350 (**−20 %**, đã khấm khá hơn −25 %), helix_825 225/276 (**−18 %**), m45 827/842 (ngang, 0,98). Phần **còn thiếu vẫn chưa có nguyên nhân** — các nghi cũ (S/N floor, fused rejection, debayer) phải đo lại trong điều kiện bước sửa đã tắt hẳn | đo+code | **AP-23 xong** → AP-2 | `n_stars` ≥ Siril mà không mất FWHM — *gate* của AP-7 | ✅ **NGUYÊN NHÂN TÌM RA (card 61 §6b, 18-11): không còn "chưa rõ"** — warp giữ peak ~99 % ở shift thật; dither ảo chỉ ≤1 % trên dữ liệu thật; phần dư −8…−11 % = **khuếch đại của metric** (peak thiếu ~2 % bị đường cong đếm ở cận ngưỡng nhân lên ~4× trong field dày). Việc còn lại là path-2 (matched-filter / flux-conserving kernel) — không phải bug |

### 4.1 Matrix đầu tiên (card 50 §10 · 20 frame/field · mỗi bên chạy default của mình)

| metric | helix_lp | m45 | helix_825 | kết luận |
|---|---|---|---|---|
| `fwhm_px` Siril/Ours | 3.663 / **3.521** | 3.638 / **3.558** | 3.570 / **3.506** | **ta thắng 3/3** |
| `elongation` | **1.127** / 1.140 | **1.108** / 1.143 | 1.144 / **1.142** | Siril 2/3 |
| `n_stars` | **350** / 261 | **842** / 826 | **276** / 224 | **Siril 3/3** → AP-19 *(đo lại sau AP-23: 350/279, 842/827, 276/225 → −20 %, ngang, −18 %; xem card 53 §10)* |
| `snr_per_sqrt_s` | 1.396 / **1.595** | **2.168** / 2.034 | 1.524 / 1.512 | hòa |
| `delta_e_sky` | **0.335** / 1.243 | **0.655** / 1.696 | **0.108** / 0.825 | **Siril 3/3, 3–8×** → AP-18 |
| `bg_gradient_pct` | 0.164 / **0.067** | 0.544 / **0.338** | 0.641 / **0.317** | **ta thắng 3/3** |
| `hot_residue` | 0 / 0 | 0 / 0 | 0 / 0 | hòa |

**Robustness (không phải số đo ảnh)**: ở NGC 7023, Siril **không ra master** — `atRecalcTrans: only 5 stars in list(s), require at least 6` — còn ta xếp NSTACK=20 trong 6.1 s.

Kết luận trung thực: **chưa vượt Siril.** Thắng độ nét, độ phẳng, sự cứng cỏi; thua màu và số sao. Hai chỗ thua giờ có số để theo đuổi, đó là toàn bộ mục đích của AP-2.
| **AP-3** | Card 51 "one brain, one pipe": thiết kế + **M1** (`pilot/plan.py`: `Plan`/`EngineChoice` + mapping table + drizzle-engine rule relocated) | card | AP-2 | card được duyệt; M1 không đổi hành vi | ✅ **xong `6f43805`** |
| **AP-4** | Một não một ống: não chọn engine, engine thật chạy, mọi cửa đi qua cùng một đường. **M1** `pilot/plan.py` ✅ · **M2** `pilot/run.py` → `stack_fits` + parity bit-for-bit ✅ · **M3a** cửa agent (`auto_process`) → pilot ✅ `41544e4` — kèm hai sửa trung thực: `EXECUTED_LABELS` phân biệt **quyết định ≠ đã áp dụng** (`finish=noise2astro` từng đứng cạnh master chưa bao giờ được denoise; `engine=auto` trong khi fused do `cli.py:1563` dispatch nên pilot hiện chỉ tiled), và `gate=NOT_APPLIED(PHASE)` thay cho `gate=tiled` (đo: `REG_GATE=on\|off\|warn` ra master **giống hệt từng bit** khi `registration_model=star`) · **M3b** ✅ **xong (card 57)**: services cấp-file (`integration/services.py`: palette/colour/RL/deblend/auto-finish/export, một bản sao thuật toán với RAM path) + `cli_advanced stack` → pilot, user flags đi qua recommendation-override + pin; thứ chưa chuyển được thì **từ chối lớn trước mọi I/O** (lucky/sigma/drizzle-scale/cfa-pattern), không phục vụ ngầm; kèm sửa **S25/AP-17** (fallback N2V-GPU→N2V-CPU→NL-means có tên, stack xong không thể chết ở auto-finish) và NaN-state đúng trên master tiled thật · **M3c** ✅ **xong (card 60)**: GUI `ProcessWorker` → `pilot.run` + services (offscreen smoke ra master, không fallback ngầm), panel controls đi qua `route_user_choices` (một từ vựng với cmd_stack), calibration list → median master có header CFA; `process()` chỉ còn cho preview/quality (docstring nói rõ) | code | card 51 | M3a: 5 test đỏ-trước-xanh-sau; thật: fwhm 3,413 / n_stars 160 / **peak-sky 18,70** (baseline card 52: 11,17 → **+67 %**) · M3b/M3c: GUI smoke test vẫn ra master, không fallback ngầm | ✅ **M1→M3c xong (card 51/57/60) + M4 (card 64, 18-11)** — mọi cửa đi plan → engine có gate → services; hai trạng thái quyết định nay CHẠM ẢNH: `quality_threshold` = gate loại frame trước engine (kèm record), `drizzle_engine` = dispatch thật `stack_drizzle_v2`; `engine` (fused) còn NOT APPLIED đúng sự thật (họ N-49a) |

> [!warning] Điều kiện tiên quyết của AP-4 (card 51 §4)
> `recommend_config` hardcode `registration="star"` (`agent.py:472`) trong khi
> `registration_model != "star"` là một trong 14 điều khoản drizzle-v2
> (`cli.py:1713-1741`) ⇒ não tự tay chặn engine drizzle tốt nhất mỗi khi nó khuyên
> drizzle. Card 52 đã bỏ hardcode đó (**AP-7** nửa đầu), nhưng đo tiếp ra điều ngược: chuyển sang `translation` **làm ảnh tệ hơn** (−9,3 % FWHM, −19 % sao ở 0,80 px), nên phần thưởng drizzle v2 phải **đo xong mới được lấy** (**AP-7b**).
| **AP-5** | Auto-PCC: policy chọn v2 (khi `star_integrity.ok` + `assess_catalog_readiness` đạt) else v1, ghi `PCCFALLBACK=<reason>`; white reference cũng tự chọn | code | AP-4 | test headless ghim từng reason; **không** có selector mới | ✅ **card 65 (18-11)** — `celestial/calib/auto_pcc.py`: policy chọn v2 khi integrity+readiness đạt else v1 (lý do ghim đủ 7 đường trong test headless); `PCCFALLBACK/PCCMETHOD/PCCWHITE` stamp vào master; white reference tự chọn (params default, không selector) |
| **AP-6** | Auto registration model: `unreliable` vượt ngưỡng → tự pre-pass star model, stamp `REGMODEL=AUTO→star` | code | AP-4 | Helix 825 stride 25: tự đổi model, giữ ≥95% sao, không raise đột ngột | ✅ **card 66 (18-11)** — auto-switch khi gate unreliable > 5 %: pre-pass star model thay vì cull/raise, `REGMODEL=AUTO->STAR` derive từ estimates (S31); test ghim quyết định (100 % unreliable → giữ đủ 6/6 frame); chấp nhận Helix 825 stride 25 = follow-up đo |
| **AP-7** | Nguồn hoá ngưỡng agent + estimator A/B: thay 4 hằng số chưa nguồn bằng số đo; **bỏ hardcode `registration="star"` → `auto`** | đo+code | AP-2 + **card 52** | ✅ nửa đầu: hằng số đã mất (`agent.py`), `registration.model` + `plan(rotation_decision=)` đã nối, RAM route ghim về `STAR_BASED` nên **không đổi điểm ảnh** (F48). ❌ nửa sau: **không** mở drizzle v2 bằng `translation` — card 52 §3.5 đo translation **thua 9,3 % FWHM, −19 % n_stars ở corner smear 0,80 px** | 🟡 **nửa đầu xong; AP-7b ✅ (card 63, 18-11): ngưỡng phân giải đo được = smear ≤ 0,4 px cho FWHM < +2 %** (đường cong floor/keys/drizzle; blur là hình học, kernel ta ±1,5 %; drizzle v2 thua Keys ở pha sub-pixel scale-1 ⇒ phần thưởng thật = dithered x2/CFA, theo acceptance của nó). `translation` vs `star`: giữ kết luận card 52 (auto → star) |
| **AP-7b** | (card 52 §3.6) Đo **đường cong FWHM-vs-smear**: A/B `star`↔`translation` trên ≥4 field × ≥4 baseline theo protocol card 50, rồi **mới** chốt `SAFE_CORNER_PX` (hiện để `None` có chủ đích — một data point không sinh ra ngưỡng) | đo | AP-7 | ngưỡng kèm số + CI; `plan` chỉ chọn `translation` khi measurement đạt ngưỡng ⇒ drizzle v2 mở **bằng chứng**, không bằng tuyên bố | 🔵 **mở — gate thật của AP-4** |
| **AP-8** | Self-check cuối chuỗi: không cho xuất ảnh hỏng (star_integrity, FWHM, bão hòa, ΔE nền, NaN) | code | AP-4 | vector master-starless bị chặn + in lý do | ✅ **card 67 (18-11)** — `qc/self_check.py`: từ chối ảnh hỏng cuối chuỗi (NaN-majority / no-star / saturation / FWLM session-relative / ΔE) + `SELFCHK/SELFWHY` stamp; pedestal-conditional (artifact BE không tính peak/sky, ΔE); ngày đầu đã bắt bug THẬT: guided finish nuốt NaN-median → artifact toàn 0 (đã sửa gốc + guard `GUIDED-REJECTED`) |
| **AP-9** | **One-command** `astrostack process <dir> -o out.fits` = AP-4…AP-8 + báo cáo "đã chọn X vì Y" | code | AP-4,5,6,8 | 3 field, 0 tham số, ảnh đạt AP-2 gate | ⚪ |
| **AP-10** | Inventory stale master (`NGC7293_master{,_v2,_v3}`) + số head-to-head mới thay số đã rút | dữ liệu | AP-2 | page [[Dữ liệu thật và quy trình kiểm chứng]] cập nhật | 🔵 |
| **AP-11** | Vệ sinh API: `PROFILES_DIR`/`ASTROSTACK_SENSOR_PROFILES` thành hợp đồng; `load_sensor_profile` key `RED/GREEN/BLUE` | code | — | test resolve short-name; không còn "bench phải dẫn đường dẫn đầy đủ" | 🔵 |
| **AP-12** | Vỡ nợ GPU: fused acceptance ≥16 frame (card 49 §9) + `test_fused_warp_parity.py` khi GPU thật rảnh | đo | GPU rảnh | số sạch trong card 49 §12; S23 đóng bằng bằng chứng GPU | 🔒 (doctrine #10) |
| **AP-13** | Reconcile `reports/beauty_20261111/08_CANON.md` + `docs/09_HANDOFF.md` với F41–F47, card 40–51 | vault | — | canon không còn mâu thuẫn trang nào; **thêm**: trang module cho `20_Modules/pilot.md` và `20_Modules/qc.md` (hai gói chưa có trang riêng — AGENTS đã ghi) | 🔵 |
| **AP-14** | **Giai đoạn GUI**: nối GUI vào AP-9, 30 widget xuống *advanced/collapsible*, mặc định ẩn | GUI | AP-9 + AP-2 đạt | user không phải chạm knob nào mà vẫn ra ảnh đạt | 🔒 (user: GUI làm sau) |
| **AP-15** | P2 detector chung (`DetectedSource` + adapters cho quality/registration/detection) | code | — | một detector, ba nơi dùng, parity chứng minh | 🔵 (tuỳ chọn) |

| **AP-16** | Post-process policy: não tự quyết colour (star-WB ↔ PCC), khi nào được bật RL/deconv (guard MTF/PSF), denoise, stretch — theo số đo §1 | code | AP-2, AP-5 | 3 field, 0 tham số, ảnh ra không cần `auto_finish` thủ công; mỗi lựa chọn có reason | 🔵 (mới, từ §2.5) |

## 5. Ba đợt, theo thứ tự

1. **Đợt 1 — trung thực trước đã** (xong 2026-11-16): **AP-1** (veto autopilot) · **AP-2** (thước + harness) · **AP-3/M1** (`pilot/plan.py`). Còn lại của đợt: **AP-10/AP-11** (dọn số & API để đo đúng).
2. **Đợt 2 — nối cho hết + cho chảy** (user 2026-11-16: đảm bảo các chi vận hành, trả kết quả đúng, **không nghẽn**):
   - **AP-7 ✅ nửa đầu** (bỏ hardcode, nối `registration.model`) → **AP-7b** (đo đường cong FWHM-vs-smear để có ngưỡng thật) → **AP-4 (M2/M3)**: `pilot/run.py` điều khiển `fits_stack` (mở khóa IKSS, auto-exclude, 5/9 combine, tiled+fused, drizzle v2, gate, provenance) → **AP-8** self-check chặn ảnh hỏng. Card 52 đổi thứ tự này: AP-4 không còn “chỉ chờ bỏ hardcode”, nó chờ **ngưỡng đo được**.
   - **AP-21 = dựng Chronos** — đúng 4 luật Đ1–Đ4 ([[Phương pháp của dự án]] §1b): một lượt đọc duy nhất (bỏ 42 % thời gian là lượt sàng khung đọc lại), hàng đợi có trần theo RAM, dồn ngược khi stage sau nghẽn, WCS bootstrap có điều kiện, cắt ~6,6 s chi phí cố định.
   - **Mỗi bước có gate**: parity \|Δ\| = 0 vs `astrostack stack` + matrix card 50 không lùi (F48).
3. **Đợt 3 — chất lượng & autopilot nâng cao** (sau khi đường ống đã đúng và đã nhanh): **AP-18** (màu, gate của AP-5) · **AP-19** (số sao, gate của AP-7) · **AP-5** auto-PCC/white-ref · **AP-6** auto registration-model · **AP-20** chính sách theo regime · **AP-16** post-process policy · **AP-9** one-command · **AP-22** model Alcyone (đang 🔒 chờ ở đây). GUI (**AP-14**) và GPU fast-path (**AP-12**) vẫn 🔒 như cũ.

## 6. Đang đứng ở đâu (cập nhật 2026-11-16, phiên 9)

- **AP-3 xong** (`6f43805`): card 51 + M1 (`pilot/plan.py` — `Plan`/`EngineChoice`, mapping 100% keys của `recommend_config`, `choose_drizzle_engine` dời từ `cli.py:1713-1741`, 30 test). Chưa đổi hành vi: production chưa import `pilot`.
- **Kế tiếp**: **AP-21 / C1b** — gộp thống kê của guard khung-đen vào **lượt duyệt tuần tự mà registration vốn đã chạy** (`_estimate_registrations.read_green`), tiết kiệm **cả một traversal** (3,01 → ~2,0 frame-equivalents/frame). Gate `max |Δ| = 0` (không phải median — S27); phải giữ hai bất biến: sàng lọc chạy **trước** registration, và **frame tham chiếu là frame đầu tiên được giữ**. **Cấm re-sampling**: C1 đã chết vì strided ¼ pixel chậm hơn full sequential (S33). Lưới an toàn đã đặt: `tests/test_frame_rejection_parity.py` (5 test, xanh trên HEAD). · **Rồi AP-4 M3b** — nâng palette/PCC/RL/deblend/auto-finish/export thành service cấp-file rồi mới nối `cli_advanced stack` vào `pilot.run` (M3a đã đi trước và **mất** các dịch vụ đó ở cửa agent — kể tên trong audit, không ẩn); sau đó **M3c** (GUI worker). · Song song: **AP-7b** đo đường cong FWHM-vs-smear để được mở drizzle v2. AP-18/AP-19 vẫn là gate của AP-5/AP-7.
- Matrix đầu (§4.1) nói thẳng: **chưa vượt Siril** — thắng `fwhm_px` 3/3, `bg_gradient_pct` 3/3, robustness (NGC 7023: Siril không đăng ký được, ta ra master); thua `delta_e_sky` 3–8× (**AP-18**) và `n_stars` −19…−25% (**AP-19**); `snr_per_sqrt_s` hòa.
- Còn mở từ phiên 7: **AP-17** (`auto_finish` chết vì ONNX thiếu CUDA EP) và **doc drift** (`SIRIL_PARITY` ghi "no Malvar/VNG" trong khi `cfa.py:700 debayer_rggb_vng` tồn tại và agent đang khuyên `vng`) → AP-13.
- **AP-25 mở (kiểm kê 11-16)**: Alcyone train **độc lập** trong `alcyone_lab/` (snapshot chỉ-đọc ghim `88d6337`, không đụng `src/` đang xây dở) — số đo hiện tại + chuỗi A1–A7 ở `PLAN_ALCYONE_FIRST.md` §14. AP-22 (nối Chronos) vẫn 🔒 và **không được gắn file kho `alcyone.onnx`** (bản v1 canary@16 âm).
- **Cập nhật 17-11 (phiên 16–18)**: **A1–A5 xong; A6 ÂM và nhánh N2N-half-stack đã bị bác bằng đo** — `PLAN_ALCYONE_FIRST.md` §14.7–14.9 + [[2026-11-17]]. A3: cấu hình v4 (σ4,0/corr0,72) thắng holdout thật M87 ⇒ drift v5 bị bác. A4: s12 chết do nvlddmkm Event 153. A6: v6_s11 **ăn 28 % bụi tinh vân** (D9 faint 0,724, P8 faint 0,54–0,60) trong khi sao thật vẫn nguyên (P6 0,999) — gate G5+P8+D9 chặn đúng lúc. **Model tốt nhất vẫn là `run_v4_s12`.** Hai cửa kế tiếp cần user chọn: (a) denoise miền frame trước stack · (b) sửa G2/G3/P5 bằng synthetic-only. AP-22 (nối Chronos) vẫn 🔒 và **không được gắn file kho `alcyone.onnx`** (bản v1 canary@16 âm).
- Ràng buộc: CPU trước — GPU sau ⇒ AP-12 🔒; GUI sau cùng ⇒ AP-14 🔒; phương pháp chưa tồn tại (BM3D, star-removal, AI deconv, coverage-aware coadd, X-Trans/Malvar, RAW/SER) hoãn tới sau mốc *worked-and-right*.

## 7. Liên kết

[[AstroStack Brain]] · [[Nợ kỹ thuật và rủi ro]] · [[Lịch sử và tiến trình]] · [[Kế hoạch PCC, WCS và plate solving]] · [[Chiến lược vượt Siril]] · [[Kiểm kê thuật toán và kế hoạch vượt Siril]] · [[Bản đồ báo cáo và research]] · [[registration]] · [[celestial]]

> [!question]- Tự kiểm tra
> 1. Vì sao *không* cần viết autopilot từ đầu, và việc AP-1 sửa chỗ nào (file:line)?
> 2. "Đạt chỉ tiêu" hiện chưa có gì trong §1, và vì sao AP-2 chặn AP-7?
> 3. Một việc mới phát sinh giữa phiên phải được ghi ở đâu, và vì sao không được ghi vào trang module?
