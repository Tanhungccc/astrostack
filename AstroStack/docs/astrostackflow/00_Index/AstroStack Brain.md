---
tags: [hub]
aliases: [AstroStack Brain, MOC AstroStack, Bộ não AstroStack]
cap-nhat: 2026-11-16
nguon: [AGENTS.md, docs/README.md, docs/10_ARCHITECTURE_TREE.md, docs/11_PIPELINE_STAGES.md, docs/08_PROGRESS.md, docs/astrostackflow/2026-11-16.md]
---

# AstroStack Brain

> [!summary] Một câu để nhớ
> AstroStack là pipeline stack ảnh thiên văn bằng Python 3.13: đọc FITS → calibrate → register → tile-stack/reject → mosaic → post-process. Hiện có **3 engine stacking song song** (gốc, tiled-GPU, fused frame-major) — đây là cả sức mạnh lẫn nợ.

> [!info] Trạng thái (cập nhật 2026-11-16, phiên 8)
> - **Việc đã ghi gần nhất**: **AP-4 M3b+M3c** (card 57/60) — services cấp-file + mọi cửa đi qua pilot; trước đó **AP-21/C1b** (card 56). Hash thật: `git log -1`.
> - **Full suite**: **1858 passed / 23 skipped / 0 failed** (sau M3c; chuỗi: … 1809 (phiên 17–18) → 1832 (C1b) → 1852 (M3b) → 1858 (M3c)).
> - **Cái thước đã có** (card 50): `qc/beauty_metrics.py` + `scripts/bench_vs_siril_20261116.py`, 12 golden test, 4 field. Kết luận trung thực: **chưa vượt Siril về ảnh** — thắng `fwhm_px` 3/3, `bg_gradient_pct` 3/3, robustness (NGC 7023: Siril không đăng ký được); thua `delta_e_sky` 3–8× (**AP-18**) và `n_stars` −19…−25% (**AP-19**); `snr_per_sqrt_s` hòa. Matrix: Roadmap §4.1.
> - **Registration gate phủ cả bốn đường**: tiled CPU, tiled GPU batch, drizzle v2 (48b), fused device (49), RAM autopilot veto (AP-1). Parity đo thật trên Helix: fused-on vs tiled median \|Δ\| **0.000 ADU**, corr 0.99999; peak/sky 9.02 ↔ 5.56 khi tắt gate.
> - **Cảnh báo coverage (S23)**: `test_fused_warp_parity.py` tự skip khi tiến trình khác giữ GPU (máy này `steam.exe`) ⇒ section GPU của suite **không chạy**, và đó là lỗ làm S23 lọt. Muốn bằng chứng GPU: tắt app giữ GPU rồi chạy lại file đó.
> - **Working tree**: vẫn dirty (~45 untracked: `reports/` gitignore một phần, `test/` sandbox, `.obsidian/`) — phân biệt commit state vs working tree trước khi hứa "đã verify".
> - **Hướng đi đang theo**: [[Kế hoạch PCC, WCS và plate solving]] — **§2.0 (reconcile 2026-11-16)** là trạng thái thật: P1 ≈ 3/4 (còn GUI/`cmd_spcc` nối engine v2), P4 thuật toán xong/dữ liệu chưa, P2 detector chung **chưa làm**, P3/P5 một phần. Backlog mới: N-47a…g, **N-48 star-support gate = ĐÃ làm trên tiled(CPU+GPU)+drizzle v2** (policy "từ chối frame"), **N-48b port sang fused device = P0 còn lại**, N-48c auto-handoff lớp `no_reliable`.
> - **Hành vi mới cần biết khi đọc log/header**: `REGMETH=PHASE+SUPPORT`, HISTORY `REG nnnn support=… state=override`, registration cache **v2**, telemetry event `registration_support`, escape `ASTROSTACK_REG_GATE=off|warn`; fused tự đăng ký trên device thì in notice + `REGGATE=NOT_APPLIED`.
> - **Cảnh báo dữ liệu**: `astro_masters/NGC7293_master{,_v2,_v3}.fits` **không còn sao** — mọi benchmark cũ trên file đó đã rút lại; dùng `ngc7293_825_star_2key.fits`. Xem [[Dữ liệu thật và quy trình kiểm chứng]] · [[2026-11-16]].
> - Mốc cũ (11-13): HEAD `14a75b6`, suite mốc 1474→1507, smoke 52 passed dirty tree. Xem [[Lịch sử và tiến trình]].

## Bắt đầu nhanh

1. [[Welcome]] → [[Kiến trúc tổng thể]] → [[Lệnh chạy thường dùng]]
2. Muốn hiểu một quyết định? → [[Canon — Đã chốt]] và `docs/08_PROGRESS.md`
3. Muốn biết lịch sử? → [[Lịch sử và tiến trình]] và daily notes [[2026-11-16]], [[2026-11-15]], [[2026-11-13]]
4. Muốn sửa bug? → [[Coding doctrine]] → [[Bài học điều tra]]
5. Muốn biết đang thiếu gì / làm gì tiếp? → **[[Roadmap — Autopilot tới ảnh đẹp hơn Siril]]** (`AP##`) → [[Nợ kỹ thuật và rủi ro]] (`S##`) → [[Kiểm kê thuật toán và kế hoạch vượt Siril]]

## Cấu trúc workspace (`d:\tapcode\`, dọn 2026-11-26)

| Thư mục | Nội dung |
|---|---|
| `d:\tapcode\AstroStack\` | Codebase chính (`src/astrostack/`, `tests/`, `docs/astrostackflow/`, `scripts/`, `reports/`) |
| `d:\tapcode\astro_models\` | Model ONNX/checkpoints (giữ ở root vì test `test_alcyone_p0_regression.py` trỏ trực tiếp) |
| `d:\tapcode\datasets\` | Dữ liệu frame FITS & cặp benchmark (`NGC7293_benchmark20`, `frames50`, `frames200`, `frames_ngc7023_20s`, `data_pairs*`, `data_sources`, `astro_drive_data`, `astro_masters`) |
| `d:\tapcode\tools\` | Công cụ đối chứng ngoài (`siril145\siril\bin\siril-cli.exe`) |
| `d:\tapcode\archive_lab\` | Lab/đối chứng cũ (`alcyone_lab`, `ASTERIS_THU`, `research`, `astro_masters_exp`, `astro_masters_eagle_lattice`, `astro_models_probe`, `astro_models_smoke`, `_ai_models_probe`, `fits_root_02_11`, `legacy_test`) |

## Bước kế tiếp khả thi (2026-11-17)

> [!todo] **Điểm resume cho phiên sau (viết 2026-11-17, sau phiên 19 = C1b)**
> **C1b + M3b ĐÃ LÀM (card 56 + 57)** — đọc gạch đầu dòng là đủ:
> * Guard khung-đen + gate E25 gộp về **một** lượt đọc contiguous ngay tại chỗ sàng
>   lọc cũ ⇒ đọc **4,01 → 3,01 frame-equivalents/frame**. ⚠️ bản đồ "3,01" cũ là
>   **sai**: probe chỉ bọc `fits_stack._read_tile`, không thấy binding `read_tile`
>   của `auto_exclusion` (gate E25 đọc cả frame mà bản đồ không thấy) — probe đã vá
>   (bọc mọi binding theo identity), luật mới **S34**.
> * **Fold vào `read_green` đã bị BÁC** — đó là plan của phiên trước: đo lại thứ tự
>   pipeline cho thấy `read_green` chạy SAU gate/normalize/auto-weight ⇒ frame rác
>   lọt vào `M*` và thành reference của normalize — vi phạm chính hai bất biến.
>   Fold thật đánh vào lượt đọc của gate E25: verdict vẫn ra ở đúng vị trí sàng lọc
>   cũ ⇒ hai bất biến (sàng lọc trước registration; reference = frame giữ đầu tiên)
>   giữ nguyên mà không cần đổi thứ tự pipeline.
> * Gate giữ trọn: **`max |Δ| = 0`** — golden master A–D giống hệt trước sửa
>   (`tests/test_frame_stats_pass.py`, có ca black frame đứng **ĐẦU** danh sách),
>   master 8 frame thật Helix LP (có registration) giống hệt HEAD engine `50b873cb…`;
>   wall −2…−5 % nằm trong dải nhiễu (4 cặp xen kẽ). Suite: 1832 passed; 1 fail
>   **ngoài lề** = `test_perf_60x60_under_budget` (budget 2 s đo 1,84–2,10 s trên
>   CẢ engine cũ lẫn mới khi máy đang tải — flake tải, không liên quan).
>
> * **M3b (card 57)**: post-stack services (palette/colour/RL/deblend/auto-finish/
>   export) đã là **service cấp-file** (`integration/services.py`) và
>   `cli_advanced stack` đã đi qua `pilot.run` — cùng một đường với cửa agent.
>   Thứ chưa chuyển được thì **từ chối lớn** (lucky, sigma, drizzle-scale,
>   cfa-pattern), không phục vụ ngầm từ RAM path. Kèm: **S25/AP-17 sửa** (fallback
>   N2V-GPU→N2V-CPU→NL-means có tên) và services đã sống sót trên master tiled
>   thật có NaN biên (measurement fill + giữ trạng thái). `colour`/`finish` chỉ
>   rời `not_applied` khi service thật sự chạy. Suite **1852 passed / 0 failed**.
>
> **AP-4/M3c ĐÃ LÀM (card 60)** — GUI `ProcessWorker` → `pilot.run` + services
> (offscreen smoke ra master, không fallback ngầm); panel controls đi qua
> `route_user_choices` (một từ vựng với cmd_stack, `pilot.plan.PANEL_PINS`);
> calibration list → median master (mang header CFA — engine từ chối master
> calibration thiếu metadata); `process()` chỉ còn cho preview/quality.
> **AP-4 (M1→M3c) XONG**: mọi cửa (agent, cli_advanced, GUI) đi
> plan → engine có gate → services; audit chỉ còn `NOT APPLIED` đúng sự thật
> (`engine` fused, `drizzle_engine`, `quality_threshold`). Suite **1858 / 0 fail**.
>
> **Việc kế tiếp = AP-7b** (hàng đợi theo số): đo đường cong **AP-7b ✅ (card 63)**: ngưỡng phân giải = smear ≤ 0,4 px (FWHM < +2 %), blur hình học-điều-khiển, drizzle v2 phần thưởng ở dithered x2/CFA; rồi **AP-18b** vignetting pha sắc ở biên (cần
> **M4 (card 64, 18-11)**: `quality_threshold` + `drizzle_engine` đã CHẠM ẢNH (gate loại frame trước engine + dispatch thật stack_drizzle_v2); audit chỉ còn `engine` (fused) NOT APPLIED đúng sự thật. Suite 1886 / 0 fail.
> **AP-5 + AP-6 xong (card 65/66, 18-11)**: Auto-PCC policy (v2 khi integrity+readiness đạt, `PCCFALLBACK` stamp, không selector) + auto registration model switch (unreliable > 5 % → star pre-pass, `REGMODEL=AUTO->STAR`). Suite 1885 / 0 fail.
> **AP-8 xong (card 67, 18-11)**: self-check cuối chuỗi từ chối ảnh hỏng (SELFCHK/SELFWHY stamp, refuse = StackError + giữ evidence). Ngày đầu bắt bug thật: guided finish dùng np.median trên ảnh có NaN biên → delta NaN toàn ảnh → artifact finish toàn 0; đã sửa gốc (finite-safe + giữ trạng thái NaN) + guard GUIDED-REJECTED. Suite 1891 / 0 fail.
> **AP-16 xong (card 68, 18-11)**: post-process policy (`recommend_postprocess`) — colour/finish/rl/denoise/stretch một nguồn sự thật, mỗi lựa chọn có reason; nhãn `deconv` mới vào audit (applied khi RL service chạy), `deconv_method` hết bị drop. Suite 1896 / 0 fail.
> **AP-9 chấp nhận xong (card 69, 18-11)**: `astrostack process` 0 knob trên 3 field thật — fwhm/ΔE/bg_grad 3/3, snr 1/2, n_stars parity M45 (−1,3 %), peak/sky còn sau (axis mở); Siril từ chối NGC 7023 (ta stack được). 3 defect bị bắt: self-check sai state trên artifact finish (giờ master=full check, finish=state subset), command tự nuốt output cũ (idempotence), SELFCHK thiếu master. Wall time ta 188–544 s vs Siril 5–6 s (finish chain CPU — việc của Chronos).
> **AP-24 xong (card 70, 18-11)**: bản đồ warm repeat-site (≥75 % frame cùng toạ độ = nhiệt — nhiễu không lặp, sao trôi theo dither); map là input data đi CPU reference, kernel parity nguyên vẹn; tự tính trong run() cho session dithered, WARMAP stamp, drizzle-v2 ghi applied=false. Suite 1909 / 0 fail.
> **AP-18b xong (card 71, 18-11)**: sky-flat per-channel 2-D (vignetting pha sắc) — acceptance ĐẠT: helix_825 ΔE 0.1157 vs Siril 0.2059 (cả hai chạy tươi), m45 0.162 vs 0.655; scatter B/G −27…−43 %. Lưu ý S29: số Siril cũ (0.108) là stale cross-protocol. Suite 1913 / 0 fail.
> **AP-2 SIGNED OFF (card 72, 18-11)**: ma trận điều kiện bằng nhau (cùng lớp winsor 3σ/3-iter, sampling green-equal) — peak/sky **1509,8 vs 1448,8 TA THẮNG** (số 1887 là bias sampling card 50, lần 3), fwhm −6 %, ΔE 2,6–4,0×; n_stars +18 % Siril = artifact detector-class (ngưỡng tuyệt đối 430 vs 129). Bài toán CHẤT LƯỢNG ẢNH khép lại; khoảng cách sản phẩm còn lại là THỜI GIAN (AP-21/Chronos, 188–544 s vs 5–6 s).
> **AP-21 scoping đo (18-11, Chặng 2):** 20 frame = engine 121 s (6,0 s/frame) + services 200–390 s (finish chain) vs Siril 5–6 s — xô lớn là FINISH CHAIN, không phải I/O. Kỷ luật: đổi default combine sang winsorized = +120 s engine (estimate_sigma lặp 170 s) — đo trước khi đổi.
> flat hoặc sky 2-D theo kênh); **AP-19** đo xong 3 vòng (card 61 §5, 17-11): còn **−8…−11 % trên plane xanh khớp site G** (m45 0,92 / helix 0,89; plane debayer khuếch đại +8 pp) — nghi can sống = warp-kernel (H1, tăng theo dither); S27: T2 bác, **T1 xác nhận** (14/18 px lệch ở seam tile); `snr_se` đã có. ⚠️ lời "thiếu hụt biến mất" đã rút lại (probe so nhầm site); **AP-27 ✅ xong (card 62, 18-11)** — equalise hết khoá fused/drizzle-v2 (gains đi per-frame read + fused prep, đúng thứ tự tiled; 3 clause gỡ, mirror plan đồng bộ; fused e2e GPU còn treo). **S27 ĐÓNG (card 61 §6, 18-11)**: root cause = cosmetic trên biên cửa sổ nguồn; fix halo `_COSMETIC_HALO=2`; tile-invariance đạt (0 px cả 4 config), C3/C4 của AP-21 mở khoá; A/B 8 frame thật chỉ đổi 2/24,9tr px.

> [!info] Ba luật mới của năm hôm nay (2026-11-17) — đọc trước khi tối ưu tiếp
> * **S32**: `open(path,'w')` **cắt ngắn file ngay khi mở**; một `UnicodeEncodeError`
>   trong lần ghi tiếp đã để lại **Roadmap 0 byte**. Cứu nhờ vừa commit. Kỷ luật: file
>   tracked thì **dùng công cụ edit**; nếu script thì **ghi tạm + `os.replace`**, và
>   encode thử trước khi mở.
> * **S33**: **đọc ÍT pixel ≠ đọc RẺ hơn**. C1 giảm I/O screening 4× mà wall **+2,5 %**;
>   đơn vị phải là **frame-equivalents** + wall đo **xen kẽ** (blocked repeats đã sinh
>   ra hai số sai: −36 % vì cache registration, +8,5 % vì trang lạnh).
> * **S31**: **quyết định ≠ đã áp dụng** — `EXECUTED_LABELS` + `applied=false` +
>   `[NOT APPLIED]`; sidecar từng ghi `finish=noise2astro` trên master chưa hề denoise.

> [!info] 2026-11-16 (phiên 11) — **AP-4 M2 xong** (`pilot/run.py`): một plan + kwargs giống nhau ⇒ `run` vs `stack_fits` trực tiếp trúng **bit-for-bit** (median = max |Δ| = 0,000 ADU, corr = 1), mỗi lần chạy ghi `<master>.plan.json` (14 quyết định + reason + evidence). M2 còn đào ra **S27**: engine tiled **không bất biến theo tile** (1503 pixel khác, max 547,9 ADU trong khi median = 0) ⇒ **AP-21 không được dùng "median = 0" làm gate**. Và sửa tại engine: `NORMALIZ` giờ mới thực sự được ghi, vì trước đó master không tự khai hình thức normalization.

> [!warning] Card 52 đã đổi một bước ngoặt: **AP-7 không còn là "bỏ hardcode rồi là mở drizzle v2"**. Đo thật trên 4 field cho thấy (a) rotation là có thật và tăng theo Δt (NGC 7293: −0,1746° ở 93 phút = 3,17 px góc), (b) nhưng **dịch sang `translation` làm ảnh XẤU HƠN**: fwhm 3,778 vs 3,427, n_stars 132 vs 162, peak/sky 10,50 vs 11,17 trên cùng 4 khung Helix, smear chỉ 0,80 px. Nên `SAFE_CORNER_PX = None` (module từ chối chọn `translation` thay vì bịa ngưỡng), và **AP-7b** (đo đường cong FWHM-vs-smear) mới là gate thật của AP-4. Chi tiết: `reports/research_20261106/52_research_card_rotation_and_model_choice.md`, nợ **S26**.

> [!tip] Tên gọi chính thức (F51, để khỏi lạc): phương pháp = **Tuyển chọn theo đo lường**; tầng quản lý dòng chảy = **Chronos** (4 luật Đ1–Đ4). Tất cả ở [[Phương pháp của dự án]].

> [!important] Thứ tự công việc **không** còn nằm ở đây
> Nguồn sự thật duy nhất về danh sách + trạng thái: **[[Roadmap — Autopilot tới ảnh đẹp hơn Siril]]** (`AP-1 … AP-19`). Trang này chỉ để vài dòng để mở máy lại là chạy được; chi tiết, phụ thuộc và "xong khi" ở Roadmap §4, matrix head-to-head ở §4.1.

1. **AP-7⚠ rồi mới AP-4**: bỏ hardcode `registration="star"` (`agent.py:472`) — nó là 1 trong 14 điều khoản chặn drizzle v2 (`cli.py:1713-1741`), tức não đang tự tay khoá engine giữ bất biến cấu trúc (card 51 §4). Sau đó **AP-4 = M2/M3**: `pilot/run.py` điều khiển `fits_stack` thay `process()` RAM — đòn bẩy lớn nhất (§2.5: não chỉ chạm ✅7 · 🟡3 · ❌12 phương pháp).
2. **AP-18 (màu)**: `delta_e_sky` master linear của ta 0.83–1.70 vs Siril 0.11–0.66 → gate thật của AP-5.
3. **AP-19 (sao)**: `n_stars` thấp hơn 19–25% trên Helix dù FWHM tốt hơn → gate thật của AP-7.
4. **AP-17**: `auto_finish` chết vì ONNX thiếu CUDA EP *sau khi* đã xếp chồng ⇒ one-command không ra file trên máy đó.
5. ✅ done hôm nay: **AP-1** (veto autopilot, `c08164f`) · **AP-2** (card 50 + harness, 4 field, `bf31aa7`) · **AP-3/M1** (card 51 + `pilot/plan.py`, 30 test, chưa đổi hành vi, `6f43805`).

Ràng buộc đang áp dụng: **CPU trước, GPU sau** (doctrine #10) ⇒ AP-12 🔒; **GUI làm sau cùng** (user 2026-11-16) ⇒ AP-14 🔒. Mọi default/CLI mới vẫn cần evidence + quyết định của user (F44 exposure-strategy còn probe-only).
> 8. **Tạm xếp sau — chờ GPU rảnh (mở, không phải đã xong)**: N-49a nghiệm thu gate fused trên ≥16 frame; chạy `tests/test_fused_warp_parity.py` để đóng S23 bằng bằng chứng GPU (pin CPU-only mới chỉ chứng minh `staged_upload`). Xếp sau được vì đường **CPU đã đủ và đúng**: `--engine auto` trên máy không CUDA → tiled (không bao giờ từ chối), gate phủ tiled CPU + drizzle v2, mọi quyết định của card 49 đo trên CPU, 30 test gate chạy không cần GPU. fused chỉ là *fast path*: thiếu nó không mất kết quả đúng, chỉ mất tốc độ.
>
> Mốc cũ (11-13): "ổn định dirty tree" + "làm mới handoff" — phần lớn đã xong qua các commit 11-14→11-16.

## Bản đồ tri thức

### 10 — Kiến trúc
- [[Kiến trúc tổng thể]] — luồng từ CLI đến master stack
- [[Fused engine (frame-major)]] — engine mới, O(1) RAM
- [[Hai layout ảnh]] — per-channel RGB vs CFA mosaic
- [[fits_io]] — FITS, tile reads, memory-mapped
- [[Drizzle]] — drizzle integration v2, trajectory, GPU/CPU parity, canvas

### 20 — Module
- [[Bản đồ module]] · [[ai]] · [[backends]] · [[celestial]] · [[cfa]] · [[fits_io]] · [[fits_stack]] · [[gpu]] · [[gui]] · [[postprocess và background]] · [[preview]] · [[quality]] · [[registration]] · [[sentinel]] · [[star_recovery]] · [[stretch và export]] · [[TileStacker]]

### 30 — Thuật toán
- [[Bản đồ thuật toán]] · [[CFA debayer và pattern]] · [[Chuẩn hoá IKSS]] · [[Công thức stretch]] · [[Drizzle]] · [[Plate solve quad-hash]] · [[Sigma clipping và rejection]]

### 40 — Vận hành
- [[Bản đồ vận hành]] · [[Lệnh chạy thường dùng]] · [[Kiểm thử và golden tests]] · [[Runtime và môi trường]] · [[Dữ liệu thật và quy trình kiểm chứng]] · [[Telemetry và chẩn đoán]]

### 50 — Bài học
- [[Coding doctrine]] · [[Silent bugs và fallback]] · [[Bài học điều tra]] · [[Nợ kỹ thuật và rủi ro]]

### 60 — Nghiên cứu
- **Sống**: [[Roadmap — Autopilot tới ảnh đẹp hơn Siril]] (thứ tự + trạng thái) · [[Kế hoạch PCC, WCS và plate solving]] (chi tiết P##/N-47## cho màu & WCS) · [[Lịch sử và tiến trình]]
- **Lịch sử, không còn là backlog**: [[Chương trình 2026-11]] (triage 11-11) · [[Chương trình ảnh đẹp 2026-11]] (11-11) · [[Kiểm kê thuật toán và kế hoạch vượt Siril]] (11-13) · [[Chiến lược vượt Siril]] — việc còn sống của chúng đã được ánh xạ vào `AP##` (Roadmap §3)
- [[sentinel]] (Sentinel v2) · [[Bản đồ báo cáo và research]] (card 40–49)

### 00 — Nguồn chuẩn
- [[Canon — Đã chốt]] — **nguồn duy nhất** cho số liệu, quyết định, tiêu chí
- [[Roadmap — Autopilot tới ảnh đẹp hơn Siril]] — **nguồn duy nhất** cho thứ tự + trạng thái công việc (`AP##`); trùng lặp backlog là lỗi đã xảy ra (6 trang cùng giữ list, sửa 2026-11-16)

## Đã làm 2026-11-11 (phiên dựng vault)

- Quét toàn repo, đọc AGENTS, README, docs/00–15, reports/program_20261111, reports/beauty_20261111, src key modules.
- Dựng vault Obsidian: 40+ note, ~200 wikilink, 6 cụm tag màu, canvas, quy tắc AI đọc vault.
- Gom [[Canon — Đã chốt]] từ `reports/beauty_20261111/08_CANON.md` làm hub quyết định.
- Chạy `pytest --collect-only`: 1287 test collect (5,1 s).

## Trạng thái tri thức (2026-11-17)

| Vùng | Mức tin cậy | Ghi chú |
|---|---|---|
| **Chất lượng ảnh vs Siril** | **Cao (có số, 2026-11-17)** | thắng 4/6 axis; `delta_e_sky` đã **đảo** nhờ card 54; `n_stars` còn nợ −20 % (AP-19, chưa rõ nguyên nhân). Bảng mới ở [[Chiến lược vượt Siril]] §1C |
| **Cosmetic gate** | Cao (vừa sửa) | hai guard đo được (`WARM_MIN_EXCESS_SIGMA=4.0`, `SPIKE_ISOLATION_RATIO=0.75`), **bốn bản sao** phải khớp (numpy/CuPy đơn/CuPy batch/NVRTC) — xem [[fits_stack]] |
| **Tầng I/O (Chronos/AP-21)** | Cao (đo + sửa, 2026-11-17) | bản đồ thật = **4,01 eq/frame** (probe cũ thiếu gate E25 — S34) → C1b gộp guard+gate ⇒ **3,01** (card 56); C1 chết (S33); fold `read_green` bị bác (card 56 §2); còn C2'/C3/C4/C5 |
| Kiến trúc / data flow | Cao | đọc từ mã + docs có nguồn |
| Stacking core / tiled | Cao | parity/benchmark liên tục; pool FD-cap + provenance/RAII hardening (P2 2026-11-13) |
| Fused engine | Cao vừa → cao dần | mean+sigma auto-route (ADR 33 accepted), parity winsorized/kappa-sigma/splice, provenance + mask RAII; nhiều fix normalization/exposure guard — theo dõi edge cases data thật |
| Registration | Cao vừa (đang biến động) | 2026-11-13: P0.2c star-triangle affine out-of-core, star-sign/two-key guard, vector hoá P0; working tree dirty có thêm thay đổi `phase.py`/`pipeline.py`/`registration_gpu.py` — cần regression/commit rõ |
| Drizzle v2 CPU/GPU | Trung bình–cao | similarity fixed, CUDA scatter, CPU kernel mean/median/`--drizzle-kernel`, acceptance 825 NGC7293; A/B data thật rộng hơn vẫn hữu ích |
| Post-process | Cao | nhiều fix + S14/S18 + telemetry loud (S10) |
| **Catalog / PCC / photometry** | **Trung bình — vừa bị hạ một bậc rồi dựng lại** | Catalog đã về một cổng (`GaiaCatalogProvider`, offline-first, preflight) + schema parity ⇒ cao. Photometry: gate đã chặn input rác (`no_stellar_signal`, card 47), nhưng **giá trị gain vẫn chưa ổn định**: estimator đổi K 10–25%, white reference đổi K_R ~18%, sample nông/sâu đổi K_B 1.12↔1.41 ⇒ chưa đạt "cao" cho tới N-47a/b |
| **Registration (kết luận 2026-11-16)** | **Cao vừa → cao** sau card 48b | S21 (`estimate_translation_hierarchical`, `cfa.py:325`) trả ~(0,0) trên 53/139 cặp session-scale ⇒ master mất sao (peak/sky 1.14–1.75). **Đã chặn bằng star-support gate** trên tiled CPU + GPU batch (cull frame) và drizzle v2 (raise); **còn lỗ hổng ở fused device route** (`REGGATE=NOT_APPLIED`). Hệ quả cũ vẫn đúng: **mọi số photometry/benchmark lấy từ các master đó đã rút lại** |
| Sentinel / Alcyone | Trung bình–thấp | nhiều WIP, xem [[Nợ kỹ thuật và rủi ro]] |

> [!tip] Cập nhật lần cuối
> Vault tạo 2026-11-11. 2026-11-12: drizzle/canvas, audit + [[Kiểm kê thuật toán và kế hoạch vượt Siril]], canon/fused/registration updates. 2026-11-13: P0.2c/F41–F45, R6/F43, P2 R1/R2/R3/S10 + F47, S14/S18, ADR33 sigma auto-route accepted; corpus P0.5 artifacts + ADR 32/33 context. **Bảo trì vault (các phiên)**: Brain/Canon/Lịch sử/Fused/Kiểm kê/Nợ kỹ thuật đã được cập nhật theo HEAD `14a75b6` + dirty working tree + smoke 52-test; phiên bảo trì tiếp theo đã rà soát `nguon`/phân loại các file hiện tại và cập nhật [[Bản đồ báo cáo và research]], [[Bản đồ module]] để nối rõ `reports/` (beauty/program/audit/acceptance/validation/cards), docs hiện hành (`08_PROGRESS`, `09_HANDOFF`, ADR/gates) và module stacking/drizzle/fused vào bộ não. Full suite dirty-tree gần nhất (11-13): `1510 passed, 3 failed, 23 skipped` (`tests/test_sigma_clip_global_parity.py`, CUDA parity/determinism) — cần triage trước claim commit-ready. **2026-11-14→11-16:** P1 closure (`7c0ee70`, `71bd774`, `d8b9267`) → chuỗi card 41–47 (catalog offline-first, B2 triangle matcher, PCC v2 synphot, head-to-head Siril, scorecard, phán quyết PSF/sắc sai) → `star_integrity` gate (`937b7ce`). Brain/Lịch sử/celestial/Nợ kỹ thuật/Bản đồ/[[Kế hoạch PCC, WCS và plate solving]] đã reconcile theo §2.0 + backlog N-47a…g; nhật ký: [[2026-11-16]]. Full suite hiện tại **1589 passed / 23 skipped / 1 xfailed / 12 xpassed, 0 failed** — 3 fail sigma-clip CUDA parity của 11-13 không còn xuất hiện. **Bảo trì vault 2026-11-16 (phiên dọn vault):** xoá 5 file rỗng ở root (`Chạy test`, `Alcyone`, `Beat Siril — tham vọng`, `Untitled.canvas`, `Untitled.base`); chuyển daily notes vào `70_Daily/`; sửa 41 wikilink gãy bằng map về tên note thật ([[Kiến trúc tổng thể]], [[Lệnh chạy thường dùng]], [[Hai layout ảnh]], [[Sigma clipping và rejection]], [[Drizzle]], [[Chuẩn hoá IKSS]], [[postprocess và background]], [[Kế hoạch PCC, WCS và plate solving]]…) và ghi lại danh sách module/thuật toán/vận hành khớp note tồn tại — scan: 553 link / 0 gãy.

> [!warning] Đừng tin trí nhớ, hãy tin mã
> Mọi note ở đây là bản đồ, không phải bản sao. Trước khi sửa code, mở đúng file và đọc lại — trạng thái có thể đã trôi so với note.
