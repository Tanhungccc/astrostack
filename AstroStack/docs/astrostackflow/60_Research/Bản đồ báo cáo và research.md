---
tags: [nghien-cuu]
aliases: [Reports, Research map, Báo cáo]
cap-nhat: 2026-11-16
nguon: [reports/, docs/, docs/astrostackflow/00_Index/Canon — Đã chốt.md, docs/08_PROGRESS.md, docs/09_HANDOFF.md]
---

# Bản đồ báo cáo và research

> [!summary] Quy ước
> `docs/` = kiến trúc và vận hành ổn định. `reports/` = bằng chứng một-lần (số đo, ảnh, quyết định, QA). Đừng trích report cũ như thể là trạng thái hiện tại; ưu tiên note đã reconcile ([[Canon — Đã chốt]], [[Lịch sử và tiến trình]], [[2026-11-13]]).

## `reports/` — phân loại nhanh

| Thư mục / file | Chứa gì | Vai trò hiện tại (đường vào brain) |
|---|---|---|
| `beauty_20261111/` | bằng chứng/chương trình ảnh đẹp; **`08_CANON.md`** | nguồn canon đầy đủ được [[Canon — Đã chốt]] trỏ tới; đọc khi cần chi tiết F-id/gate/changelog gốc |
| `program_20261111/` | tài liệu chương trình 2026-11-11 (plans/cards/notes theo đợt) | bối cảnh chương trình; đối chiếu với `60_Research/Chương trình*` và [[Lịch sử và tiến trình]] |
| `audit_20261112/` | audit stacking/postprocess (ví dụ `01_stacking_audit.md`, `02_postprocess_audit.md`) | nguồn của [[Kiểm kê thuật toán và kế hoạch vượt Siril]] |
| `acceptance_825/` | telemetry, log, benchmark/A-B, ảnh final (có thể chứa artifacts lớn/untracked con) | bằng chứng acceptance/data thật (412/825 frame); mở telemetry gốc khi cần số |
| `firststep/` | first-step / acceptance artifacts theo flow | đối chiếu với `docs/13_FIRSTSTEP.md`, `docs/14..19_*_GATES.md` |
| `reg_bottleneck/` | đo bottleneck registration | nền cho P0.2/P0.2c/R6 discussions trong [[Kiểm kê thuật toán và kế hoạch vượt Siril]] và [[registration]] |
| `NGC7293_validation/` | validation NGC 7293 | evidence theo dataset (xem ngày/commit trong report) |
| `eagle_flux_20261111/` | flux/injection evidence (Eagle/M45 context tùy nội dung) | đối chiếu F35/flux notes trong [[Canon — Đã chốt]] và [[2026-11-13]] |
| `preview_speckle/` | ảnh side-by-side sửa preview/speckle | kiểm chứng preview/display (liên quan [[preview]], [[stretch và export]]) |
| `sentinel_probe/` | probe trail/hot pixel | debug [[sentinel]] |
| `research_20261106/` | doctrine, research cards, survey; có thêm artifacts debug `rea_*.err`, `zhist_*.err` (untracked) | cards/nguồn triết lý ([[Coding doctrine]]); `*.err` là log điều tra, không phải nguồn chuẩn |
| `research_20261107/` | astrometry/star-size/tilt cards; **untracked cards hiện tại**: `29_research_card_siril_star_color_filters.md`, `30_research_card_unclip.md`, `31_research_card_unpurple_lab.md`, `32_research_card_overlap_norm.md`, `33_research_card_adaptive_scheduler.md`, `34_research_card_platesolve_quadhash.md` | cards mới cần review/link khi dùng; map tới [[registration]], [[postprocess và background]], [[Kiểm kê thuật toán và kế hoạch vượt Siril]] tùy chủ đề |
| `research_20261108/` | wave nghiên cứu tiếp | tra thuật toán mới |
| `research_20261109/` | Alcyone, noise model; **`PLAN_ALCYONE_FIRST.md` = plan train chính** (§0 DoD D1–D8, §13 battery G8 + N2N, **§14 kiểm kê 2026-11-16 + plan train độc lập AP-25**) | train denoiser ([[ai]]) |
| `research_20261111/` | research/cards theo đợt 2026-11-11 | đối chiếu với [[Chương trình ảnh đẹp 2026-11]], [[Chương trình 2026-11]] |
| `research_20261113/` | S4 hybrid moments-winsorized cho fused (card 01) + nền tảng thay thế Lanczos-4 (cards 02–03) + **card 04 = ZEPHYR**: kiểm chứng độc lập 6 bẫy toán của bộ báo cáo và bản engine **standalone** đã dựng (`src/zephyr/`, AP-28, 57 test) — số đo head-to-head nằm ở **card 04 §6**, không chép ra trang khác | liên quan [[Fused engine (frame-major)]], [[Sigma clipping và rejection]], [[Chiến lược vượt Siril]]; không suy parity tổng quát nếu chưa có A/B; card 04 §6.4 liệt kê 7 chỗ **đo được đã đảo ngược quyết định thiết kế** (kể cả hai tuyên bố của chính card 02/03: `p_opt` "lỗ hổng NaN" và SuShi `sub_period`) |
| `research_20261117/` | **card 54 — bóc tách Seestar S30/S50 Pro** (AP-26): APK v3.4.1 + firmware iscope tar; **key AES-256-GCM bóc từ `libimagetool.so:0x1f74c0`, 12/12 model ncnn app-side giải mã**; `ai_denoise` = U-Net 4 tầng, chạy được bằng pyncnn; on-device = ASIAIR `zwoair_imager` + 23 model RKNN RV1126 (dual-stack comet+star, remove_stars per-frame, raw_dnoise). **card 57 — baseline ZWO trên thước của ta → verdict KHÔNG làm teacher**: contract = f32/CHW/z-score (u8 = rác, corr −0,08); ZWO ăn **22,3 % nebula** (faint 0,777) + **xoá 70 % photon sao** (r10 = 0,305) đổi lấy dọn nhiễu mạnh 4,8× ⇒ nó là denoiser cho **lớp starless**. **card 58 — tiến hóa giữ tín hiệu yếu**: chẩn đoán **Alcyone dọn quá YẾU** (noise 0,75–1,04; M45/Eagle không dọn gì; `removed/signal` +0,064 … −0,035 ⇒ không shrink), starlet cổ điển mạnh 7× nhưng hỏng theo field (M45 +65 % faint, Eagle −59 % star), **whitening bị bác** (ρ1 0,80–0,94 ⇒ faint −96); cơ chế E1–E7 + gate 3 field. **card 59 — đường đột phá**: frontier 3 field × 5 phương pháp, mức P1/P2/P3 định nghĩa bằng số, lộ trình **B1–B5** (AQC confidence học được · N2N miền frame · σ̂ map · benchmark đối ngoại) | phản ví dụ D9 + hướng tiến hóa ([[ai]]) |
| `perf_cpu_gpu/`, `artifacts/`, `f50_validation_20261108/` | perf/validation artifacts (có thể lớn) | tra khi cần đo hiệu năng/validation lịch sử; không trích số cũ làm hiện trạng |
| `HANDOFF_FIX_METHOD_20261111.md`, `HANDOFF_PER_AREA_PLAYBOOK_20261111.md` | playbook/handoff theo vùng | liên kết từ [[Nợ kỹ thuật và rủi ro]]; dùng khi triage/fix theo vùng |
| `CLEANUP_2026-11-06.md`, `OPS_BASELINE_2026-11-06.md` (hoặc tên tương đương theo thực tế trong `reports/`) | dọn dẹp/baseline vận hành | bối cảnh lịch sử/ops |

> [!note] Trạng thái hiện tại
> Một số thư mục/file trong `reports/` có thể là untracked/dirty trong working tree hoặc chứa artifact lớn đã dọn bớt; luôn kiểm tra `git status`, ngày/commit, và nội dung thực trước khi trích dẫn.

## `docs/` đáng tra

| File | Nội dung | Khi dùng |
|---|---|---|
| `08_PROGRESS.md` | nhật ký kỹ thuật dài, có chi tiết & mốc dirty/HEAD | tra lịch sử số liệu/trạng thái phiên; nguồn chính cho vault progress notes |
| `09_HANDOFF.md` | handoff liên phiên (trạng thái HEAD/dirty/tests/next steps) | tiếp phiên; phối hợp với [[Lịch sử và tiến trình]] |
| `10_ARCHITECTURE_TREE.md` | cây thư mục ASCII | xem layout nhanh |
| `11_PIPELINE_STAGES.md` | 14 giai đoạn | hiểu từng bước (lưu ý số đo có thể trôi) |
| `12_TEST_PLAN.md` | kế hoạch test tuần tự | bổ sung/triage test |
| `13_FIRSTSTEP.md`, `14..19_*_GATES.md` | first step & gate từng tầng | hiểu tiêu chí pass/acceptance |
| `20_RESEARCH_OPEN_SOURCE_STACKERS.md` | survey 7 app | so sánh thuật toán |
| `21_ADR_ENGINE_DEFAULT.md` | ADR engine/default routing (nếu có) | quyết định P1.4/P2 sigma auto-route (xem [[Canon — Đã chốt]], [[Fused engine (frame-major)]]) |
| `FILE_INVENTORY.md` *(untracked, working artifact)* | liệt kê file/thư mục trong `AstroStack/` | tra nhanh đường dẫn hiện có; không phải nguồn chuẩn kiến trúc/thuật toán |

## Research card

Mẫu: `reports/research_20261106/28_research_card_p2_pc_path.md`.
Card phải có 11 mục: domain contract, algorithm, công thức, refs, params có nguồn, file map, interface pure, golden tests, perf budget, fallback loud, open questions.

Card đã viết/được nhắc tới (ví dụ): 44 HFR core, 45 tilt/aberration, 46 simplexy annotation; các card 29–34 (2026-11-07, untracked tại thời điểm cập nhật) cần được mở và link khi đưa vào kế hoạch/implementation.

> [!warning] Số card bị **trùng** trong `reports/research_20261106/`
> Cùng một số có thể là hai file khác dòng (ví dụ `40_p0_harness_perf_spec.md` và `40_research_card_p1_pcc_gates_preflight.md`; tương tự 41/42). Khi dẫn chiếu card, luôn ghi **tên file**, không chỉ số.

### Chuỗi PCC / astrometry 2026-11-15→16 (index hiện hành)

| Card | Tệp | Phán quyết / deliverable |
|---|---|---|
| 40 | `40_research_card_p1_pcc_gates_preflight.md` | gates PCC (min_matches, outlier 1/3, gain bounds) + `assess_catalog_readiness` preflight → commit `7c0ee70` |
| 41 | `41_research_card_siril_rea_catalog_platesolve.md` | RE Siril: chiến lược fetch catalog + plate-solve matching → dẫn tới card 42/43 |
| 42 | `42_research_card_offline_first_gaia_packs.md` | bậc thang L0 vendored → L1 Siril HEALpix pack → L2 cache → L3 network; density-cap per HEALpix → `bff41a1`, `263206e` |
| 43 | `43_research_card_b2_triangle_matcher.md` | B2 bounded similar-triangle matcher (`f1c5030`), `solve_plate_auto` + offline PCC bench (`5de51f6`, §12 head-to-head Siril `d0b2b84`) |
| 44 | `44_research_card_pcc_v2_xp_spectra_physics.md` | **PCC v2**: `calib/synphot.py` (XP spectra × sensor × white point) + `calib/psf_photometry.py` + `sigma_gains`; parity M45 2.2% / NGC 7023 0.6% / M33 7.5% → `c3d4bee` |
| 45 | `45_research_card_blind_solve_poc.md` | PoC blind solve (không seed) — phạm vi/điều kiện bật |
| 46 | `46_research_overtake_siril_scorecard.md` | scorecard chỗ thắng/chỗ thua so với Siril 1.4.5 |
| 47 | `47_research_card_psf_chromatism_verdict.md` | **bác blue-bloat** (Δσ(B−R)=0.000–0.040 px, 4 field); nhân tố thật = estimator + white reference; **P0**: `calib/star_integrity.py` gate `no_stellar_signal` (peak/sky ≥ 2.0) + rút kết luận "NGC 7293 field bệnh lý" → `937b7ce` |
| 48 | `48_research_card_star_support_arbitration.md` | đo trọng tài cho translation registration (139 cặp, `scripts/probe_registration_zerolag_20261116.py`): **star-pair support** phân biệt 54× (bad ≤0.011 ↔ good ≥0.593), `s_min=0.25` khớp `min_quality` sẵn có; `use_origin` chỉ giải thích 36/53, zero-lag amplitude không phân biệt được; gate `ok/override/unreliable` **đã wire** cùng ngày (card 48b, `eff2481`) + đã nghiệm thu dữ liệu thật (§12). Evidence: `48_registration_support_evidence.json` |
| 49 | `49_research_card_fused_probe_gate.md` | **bịt lỗ fused device route (N-48b)**: đo 77 cặp thật (5 field/stride, `scripts/probe_fused_gate_probe_20261116.py`) ⇒ probe block-mean s=2 tol 4 px giữ margin **12×** (0 nhầm/46, 0 lọt/31) nhưng shift lệch tới 2.8 px ⇒ gate **2 nấc**: probe quyết định, escalate về đúng gate tiled. Nghiệm thu: fused-on vs tiled median \|Δ\| **0.000 ADU**, corr 0.99999, peak/sky 9.02 ↔ 5.56; kéo theo **S23** (`staged_upload` giết device twin từ `4a275d6`). Evidence: `49_fused_probe_evidence.json` → `6dd107b` |
| 50 | `50_research_card_beauty_metrics_harness.md` | **cái thước "vượt Siril"** (AP-2): 8 số đo thuần trong `src/astrostack/qc/beauty_metrics.py` + `scripts/bench_vs_siril_20261116.py`; 12 golden test; 4 field × 20 frame. Kết luận trung thực: **chưa vượt** — thắng `fwhm_px` 3/3, `bg_gradient_pct` 3/3, robustness (Siril bó tay ở NGC 7023: `atRecalcTrans … require at least 6`); thua `delta_e_sky` 3–8× (AP-18) và `n_stars` −19…−25% (AP-19). Harness tự bắt 3 lỗi phương pháp của chính nó. Evidence: `50_headtohead_*.json`, `50_beauty_metrics_golden.json` → `bf31aa7` |
| 51 | `51_research_card_one_brain_one_pipe.md` | **M1 của AP-3/AP-4**: não (`ai/agent.py`) sinh 19 trường nhưng chỉ tiêu thụ 10; luật drizzle-v2 nằm chết trong `cli.py:1713-1741`; vòng lặp tự khoá `registration="star"` ⇔ chặn drizzle v2. Sinh `src/astrostack/pilot/plan.py` (`Plan`/`EngineChoice` có reason+evidence, mapping bắt buộc đủ key, `to_stack_kwargs` introspect chữ ký `stack_fits`) + 30 test, **chưa đổi hành vi** → `6f43805` |
| 52 | `52_research_card_rotation_and_model_choice.md` | **AP-7**: rotation đo được là **có thật và đơn điệu theo Δt** (NGC 7293 −0,1746° ở 93 phút = 3,17 px góc; M45 +0,0472° ở 35 phút = 0,71 px); estimator centroid parity ≤0,019° với anchor tam giác; **A/B phản-intuitive**: `translation`+gate thua `star` 9,3 % FWHM ở 0,80 px ⇒ `SAFE_CORNER_PX=None`, mở **AP-7b** + nợ **S26** |
| 53 | `53_research_card_cosmetic_warm_overreach.md` | **AP-23**: bước sửa cosmetic ăn sao — hot gate bắn nhân sao (74/75 flag trong footprint), warm gate sửa 1,78–9,85 % khống hình vì ngưỡng 2,4·scale là đuổi nhiễu; `warm 0→0,3` làm n_stars −50 %, fwhm +14,6 % ⇒ AP-19 có nguyên nhân thật. Xem [[Nợ kỹ thuật và rủi ro]] S28, [[pilot]] |
| 55 | `research_20261117/55_research_card_read_map_chronos_ap21.md` | **AP-21**: bản đồ lượt đọc đo được — **12 reads/frame = 6,0× bytes trên đĩa** (`_prepare_aligned_tile` 9, `_frame_rejection_reason` 2 = chính con số "42 %", `_read_image` 1; equalise +1 = 13/8,0×/33,2 MB). **Sửa lại card 54**: chi phí wall không phải hằng số (CUDA +13,1 % ↔ CPU cô-lập cache **−0,3 %**) ⇒ chỉ tiêu là reads/frame, không phải ms. Kế hoạch C1–C5, trong đó **C4 (tile-invariance) là ràng buộc thứ tự** vì C1/C3 đổi thứ tự/mảnh đọc pixel — gate `max \|Δ\| = 0`, không dùng median. Kèm 3 lỗi đo đạc tôi tự bắt (cache registration làm equalise "nhanh 36 %", blocked repeats, và walker stack loại nhầm `fits_stack.py` → mọi read gán cho `?`). Xem [[Roadmap — Autopilot tới ảnh đẹp hơn Siril]] AP-21, [[Nợ kỹ thuật và rủi ro]] S27/S32 |
| 54 | `54_research_card_cfa_equalisation_ap18.md` | **AP-18 đã có nguyên nhân và thuốc chữa**: sky của sensor thiếu đỏ **2,1 %** từ frame gốc (R/G=0,97922); `addscale` chỉ kéo được một nửa; Siril chạy `calibrate -equalize_cfa` — bưỜc **đã có sẵn trong engine ta** nhưng không ai bật, và plan còn hardcode `False` trong đơn drizzle-v2. Bật qua `recommend_config` ⇒ ΔE **1,243→0,0795** (thắng Siril 4,2×), 1,739→0,2551; fwhm/n_stars nguyên. Giá phải nói: +92,5 ms/frame (do đọc lại cả frame — phạm Đ4), chống fused + drizzle v2 (**AP-27**), và **cấm dùng khi cfa_split** (mỗi lớp Bayer là một filter). Phần còn lại là **AP-18b** (vignetting pha sắc ở biên). Xem [[Chiến lược vượt Siril]], [[fits_stack]] |

Card 47 là card **đo đạc** đầu tiên rút lại kết luận của chính mình; xem [[Chiến lược vượt Siril]] (mục rút lại) và [[Dữ liệu thật và quy trình kiểm chứng]] (gate toàn vẹn sao).

## Cách đọc report đúng

1. Xem **ngày** và **commit/HEAD** trong report hoặc ngữ cảnh tạo.
2. Xem input là dataset nào (30/412/825 frame, NGC 7293/M45/M33/NGC 7023, v.v.).
3. Xem kết luận có gate định lượng hay chỉ "trông đẹp".
4. Nếu số liệu quan trọng: mở telemetry/QA gốc, đừng trích bảng. Status chuẩn phải reconcile ở [[Canon — Đã chốt]] (F-id) hoặc card/note có `nguon` rõ.

## Liên kết

- [[Lịch sử và tiến trình]] · [[Coding doctrine]] · [[Dữ liệu thật và quy trình kiểm chứng]] · [[Kế hoạch PCC, WCS và plate solving]]

> [!question]- Tự kiểm tra
> 1. Khi nào đọc `reports/` thay vì `docs/`?
> 2. Research card phải có mục nào bắt buộc?
> 3. Vì sao không trích bảng số từ report cũ?
