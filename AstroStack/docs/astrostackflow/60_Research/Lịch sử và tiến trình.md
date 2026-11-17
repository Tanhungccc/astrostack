---
tags: [nghien-cuu, lich-su]
aliases: [Timeline, Lịch sử, Progress]
cap-nhat: 2026-11-16
nguon: [docs/08_PROGRESS.md, docs/09_HANDOFF.md, git log]
---

# Lịch sử và tiến trình

> [!summary] Vì sao có note này
> AstroStack phát triển cực nhanh (hàng trăm commit/ngày trong các wave). Nếu không nhớ **thứ tự**, sẽ tưởng những thứ đã bỏ vẫn còn, hoặc tưởng số đo cũ là hiện tại.

## Mốc lớn

| Ngày | Việc | Hệ quả |
|---|---|---|
| 2026-11-04 | `--weight auto`, GPU unlock, GESD Siril-exact, wave 3, IKSS | suite 482 → 603 |
| 2026-11-04 | Pool cap 512 MiB fix | hết OOM "ma", GPU thật sự chạy |
| 2026-11-04 | Kill–resume drill 825 frame | checkpoint chứng minh đúng |
| 2026-11-04 | Star-less root cause | sinh ra `star_recovery` |
| 2026-11-05 | Tile geometry 96→8 | 11.520 tile → tile đa hàng |
| 2026-11-05 | Registration clip bug | FWHM 41 px → 4 px |
| 2026-11-05 | Virtual dither | ring SNR 3.014 = 1.78× Siril |
| 2026-11-05 | sRGB + MTF display | midtone hết tối |
| 2026-11-05 | Gỡ native C/C++ | commit `3795e7c` |
| 2026-11-06 | First-step slices 1–6 | golden master corridor |
| 2026-11-06 | opt_wmean GPU | 294 s → 79 s (3.7×) |
| 2026-11-06 | Sentinel Step 2–4 | WIP, còn 1 test fail |
| 2026-11-07 | Display ASIF-aligned | HANDOFF chốt |
| 2026-11-09 | Alcyone training + detached launch | mất 3 run vì MKL |
| 2026-11-10 | HEAD `1a145b1` battery `--noise-corr` | cây làm việc dirty |
| 2026-11-11 | Silent bugs S1–S17/S19/S20 + drizzle v2 + CANON | 13 test mới; xem [[Silent bugs và fallback]] |
| 2026-11-12 | **Renderer sai**: drizzle S=2 rồi box-sum về 1× là box filter | FWHM 3,193 → 3,115; default scale = 1,0; RGB S>1 raise |
| 2026-11-12 | **Debayer A/B**: RCD/VNG bơm flux 11–13 % | loại khỏi render default; bilinear giữ 1,033 |
| 2026-11-12 | **S9**: kernel `drizzle_scatter` thiếu `extern "C"` | GPU drizzle **chưa từng chạy**; 10 fail → 15 pass |
| 2026-11-12 | **P5–P8**: fused frame-major tối ưu | cold 16,8 → 5,2–6,0 s; steady **1,80–1,90 s** = 5,1–5,4× Siril |
| 2026-11-12 | **Bẫy CUB**: `sort/sum/mean/std/argmax` tốn 2,2–3,4 s/process | xem [[Bẫy CUB và reduce của CuPy]] |
| 2026-11-12 | **P9**: fused có masters + kappa-sigma + bỏ trần 120 | sigma 4,15 s; phát hiện thiếu normalize frame |
| 2026-11-12 | **Bước 2 fused**: normalize IKSS + wire `--fused-engine` vào CLI | cùng estimator/hệ số tiled; loud-refuse flag; gap 2,9 ADU chờ đo lại |
| 2026-11-12 | **Bước 3 fused**: đo lại gap trên 50 frame thật | gap **2,882 → 0,000 ADU** (fused-mean ≡ tiled-mean); sigma p99 2,95 = estimator; phát hiện winsorized tiled >900 s |
| 2026-11-12 | **W1**: winsorized tiled 50×4K chưa xong → root cause = nanpercentile Python-call/pixel + vòng sigma full-tile | sort-select bit-exact + active-set; **7m26s xong**; mask bit-equal, master ≤4 ULP |
| 2026-11-12 | **N3**: fused resume/checkpoint | sidecar đơn-file meta-cuối; khôi phục **bit-exact** (test mean+sigma); mismatch loud |
| 2026-11-12 | **N2**: scoreboard M45 với fused | verdict **không đổi**: cả 3 master đều B_WINS 3/5, gates lệch ≤0,04 %; phát hiện verdict cũ 4/5 đo trên master chưa-norm (F36) |
| 2026-11-12 | **N4**: E25 ramp gate cho fused | cùng core tiled (F37); splice trước hash+normalize; resume sau splice bit-equal |
| 2026-11-12 | **N5**: WCS output cho fused | seed frame đầu như tiled (F38); stamp verbatim; 5 test ghim |
| 2026-11-12 | **N6**: ADR 33 — `--engine auto` route fused default (eligible path) | gate 11× + parity 0,000 + verdict F35; suite **1432/0**; golden winsorized-sigma vẫn tiled (F39) |
| 2026-11-12 | **N7**: filters + quality weights cho fused | `--filter-*` + `--weight auto`/`--quality-from`; weighted accumulators (F40); auto-eligible mở rộng; suite **1438/0** |
| 2026-11-13 | **Điều tra band cam M33 + card S4 hybrid** | root cause R5 (per-frame color drift × dither một chiều, subset màu); FWHM 1,51× ghi R6 mở; card S4 `research_20261113/01` DRAFT |
| 2026-11-13 | **R5 fix + R4 fix** | `addscale-rgb` per-channel normalize (2 engine) + fused mixed-exposure guard; M33 thực địa band +266 → −5.8 ADU; suite **1486/0** (F42) |
| 2026-11-13 | **R6 giải quyết** | FWHM 1.51× = đo lệch (master-star 4.64 sắc hơn raw 5.43, cùng scorer); REGMODEL honest stamp; analyzer BZERO fallback; suite **1489/0** (F43) |
| 2026-11-13 | **S4 hybrid combine (b)** | fused `--combine hybrid` 3-pass moments-winsorized (clamp-to-accepted-bounds, sq-buffer repurpose, winsor-stage resume bit-exact) + `moments_winsorized_ref`; aperture flux ≥0.99× tiled-winsorized & > kappa on train-contaminated star; hybrid+weights loud-refused; 5 tests + 56 critical fused/resume/route regressions passed (F44) |
| 2026-11-13 | **P0 tự sửa** | tilt `_estimate_fwhm` → moment FWHM trừ nền (fix công thức 2.355·std/Moffat, test pin); sentinel repair test xác nhận pass; không có `QThread.terminate()` trong src — vault Nợ cập nhật (F45) |
| 2026-11-13 | **P1 sửa (S14,S18)** | stretch SP default None khớp export; cosmetic nanmedian K≤16 parity ghim `TestFastNanmedianAxis0` + comment đo (F46) |
| 2026-11-13 | **P2 R2/R3 + S10** | postprocess+calibration AtomicMemmap; fits_stack repair/finally harden; FD-capped pools + ownership re-assert; postprocess telemetry S10 (đếm+warn 1 lần) — commits `268b220`,`ca0b8a1`,`76db345`,`eb21fcc`,`d0fdb27`; full suite 1506 pass + S10 fix → 1517/0 target; (F47) |
| 2026-11-14 | **PCC nền tảng**: `0ffb34c unify offline semantics and photometry measurement core` | đưa `astrostack/photometry.py` thành contract đo sao dùng chung (aperture + annulus + flags saturated/crowded/edge); `ASTROSTACK_GAIA_OFFLINE` thống nhất nghĩa |
| 2026-11-15 | **P1 closure** (3 commit): `7c0ee70` catalog preflight + schema parity + PCC gates + provenance; `71bd774` CLI/GUI typed surface; `d8b9267` `celestial/pcc.py` → legacy | PCC có gate định lượng + provenance + fallback có nhãn; M45 đo thực địa đầu tiên (outlier 0.286, r² 0.883); 7293/7023 khi đó BLOCKED (nguyên nhân thật → card 47) |
| 2026-11-15 | **Catalogs offline-first**: `4f9c96f` RE Siril (card 41) → `01e41a0` chiến lược pack (card 42) → `bff41a1` HEALpix reader/writer → `263206e` L1 Siril pack vào `GaiaCatalogProvider` | solve/PCC chạy offline hoàn toàn sau khi cài pack (L0 vendored → L1 pack → L2 cache → L3 network) |
| 2026-11-15 | **Plate solve**: `f1c5030` B2 bounded similar-triangle matcher; `a9c1498` `solve_plate_auto` + NGC 7023 solved + L1x `xp_sampled` | có đường solve-blind dự phòng cho quad-hash; field khó mở được |
| 2026-11-15 | **Card 44 — PCC v2 engine** (`c3d4bee`) | clean-room SPCC physics: `calib/synphot.py` (XP × sensor × white point) + `calib/psf_photometry.py` + `sigma_gains` (độ bất định Siril không có); parity M45 2.2% / NGC 7023 0.6% / M33 7.5%; CLI `--pcc-engine v2` |
| 2026-11-15 | **Bench head-to-head Siril 1.4.5** (`5de51f6`, `d0b2b84`) + **card 46 scorecard** (`cf29daf`) | bằng chứng Siril SPCC crash CLI; scorecard chỗ thắng/chỗ thua |
| 2026-11-16 | **Card 47 — phán quyết PSF/sắc sai + gate toàn vẹn sao** (`937b7ce`) | Δσ(B−R)=0.000–0.040 px trên 4 field → **bác blue-bloat**; nhân tố thật = estimator (scatter giảm tới 2.9×) + white reference (swing 18% K_R); phát hiện master `NGC7293_master{,_v2,_v3}` **mất sao** (peak/sky 1.14–1.75) → `calib/star_integrity.py` gate `no_stellar_signal` + 8 test; suite **1589 passed / 23 skipped** |
| 2026-11-16 | **Card 48 — đo trọng tài cho translation registration** (probe mới `scripts/probe_registration_zerolag_20261116.py`, chưa sửa production) | 139 cặp / 10 lần chạy / 3 trường: **star-pair support** phân cách **54×** (ca hỏng ≤ 0.011 ↔ ca đúng ≥ 0.593), 53/53 bắt được với mọi `s_min` 0.10–0.55 và 0 báo nhầm; `use_origin` (cfa.py:391-405) chỉ giải thích 36/53; zero-lag amplitude **không** phân biệt được (1.00 cả ở cặp đúng); failure là **session-scale** (20 cặp consecutive đăng ký đúng 20/20) và field-dependent (Helix 1.00 ↔ M45 0.03); gate `ok/override/unreliable` đã spec, **chờ quyết định UX** |
| 2026-11-16 | **Phiên 4 — verification dữ liệu thật của gate + sửa S22** | Helix stride 25 (4 frame, tiled CPU): gate bật peak/sky **8.97**/NaN 124 ↔ gate tắt 7.82/NaN 4320; hai ca `(0,0)` sửa bằng star_map 79% & mode 77%. Phép đo lộ **S22**: `star_integrity` reduce trên mảng thô ⇒ NaN border của stack dither lớn làm `peak/sky = 0` ⇒ **từ chối oan master tốt**; sửa = finite samples + `nan_fraction` (trần 0.5) + `maximum_filter` trên `-inf`, 10 test. Đọc số cho đúng: `n_peaks` **tăng** khi đăng ký lệch (160 > 126) ⇒ không phải thước chất lượng |
| 2026-11-16 | **Card 48b — star-support gate vào production** (policy (a): từ chối frame) | Module mới `registration/support.py` (formula thuần + notice + policy) wired vào **3/4 đường registration**: tiled CPU, tiled GPU batch (cùng hàm ⇒ parity do chia sẻ implementation), drizzle v2 (raise). Provenance: `REGMETH=PHASE+SUPPORT`, HISTORY `REG nnnn support=… state=override`, **registration cache v2** (`support:null → NaN`), telemetry `registration_support`; escape `ASTROSTACK_REG_GATE=off\|warn`. 21 test `test_registration_support.py`; e2e synthetic: gate bật **49 đỉnh sao / peak-sky 4.32** ↔ gate tắt **0 đỉnh**; bug roundtrip do pin cache của `test_sentinel_repair` bắt được. **Còn mở: fused device route** (notice + `REGGATE=NOT_APPLIED`) |
| 2026-11-16 | **Phiên 5 — Card 49: gate vào fused device route + bắt quả tang S23** | Đo 77 cặp thật (5 field/stride) trước khi code: probe block-mean s=2 tol 4 px tách hai lớp **0.611…1.000 vs 0.000…0.052** (margin 12×, 0 nhầm, 0 lọt) nhưng shift nó chọn lệch tới 2.8 px ⇒ thiết kế **2 nấc**: probe quyết định, escalate về đúng gate tiled. Nghiệm thu 6 frame Helix stride 25: fused-on vs tiled **median \|Δ\| 0.000 ADU / corr 0.99999**, peak/sky 9.02 ↔ 5.56 khi tắt gate, `REGGATE=PROBE+SUPPORT`. Khi chạy A/B này phát hiện **S23**: `staged_upload` (R1, `4a275d6`) đưa mảng CuPy vào `np.ascontiguousarray` → **mọi** stack tiled-GPU device-warp chết; lọt vì test duy nhất tự skip khi GPU bận (`steam.exe`) → đã sửa + pin CPU-only. Suite **1625 passed / 23 skipped / 0 failed** |
| 2026-11-16 | **Phiên 6 — Hợp nhất vault: một backlog, một nơi** | 6 trang cùng giữ danh sách việc (`N-47d` = `P1.4` = "A") ⇒ sinh `00_Index/Roadmap — Autopilot tới ảnh đẹp hơn Siril.md` với `AP-1…AP-15` + **bảng ánh xạ ID cũ**, thêm **quy tắc 8 "Một backlog, một nơi"** vào [[Quy tắc AI đọc vault]]; Brain/Lịch sử/plan PCC/registration thay list bằng link. Audit ra phát hiện sản phẩm: autopilot **đã tồn tại** (`ai/agent.py::auto_configure`, `auto_config`+`pinned`) nhưng lái pipeline RAM, còn engine có gate+PCC thì **không có não** |
| 2026-11-16 | **Phiên 7 — AP-1: veto star-support cho đường autopilot (S24)** | `measure_translation_support` (cùng công thức + cùng `SupportGateParams`, chỉ veto không repair) gắn vào `_estimate_shift` cho **rung phase-correlation**; `reg_support`/`reg_state` vào report; xoá helper chết nuốt lỗi. A/B thật (Helix LP, `--reg-method dft`): gate off → peak/sky **1.18**, 0 đỉnh sao ↔ gate on → **13.76**, 64 đỉnh. Tự bắt lỗi: key `transform_matrix is None` làm veto thành dead code mà test vẫn xanh (fake nói dối) → key theo *rung*. Mở **AP-17/S25** (`auto_finish` chết vì ONNX thiếu CUDA EP) + doc drift VNG. Suite **1632 passed** |
| 2026-11-16 | **Phiên 8 — AP-2: card 50 + harness head-to-head Siril, có số thật** | `qc/beauty_metrics.py` (8 số, pure) + `scripts/bench_vs_siril_20261116.py` + 12 golden test; đo 4 field × 20 frame. **Kết luận: chưa vượt Siril.** Thắng `fwhm_px` 3/3 (−1.8…−3.9%), `bg_gradient_pct` 3/3, robustness (NGC 7023: Siril `atRecalcTrans: only 5 stars … require at least 6` ⇒ không ra master; ta NSTACK=20/6.1 s); thua `delta_e_sky` 3–8× → **AP-18**, `n_stars` −19…−25% → **AP-19**; `snr_per_sqrt_s` hòa. Harness tự bắt 3 lỗi phương pháp của chính nó (so plane ½ sampling với đầy sampling; gradient tuyệt đối khi hai master khác scale; "2 field" thật ra cùng 20 frame) → `bg_gradient_pct`, debayer đối xứng, `--offset` + chọn lớp exposure. Suite **1644 passed / 23 skipped / 0 failed** |

## Trạng thái hiện tại (2026-11-16)

| Hạng mục | Giá trị |
|---|---|
| HEAD commit | `e8f03b7` — `fix(cosmetic): card 53 / AP-23 — the repair gate may fix defects, never sources` (sau `9efc6a5` AP-4 M2, `fc60bf1` card 52 / AP-7) |
| Working tree | còn dirty ở `test/` sandbox, `.obsidian/`, vài vault page không thuộc phiên này; **toàn bộ `src/` `tests/` `scripts/` của phiên đã commit sạch** |
| Test (full suite `py -3.13 -m pytest -q`) | **1733 passed, 23 skipped, 0 failed** trong 686 s (2026-11-16, sau AP-23). Cặp `xfailed/xpassed` của `test_sigma_clip_global_parity` dao động theo thứ tự chạy (waiver không strict, GPU accumulation drift) |
| Plan đang theo | [[Kế hoạch PCC, WCS và plate solving]] §2.0 — P1 ≈ 3/4 (còn GUI/`cmd_spcc` v2), P4 thuật toán xong / dữ liệu chưa, P2 chưa làm. Backlog: N-47a…f + **N-48 gate = ĐÃ làm (tiled CPU/GPU + drizzle v2)**, **N-48b port fused = P0 còn lại**, N-48c handoff lớp `no_reliable` |
| Benchmark hợp lệ cho photometry | `D:/tapcode/astro_masters/ngc7293_825_star_2key.fits` (peak/sky 13.55, `n_good=763`), `M45_master_v3.fits` (39.26). **Cấm** `NGC7293_master{,_v2,_v3}.fits` (1.14–1.75) |
| Runtime | `py -3.13` |

> [!note] Mốc cũ (2026-11-13, vault maintenance)
> HEAD khi đó `14a75b6`, suite 1474→1507, tree dirty ~32 file (registration/drizzle/cfa/sentinel/fits_stack/star_recovery/ai). Toàn bộ đã được commit trong các wave 11-14→11-16.

> [!warning] Dirty tree
> Phân biệt commit state vs working tree. Trước khi hứa "đã fix/xong", luôn `git status` + test mục tiêu/full suite phù hợp.

> [!info] 2026-11-16 (phiên 10) — **AP-7 đo xong, và nó đổi luôn thứ tự ưu tiên** (card 52)
> * Module mới `registration/model.py`: estimator rotation đi trên centroid mà gate **đã trích** (0 lần đọc khung — luật Đ4), parity ≤0,019° với anchor tam giác trên 8 cặp rộng, dấu đúng 7/8 (cặp lệch là 11 s: cả hai trong nền nhiễu ~0,015°).
> * Bỏ hardcode `registration="star"` → `auto`; RAM route map về `STAR_BASED` qua `_registration_method_for_ram` nên **không đổi điểm ảnh** (F48), plan route giải qua rule.
> * Kết quả ngược kỳ vọng: `translation`+gate **thua** `star` trên mọi axis (fwhm 3,778 vs 3,427; n_stars 132 vs 162; peak/sky 10,50 vs 11,17) **tại corner smear 0,80 px**, và `AUTO` trên máy RAM mất 18 % peak/sky ⇒ ngưỡng 1,5 px vay từ support gate là **sai khái niệm** (S26), nên `SAFE_CORNER_PX=None` — từ chối chọn `translation`แทน việc chế số.
> * Lần A/B đầu của tôi **vô hiệu** vì so hai canvas khác nhau (đúng cái bẫy card 50 đã ghi); phải cắt theo `CLIPX/CLIPY/CLIPW/CLIPH` rồi mới được kết luận.
> * Hệ quả roadmap: **AP-4 giờ bị gate bởi AP-7b** (đo đường cong FWHM-vs-smear), không phải bởi "bỏ hardcode".

> [!info] 2026-11-16 (phiên 11) — **AP-4 M2: một não một ống được thực thi hóa** (card 51 §5.3)
> * `src/astrostack/pilot/run.py`: `resolve_frames` (dùng `fits_io.find_fits_files` như CLI) → `analyze` → `plan_for` → `to_stack_kwargs` → `stack_fits` → đọc header ngược → viết `<master>.plan.json`. Không nhánh, không fallback RAM: thiếu frame / key calibration sai / master không ghi ⇒ `StackError`.
> * Parity M2 đạt **bit-for-bit**: median = max |Δ| = 0,000 ADU, corr = 1,0, NaN pattern giống nhau (15 test `tests/test_pilot_run.py`).
> * Sửa tại engine vì thiếu bằng chứng: `stack_fits` ghi `STACKMTH` nhưng **không ghi gì cho `normalize`**; nay thêm `NORMALIZ` + hoist `COMBINE_HEADER_CODES` để bên kiểm toán đọc đúng bảng của bên ghi.
> * `DECISION_FIELDS`: danh sách 14 trường giờ sống ở **một** chỗ (trước đó label `registration` vs attribute `registration_model` bị lẫn — chỉ lộ ra khi in audit).
> * **S27 mở** (gate mới của AP-21): cùng plan, cùng frame, `tile_rows` 96→16 ⇒ 1503 pixel khác, **median 0,000 nhưng max 547,9 ADU**; `virtual_dither=False` bớt 43 %, `auto_exclude=False` không bớt gì, `combine=mean` **tệ hơn** (2386, max 817,6). Có test **ngược chiều** để việc sửa xong không thể lọt qua im lặng.
> * Trang module mới: [[pilot]].

> [!info] 2026-11-16 (phiên 12) — **card 53: chạy thật M2 đào ra bước sửa cosmetic ăn sao**
> * `pilot.run` trên 4 frame Helix ra master **tệ hơn** card 52 đo cùng frame ⇒ truy biến không bị test.
> * Thủ phạm: `warm_fraction` mà plan tự chọn (0,3) — fwhm +14,6 %, n_stars −50 %, peak/sky −39 %.
> * Mốc kiểm chứng: CLI default `--warm-fraction = 0,0`, và warm=0 tái hiện card 52 trong 0,3 %.
> * `recommend_config` **tăng** warm khi SNR giảm — ngược chiều (SNR thấp là lúc ngưỡng tương đối dễ vượt nhầm).
> * Roadmap: **AP-23 mở**, AP-19 re-point, **S28**; AP-4 M3 xếp sau AP-23 vì "chung thực với default sai vẫn ra ảnh sai".

> [!info] 2026-11-16 (phiên 13) — **AP-23 xong: gate sửa defect, không sửa nguồn sáng**
> * Test viết trước: `tests/test_cosmetic_star_protection.py` (11 case, **8 đỏ** trên code cũ); frame 1024² vì bug vô hình ở 64².
> * `WARM_MIN_EXCESS_SIGMA=4,0`: ngưỡng cũ 2,4 MAD **là đuôi nhiễu** (99,6 % flag có excess < 5 MAD; 1,78 % khung hình bị sửa).
> * `SPIKE_ISOLATION_RATIO=0,75`: ρ=(centre−cross)/(centre−same) = 1,0 defect vs 0,17 **nhân sao undersampled** (FWHM mosaic ~2 px). Một guard không đủ — nhiễu cũng dạng spike.
> * Một luật, **bốn bản sao** + oracle; kernel nhận literal từ constant Python (`_guard_defines()`).
> * Chặn hot gate ăn nhân sao: **peak/sky 10,33 → 17,19 (+66 %)** ngay tại warm=0 — 75 px/frame là 75 px quan trọng nhất.
> * Giá thật nói thẳng: line 1 px 0,32σ → 0,57σ, vì gate đọc vệt là cấu trúc (sentinel mới là cơ chế); số cũ là **sẹo âm** −1,18 ADU ⇒ test nay bắt buộc `resid > 0`.
> * Matrix 4 field chạy lại cả hai phía: fwhm thắng 3/3; n_stars −25 %→**−20 %** (AP-19 còn phần lớn); `delta_e_sky` không đổi ⇒ AP-18 có thủ phạm độc lập.
> * **S29**: `--reuse-siril` từng so 3 field với master Siril của field khác (temp cố định) — nay cần manifest danh tính, khớp mới dùng.
> * Mở **AP-24** (bản đồ warm từ site lặp lại, không cần dark, hợp Đ4). Full suite **1733 passed / 0 failed**.

> [!info] 2026-11-17 (phiên 17) — **AP-21 mở bằng đo (card 55)** + tôi suýt xoá mất Roadmap
> * Bản đồ lượt đọc, tất định 3 lần lặp xen kẽ: **3,01 frame-equivalents/frame** = `prepare` 1,01 + `_read_image` 1,00 + screening 1,00; equalise **+1,00** (4,01).
> * Tự hiệu đính đơn vị của chính mình: "12 reads" là **lượt gọi**, "6,0× bytes" là vì đĩa uint16 ↔ engine float32 — **một cuộc gọi không phải một lượt duyệt**.
> * **Sửa card 54**: "+92,5 ms/frame" không tái lập trên CPU (**−0,3 %**, page cache); ⇒ chỉ tiêu AP-21 là **reads/frame**, không phải ms.
> * Ba lỗi đo đạc tự bắt, mỗi cái từng sinh **kết luận sai**: dùng lại output dir (cache registration ⇒ equalise "nhanh 36 %"), lặp theo blok (run lạnh chui vào median), và walk stack loại nhầm `fits_stack.py` ⇒ mọi read gán `?`.
> * **Sự cố**: `io.open(roadmap,'w')` cắt file rồi `.write()` nổ `UnicodeEncodeError` ⇒ **Roadmap 0 byte**; cứu bằng `git checkout --` vì may vừa commit (`47d5862`). ⇒ **S32**: file tracked dùng công cụ edit; nếu script thì ghi tạm + `os.replace`; encode trước khi mở.

> [!info] 2026-11-17 (phiên 18) — **C1 đã build, đã đo, rồi REVERT**: đọc ít hơn 4× mà vẫn chậm hơn
> * Đã làm: probe BITPIX header (0,55 ms) ⇒ HDU nguyên bỏ lượt đếm finite (**chứng minh được** NaN không biểu diễn nổi); thay duyệt toàn frame bằng `read_tile_strided`.
> * Bằng chứng lẽ ra là “xong”: **max |Δ| = 0,0 trên 24.883.200 sample**, frame đen vẫn bị loại end-to-end, I/O screening 1,00 → 0,25 eq.
> * Wall nói khác: 4 cặp xen kẽ ⇒ **+2,5 % (106 ms/frame) chậm hơn**, trong dải 31,8–37,2 s. Vi mô: sequential 8,29 Mpx **24,5 ms** ↔ strided ¼ pixel **33,7 ms (1,38× chậm hơn)**, chỉ hoà ở 1/9 (18,9 ms). ⇒ **LUẬT (S33): đọc ÍT pixel ≠ đọc RẺ hơn**; strided đổi một lượt tuần tự lấy nhiều seek.
> * **Revert trọn vẹn engine** (`src/astrostack` sạch, `620526d`) — giữ thay đổi trung-tới-tồi hơn vì cột byte đẹp là tự lừa dối kiểu doctrine #8 cấm.
> * buying được thật: **C1b** là hình dạng đúng (gộp guard vào `read_green` của registration, **contiguous**, tiết kiệm cả traversal) + hai bất biến (sàng lọc trước registration; **reference = frame được giữ đầu tiên**) + C2 phải xét lại cùng lăng kính.
> * Để lại vĩnh viễn `tests/test_frame_rejection_parity.py` (5 test xanh trên HEAD): chứng minh dtype, site-exactness của strided reader, guard bắt frame đen qua `stack_fits`, guard **không oan** sky/bias/hằng-khác-đen/đen-kèm-hot.
> * Phối hợp: ba peer council đang review **zephyr** (chỉ-đọc, `.zscratch/council/*`); theo chỉ đạo user ⇒ **không import/không nối/không sửa zephyr** (đã xác minh `src/astrostack` không có `import zephyr`, 0 commit của tôi đụng nó). Scratch chuyển về `D:/tapcode/AstroStack/.zzscratch` vì **C: gần đầy**; đã dọn 1,4 GB. Suite **1809 passed / 0 failed**.

> [!info] 2026-11-17 (phiên 19) — **AP-21/C1b: guard + gate E25 gộp một lượt đọc**
> * Đo lại bằng probe đã vá (bọc mọi binding — **S34**): bản đồ "3,01 eq" của card 55 **thiếu** lượt đọc-full-frame của gate E25 (`auto_exclusion` import `read_tile` thẳng từ `fits_io`) ⇒ sự thật **4,01** eq/frame. Sau C1b: **3,01** (guard+gate = `_screen_frames._one` 1,00).
> * **C1b lệch chỗ so với plan cũ**: fold vào `read_green` (card 55 §7.3) vi phạm 2 bất biến vì `read_green` chạy SAU gate/normalize/auto-weight — frame rác lọt `M*`/reference normalize. Fold thật: một lượt đọc contiguous tại chỗ sàng lọc, verdict vẫn ra đúng vị trí ⇒ bất biến giữ nguyên.
> * Gate: **max |Δ\| = 0** — golden master A–D (`tests/test_frame_stats_pass.py`, có ca black frame đứng ĐẦU) + master 8 frame thật Helix LP giống hệt HEAD (`50b873cb…`); wall −2…−5 % trong nhiễu (4 cặp xen kẽ).
> * Nợ mới **S34**. Suite: 1832 passed; 1 fail ngoài lề = `test_perf_60x60_under_budget` (budget 2 s, đo 1,84–2,10 s trên CẢ engine cũ lẫn mới khi máy tải — flake tải).
> * **Cùng ngày, tiếp: AP-4/M3b (card 57)** — post-stack services (palette/colour/RL/deblend/auto-finish/export) thành **service cấp-file** (`integration/services.py`, một bản sao thuật toán với RAM path), `cli_advanced stack` đi qua `pilot.run` với user-flags = recommendation-override + pin; thứ chưa chuyển được **từ chối lớn trước I/O** (lucky/sigma/drizzle-scale/cfa-pattern). Kèm sửa **S25/AP-17** (fallback N2V-GPU→N2V-CPU→NL-means có tên — stack xong không chết ở auto-finish) và NaN-state cho services trên master tiled thật (measurement fill + giữ trạng thái; 393 px NaN biên làm RL/watershed chết yểu nếu bỏ qua). Test hợp đồng đảo có ghi: `test_adv_stack_method_loud` (từ chối → định tuyến, 9 combine là native), stub `test_background_rbf` dời sang seam `pilot.run.run`. Suite **1852 passed / 0 failed**.
> * **Tiếp: AP-4/M3c (card 60)** — GUI `ProcessWorker` → `pilot.run` + services: offscreen smoke ra master, panel đi qua `route_user_choices`/`PANEL_PINS` (một từ vựng với cmd_stack), calibration list → median master (phải mang header CFA — engine từ chối calibration master thiếu metadata), control chưa chuyển được từ chối lớn (cfa_pattern, catalog-assisted), `process()` chỉ preview/quality. **AP-4 M1→M3c XONG** — mọi cửa đi chung một đường. Suite **1858 passed / 0 failed**.

> [!info] 2026-11-16 (phiên 14) — **AP-4 M3a: cửa tự hành đi qua engine thật**
> * `AstroStackAgent.auto_process` → `pilot.run` → `stack_fits`; trước đó nó gọi ống RAM (S24) và **chưa từng có test**.
> * 5 test đỏ-trước-xanh-sau (stash `agent.py` để chứng minh), fixture chặn `IntegratedPipeline.process` = fail.
> * Thật 4 frame Helix LP: fwhm 3,413 · n_stars 160 · **peak/sky 18,70** vs baseline card 52 là 11,17 (**+67 %**).
> * **S31 — decided ≠ done**: sidecar ghi `finish=noise2astro` trên master chưa hề denoise, `engine=auto` trong khi fused do `cli.py:1563` dispatch ⇒ `pilot.run` chỉ tiled. Thêm `EXECUTED_LABELS`, **test suy ra danh sách** bằng cách nhiễu từng trường.
> * Hệ quả nói thẳng: M3a làm cửa agent **mất** palette/PCC/RL/deblend/finish/export ⇒ **M3b** phải nâng chúng lên service cấp-file rồi mới nối `cli_advanced`.
> * Gate star-support **trơ** khi `registration_model=star` (`REG_GATE=on|off|warn` → master giống hệt từng bit) ⇒ "all three routes are covered" chỉ đúng cho route translation; `summary()` in `gate=NOT_APPLIED(PHASE)`.
> * **S30**: `_coarse_peak` đặt guard dưới phép chia → `ZeroDivisionError` với frame phẳng/giống hệt; đã typed + 4 test. Full suite **1745 passed / 0 failed**.

> [!info] 2026-11-16 (phiên 16) — **AP-18 có thuốc: thiếu đỏ 2,1 % từ gốc, bước sửa đã có sẵn nhưng không ai bật**
> * Bác ba nghi vấn về thước trước khi tin số: ΔE **bất biến tỉ lệ** (offset như nhau → ΔE như nhau ở 1200 ADU và 0,018), gamma chỉ phóng độ lớn không đổi hạng, NaN viền **bị loại** (0 tile >0,1 %).
> * Cause: sky sensor thiếu đỏ **2,1 %** ở frame gốc (R/G=0,97922); `addscale` bù nửa; Siril chạy `calibrate -equalize_cfa` — bước **đã có trong engine** (`_equalize_cfa_gains`) nhưng **chưa cửa tự động nào bật**, và plan **hardcode False** trong đơn drizzle-v2.
> * Result: ΔE 1,243→**0,0795** (thắng Siril 4,2×), 1,739→**0,2551** (2,6×); fwhm/n_stars nguyên, snr +1…3 %; xác nhận qua **chính cửa autopilot** (`EQCFA=True`, 0,0864/0,2550).
> * Hazard tìm thấy khi soạn rule: **tắt khi `cfa_split`** (mỗi lớp Bayer là một filter — kéo về cùng mức là xóa tín hiệu) và **tắt khi có flat** (bù hai lần = bù thừa). Có test.
> * Giá: **+92,5 ms/frame (+13,1 %)** do `_estimate_frame_cfa_gains` **đọc lại cả frame** ⇒ phạm **Đ4** (AP-21 nuốt được); chặn fused + drizzle v2 ⇒ **AP-27**.
> * Phần còn = **AP-18b**: sau equalise tỉ số đã trung tính như Siril; residual là **phân tán ở biên** (B/G sd edge 0,00246 vs centre 0,00176, góc (0,7) lệch 3,6× sd) = vignetting pha sắc → cần flat hoặc sky 2-D theo kênh.
> * Sự cố của tôi: **cấp trùng ID** (AP-25/AP-26 đã tồn tại → đổi thành AP-27) và làm mất nội dung dòng AP-24 — đã hàn + checker số cột. Full suite **1747 passed / 0 failed**.

## Bước kế tiếp khả thi

> [!important] Không còn nằm ở đây
> Trang này là **biên niên sự** — chuyện đã xảy ra. Danh sách việc + thứ tự + trạng thái sống duy nhất: **[[Roadmap — Autopilot tới ảnh đẹp hơn Siril]]** (`AP-1 … AP-15`). Mọi ID cũ (`P1.4`, `N-47a…i`, `N-48b/c/e`, `N-49a`, `N-50`) đã được ánh xạ ở Roadmap §3 để không mất ý nào. Lịch sử ghi tại đây vẫn giữ nguyên.

Riêng hai ràng buộc đang áp dụng (user 2026-11-16): **CPU trước, GPU sau** (doctrine #10) và **GUI làm sau cùng** — cả hai đã đưa vào Roadmap như các mục 🔒 (`AP-12`, `AP-14`).

## Liên kết

- [[Bản đồ báo cáo và research]] · [[Bài học điều tra]] · [[Nợ kỹ thuật và rủi ro]] · [[Silent bugs và fallback]]

> [!question]- Tự kiểm tra
> 1. Ba mốc nào trong 2026-11-05 thay đổi chất lượng ảnh?
> 2. Vì sao working tree có thể dirty?
> 3. File nào bắt buộc cập nhật mỗi phiên?
