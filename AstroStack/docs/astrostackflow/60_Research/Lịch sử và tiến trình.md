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

## Trạng thái hiện tại (2026-11-16)

| Hạng mục | Giá trị |
|---|---|
| HEAD commit | `eff2481` — `feat(registration): card 48b — star-support gate in production` (sau `a95d4a0` card 48 measure, `efa4bf8` vault reconcile) |
| Working tree | còn dirty ở `test/` sandbox, `.obsidian/`, vài vault page không thuộc phiên này; **toàn bộ `src/` `tests/` `scripts/` của phiên đã commit sạch** |
| Test (full suite `py -3.13 -m pytest -q`) | **1610 passed, 23 skipped, 0 failed** trong 636 s (2026-11-16, sau card 48b). Cặp `xfailed/xpassed` của `test_sigma_clip_global_parity` dao động theo thứ tự chạy (waiver không strict, GPU accumulation drift) |
| Plan đang theo | [[Kế hoạch PCC, WCS và plate solving]] §2.0 — P1 ≈ 3/4 (còn GUI/`cmd_spcc` v2), P4 thuật toán xong / dữ liệu chưa, P2 chưa làm. Backlog: N-47a…f + **N-48 gate = ĐÃ làm (tiled CPU/GPU + drizzle v2)**, **N-48b port fused = P0 còn lại**, N-48c handoff lớp `no_reliable` |
| Benchmark hợp lệ cho photometry | `D:/tapcode/astro_masters/ngc7293_825_star_2key.fits` (peak/sky 13.55, `n_good=763`), `M45_master_v3.fits` (39.26). **Cấm** `NGC7293_master{,_v2,_v3}.fits` (1.14–1.75) |
| Runtime | `py -3.13` |

> [!note] Mốc cũ (2026-11-13, vault maintenance)
> HEAD khi đó `14a75b6`, suite 1474→1507, tree dirty ~32 file (registration/drizzle/cfa/sentinel/fits_stack/star_recovery/ai). Toàn bộ đã được commit trong các wave 11-14→11-16.

> [!warning] Dirty tree
> Phân biệt commit state vs working tree. Trước khi hứa "đã fix/xong", luôn `git status` + test mục tiêu/full suite phù hợp.

## Bước kế tiếp khả thi

Theo doctrine #10 — **CPU trước (make it work → make it right), GPU sau (make it fast)** — nên hai mục GPU-bound xếp xuống cuối cùng.

1. **Đóng nốt P1.4** (N-47d, thuần CPU): GUI + `cli_advanced.cmd_spcc` chọn engine v1/v2 và hiển thị `fallback_reason`; hiện chỉ CLI `color-calibrate --pcc-engine v2` đi tới v2.
2. **Estimator A/B trong production** (N-47a): PSF σ-chung ↔ aperture r=kσ ↔ hybrid; gate scatter giảm ≥1.5× và \|ΔK\| ≤5%; chưa chứng minh parity thì không merge engine (doctrine #7).
3. **White reference thành output** (N-47b) + **chromatism guardrail** (N-47c): ghi spread `teff:6500` vs SED galaxy vào `sigma_gains`/provenance; flag khi \|Δσ\|>0.15 px.
4. **N-48c**: lớp `no_reliable_translation` (11/139) tự handoff sang star model + `REGSUP`/`REGSTATE` per-frame trong `status.jsonl`; A/B mạnh hơn cho registration (FWHM/aperture retention, 12-frame strided).
5. **P2 detector chung** (kế hoạch gốc, chưa làm): `DetectedSource` contract + adapters cho `quality.star_detection` / `registration.star_alignment` / `detection.source_extraction`.
6. **Vệ sinh dữ liệu/API** (N-47e, N-47f): làm hợp đồng `PROFILES_DIR`/`ASTROSTACK_SENSOR_PROFILES` cho profile & whiteref short-name (thư mục mặc định `data/calib/sensor_profiles` chưa tồn tại — bench đang phải dẫn đường dẫn đầy đủ); sửa `synphot.load_sensor_profile` (key `RED/GREEN/BLUE`, tên "sensor×filter" vs giá trị); chạy lại Siril head-to-head trên master sạch Helix.
7. Reconcile `reports/beauty_20261111/08_CANON.md` với F41–F47 + các mục 11-14→11-16.
8. **Tạm xếp sau — chờ GPU rảnh (vẫn mở, chưa xong)**: **N-49a** nghiệm thu gate fused trên ≥16 frame (budget card 49 §9 — mới 6 frame, perf sweep lại chạy song song pytest); và chạy lại `test_fused_warp_parity.py` để đóng S23 bằng bằng chứng GPU (pin CPU-only mới chỉ chứng minh `staged_upload`). Chấp nhận xếp sau vì đường CPU **đã đủ và đã đúng**: `--engine auto` trên máy không CUDA → tiled (không bao giờ từ chối), gate phủ tiled CPU + drizzle v2, mọi quyết định card 49 đo trên CPU, 30 test gate chạy không cần GPU. fused chỉ là fast path — thiếu nó mất tốc độ, không mất kết quả đúng.

## Liên kết

- [[Bản đồ báo cáo và research]] · [[Bài học điều tra]] · [[Nợ kỹ thuật và rủi ro]] · [[Silent bugs và fallback]]

> [!question]- Tự kiểm tra
> 1. Ba mốc nào trong 2026-11-05 thay đổi chất lượng ảnh?
> 2. Vì sao working tree có thể dirty?
> 3. File nào bắt buộc cập nhật mỗi phiên?
