---
tags: [nghien-cuu, lich-su]
aliases: [Timeline, Lịch sử, Progress]
cap-nhat: 2026-11-13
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

## Trạng thái hiện tại (2026-11-13, vault maintenance)

| Hạng mục | Giá trị |
|---|---|
| HEAD commit | `14a75b6` — `fix(pcc): ASTROSTACK_GAIA_OFFLINE — sparse cache is the offline answer` |
| Working tree | **Dirty** — ~32 tracked file sửa + untracked (`.archify/`, `AstroStackCli.spec`, probe scripts...). Vùng chính: registration (phase/pipeline/gpu), drizzle, cfa, sentinel, fits_stack, star_recovery, ai/n2v, ai/onnx_denoise, tests, docs, vault obsidian |
| Test (committed, theo canon/progress 2026-11-13) | Mốc F41/F42/F46-p2/F47: 1474→1478→1507 passed / 0 failed / 23 skipped (chi tiết `docs/08_PROGRESS.md`, [[Canon — Đã chốt]]) |
| Smoke dirty tree (phiên này) | **52 passed**: `test_registration_phase`, `test_drizzle_similarity_geometry`, `test_p111_normalize`, `test_sentinel_repair`, `test_firststep_drizzle_denoise` (21.94s) |
| Canon đầy đủ | `reports/beauty_20261111/08_CANON.md` cần reconcile với F41–F47/P1/P2/S14/S18 |
| Runtime | `py -3.13` |

> [!warning] Dirty tree
> Phân biệt commit state vs working tree. Trước khi hứa "đã fix/xong", luôn `git status` + test mục tiêu/full suite phù hợp.

## Bước kế tiếp khả thi

1. **Regression mục tiêu trên dirty tree**: mở rộng smoke sang nhóm registration/stacking/fits_stack/gpu/cfa/drizzle liên quan diff; ghi pass/fail + môi trường.
2. **Triage & commit theo chủ đề**: gom registration+tests, stacking/resource/provenance, drizzle/cfa/AI, docs/vault thành commit rõ ràng sau khi có tín hiệu test đủ.
3. **Cập nhật `docs/09_HANDOFF.md`**: thay handoff stale 2026-11-07 bằng trạng thái hiện tại (HEAD, dirty tree, test gần nhất, blocker F44 exposure production probe-only, reconcile canon).
4. **Reconcile canon đầy đủ**: đồng bộ `reports/beauty_20261111/08_CANON.md` với F41–F47/P1/P2/S14/S18 (nguồn: `docs/08_PROGRESS.md`, [[2026-11-13]]).
5. **Chờ quyết định user (không tự đổi production)**: exposure strategy CLI/weighting (F44) và mọi thay đổi default behavior cần evidence + quyết định. ADR 33 amendment sigma auto-route đã ACCEPTED.

## Liên kết

- [[Bản đồ báo cáo và research]] · [[Bài học điều tra]] · [[Nợ kỹ thuật và rủi ro]] · [[Silent bugs và fallback]]

> [!question]- Tự kiểm tra
> 1. Ba mốc nào trong 2026-11-05 thay đổi chất lượng ảnh?
> 2. Vì sao working tree có thể dirty?
> 3. File nào bắt buộc cập nhật mỗi phiên?
