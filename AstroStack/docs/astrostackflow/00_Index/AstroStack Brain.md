---
tags: [hub]
aliases: [AstroStack Brain, MOC AstroStack, Bộ não AstroStack]
cap-nhat: 2026-11-13
nguon: [AGENTS.md, docs/README.md, docs/10_ARCHITECTURE_TREE.md, docs/11_PIPELINE_STAGES.md, docs/08_PROGRESS.md, docs/astrostackflow/2026-11-13.md]
---

# AstroStack Brain

> [!summary] Một câu để nhớ
> AstroStack là pipeline stack ảnh thiên văn bằng Python 3.13: đọc FITS → calibrate → register → tile-stack/reject → mosaic → post-process. Hiện có **3 engine stacking song song** (gốc, tiled-GPU, fused frame-major) — đây là cả sức mạnh lẫn nợ.

> [!info] Trạng thái (cập nhật 2026-11-13, vault maintenance)
> - **HEAD commit**: `14a75b6 fix(pcc): ASTROSTACK_GAIA_OFFLINE — sparse cache is the offline answer` (repo `AstroStack/`).
> - **Working tree dirty**: nhiều thay đổi chưa commit (registration/phase + pipeline, gpu/registration_gpu, drizzle, cfa, sentinel, fits_stack, star_recovery, AI denoise paths, tests, docs/vault, scripts) — **không coi là trạng thái đã verify toàn bộ**.
> - **Test (committed, theo canon/progress gần nhất)**: F47/R2 tail ghi `1507 passed / 0 failed / 23 skipped` tại thời điểm commit tương ứng; `docs/08_PROGRESS.md` ghi các mốc 1478–1507/0 trong phiên 2026-11-13.
> - **Smoke có mục tiêu trên dirty tree (phiên này, 2026-11-13)**: `tests/test_registration_phase.py tests/test_drizzle_similarity_geometry.py tests/test_p111_normalize.py tests/test_sentinel_repair.py tests/test_firststep_drizzle_denoise.py` → **52 passed**.
> - Xem [[Lịch sử và tiến trình]] và "Bước kế tiếp khả thi" bên dưới.

## Bắt đầu nhanh

1. [[Welcome]] → [[Kiến trúc tổng quan]] → [[Các lệnh thường dùng]]
2. Muốn hiểu một quyết định? → [[Canon — Đã chốt]] và `docs/08_PROGRESS.md`
3. Muốn biết lịch sử? → [[Lịch sử và tiến trình]] và daily notes [[2026-11-13]], [[2026-11-12]]
4. Muốn sửa bug? → [[Coding doctrine]] → [[Bài học điều tra]]
5. Muốn biết đang thiếu gì? → [[Nợ kỹ thuật và rủi ro]] → [[Kiểm kê thuật toán và kế hoạch vượt Siril]]

## Bước kế tiếp khả thi (2026-11-13)

> [!todo] Ưu tiên để tiếp tục nhanh, an toàn
> 1. **Ổn định dirty tree**: chạy regression rộng hơn cho vùng đã sửa (registration/stacking/gpu/drizzle/cfa/sentinel/fits_stack/tests liên quan) và ghi kết quả; sau đó tách commit theo chủ đề thay vì một commit lớn mù mờ.
> 2. **Làm mới handoff thực thi**: cập nhật `AstroStack/docs/09_HANDOFF.md` (đang stale từ 2026-11-07) với HEAD, dirty tree, smoke/test gần nhất, và blocker/decision points.
> 3. **Đồng bộ canon đầy đủ**: `AstroStack/reports/beauty_20261111/08_CANON.md` chưa phản ánh đầy đủ F41–F47/P1/P2/S14/S18 như vault canon/progress — cần reconcile khi chốt phiên.
> 4. **Quyết định cần user (không tự đổi production)**: F44 exposure-strategy CLI/weighting vẫn probe-only; mọi thay đổi default/CLI cần evidence + quyết định. (ADR 33 amendment sigma auto-route đã ACCEPTED trong `docs/21_ADR_ENGINE_DEFAULT.md`.)

## Bản đồ tri thức

### 10 — Kiến trúc
- [[Kiến trúc tổng quan]] — luồng từ CLI đến master stack
- [[Fused engine (frame-major)]] — engine mới, O(1) RAM
- [[Hai chế độ stacking]] — per-channel RGB vs CFA mosaic
- [[Luồng dữ liệu I/O]] — FITS, Zarr cache, memory-mapped
- [[Drizzle]] — drizzle integration v2, trajectory, GPU/CPU parity, canvas
- [[Dependency graph modules]] — phụ thuộc giữa các package

### 20 — Module
- [[CLI stack]] · [[CLI subcommands]] · [[GUI]] · [[ASIFitsView]] · [[Registration]] · [[Stacking]] · [[Quality]] · [[Mosaic]] · [[Post-processing]] · [[PCC]] · [[Plate solve]] · [[BGE và photometric]] · [[Sentinel module]] · [[Alcyone]] · [[Config và logging]]

### 30 — Thuật toán
- [[Drizzle integration]] · [[Winsorized sigma clip]] · [[Local normalization]] · [[Phase correlation]] · [[Quality metrics]] · [[DBE]] · [[SPCC]] · [[Deconvolution]]

### 40 — Vận hành
- [[Các lệnh thường dùng]] · [[Chạy test]] · [[Benchmark]] · [[Môi trường build]]

### 50 — Bài học
- [[Coding doctrine]] · [[Silent bugs và fallback]] · [[Bài học điều tra]] · [[Nợ kỹ thuật và rủi ro]]

### 60 — Nghiên cứu
- [[Lịch sử và tiến trình]] · [[Chương trình 2026-11]] · [[Chương trình ảnh đẹp 2026-11]] · [[Sentinel v2]] · [[Beat Siril — tham vọng]] · [[Kiểm kê thuật toán và kế hoạch vượt Siril]]

### 00 — Nguồn chuẩn
- [[Canon — Đã chốt]] — **nguồn duy nhất** cho số liệu, quyết định, tiêu chí

## Đã làm 2026-11-11 (phiên dựng vault)

- Quét toàn repo, đọc AGENTS, README, docs/00–15, reports/program_20261111, reports/beauty_20261111, src key modules.
- Dựng vault Obsidian: 40+ note, ~200 wikilink, 6 cụm tag màu, canvas, quy tắc AI đọc vault.
- Gom [[Canon — Đã chốt]] từ `reports/beauty_20261111/08_CANON.md` làm hub quyết định.
- Chạy `pytest --collect-only`: 1287 test collect (5,1 s).

## Trạng thái tri thức (2026-11-13)

| Vùng | Mức tin cậy | Ghi chú |
|---|---|---|
| Kiến trúc / data flow | Cao | đọc từ mã + docs có nguồn |
| Stacking core / tiled | Cao | parity/benchmark liên tục; pool FD-cap + provenance/RAII hardening (P2 2026-11-13) |
| Fused engine | Cao vừa → cao dần | mean+sigma auto-route (ADR 33 accepted), parity winsorized/kappa-sigma/splice, provenance + mask RAII; nhiều fix normalization/exposure guard — theo dõi edge cases data thật |
| Registration | Cao vừa (đang biến động) | 2026-11-13: P0.2c star-triangle affine out-of-core, star-sign/two-key guard, vector hoá P0; working tree dirty có thêm thay đổi `phase.py`/`pipeline.py`/`registration_gpu.py` — cần regression/commit rõ |
| Drizzle v2 CPU/GPU | Trung bình–cao | similarity fixed, CUDA scatter, CPU kernel mean/median/`--drizzle-kernel`, acceptance 825 NGC7293; A/B data thật rộng hơn vẫn hữu ích |
| Post-process | Cao | nhiều fix + S14/S18 + telemetry loud (S10) |
| Sentinel / Alcyone | Trung bình–thấp | nhiều WIP, xem [[Nợ kỹ thuật và rủi ro]] |

> [!tip] Cập nhật lần cuối
> Vault tạo 2026-11-11. 2026-11-12: drizzle/canvas, audit + [[Kiểm kê thuật toán và kế hoạch vượt Siril]], canon/fused/registration updates. 2026-11-13: P0.2c/F41–F45, R6/F43, P2 R1/R2/R3/S10 + F47, S14/S18, ADR33 sigma auto-route accepted; corpus P0.5 artifacts + ADR 32/33 context. **Bảo trì vault (các phiên)**: Brain/Canon/Lịch sử/Fused/Kiểm kê/Nợ kỹ thuật đã được cập nhật theo HEAD `14a75b6` + dirty working tree + smoke 52-test; phiên bảo trì tiếp theo đã rà soát `nguon`/phân loại các file hiện tại và cập nhật [[Bản đồ báo cáo và research]], [[Bản đồ module]] để nối rõ `reports/` (beauty/program/audit/acceptance/validation/cards), docs hiện hành (`08_PROGRESS`, `09_HANDOFF`, ADR/gates) và module stacking/drizzle/fused vào bộ não. Full suite dirty-tree gần nhất: `1510 passed, 3 failed, 23 skipped` (`tests/test_sigma_clip_global_parity.py`, CUDA parity/determinism) — cần triage trước claim commit-ready.

> [!warning] Đừng tin trí nhớ, hãy tin mã
> Mọi note ở đây là bản đồ, không phải bản sao. Trước khi sửa code, mở đúng file và đọc lại — trạng thái có thể đã trôi so với note.
