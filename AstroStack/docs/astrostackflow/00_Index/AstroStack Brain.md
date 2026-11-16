---
tags: [hub]
aliases: [AstroStack Brain, MOC AstroStack, Bộ não AstroStack]
cap-nhat: 2026-11-16
nguon: [AGENTS.md, docs/README.md, docs/10_ARCHITECTURE_TREE.md, docs/11_PIPELINE_STAGES.md, docs/08_PROGRESS.md, docs/astrostackflow/2026-11-16.md]
---

# AstroStack Brain

> [!summary] Một câu để nhớ
> AstroStack là pipeline stack ảnh thiên văn bằng Python 3.13: đọc FITS → calibrate → register → tile-stack/reject → mosaic → post-process. Hiện có **3 engine stacking song song** (gốc, tiled-GPU, fused frame-major) — đây là cả sức mạnh lẫn nợ.

> [!info] Trạng thái (cập nhật 2026-11-16, phiên 5)
> - **HEAD**: `feat(registration): card 49 — two-stage star-support gate on the fused device route` + `fix(gpu): S23` (lấy hash bằng `git log -1`; trang này không tự ghi hash của commit chứa nó).
> - **Full suite**: **1625 passed / 23 skipped / 0 failed** trong 684 s (2026-11-16, sau S22 + card 49 + S23). Chuỗi: 1589 (card 47) → 1610 (48b) → 1612 (S22) → 1625 (49 + S23).
> - **Registration gate đã phủ cả ba route**: tiled CPU, tiled GPU batch, drizzle v2 (48b) + **fused device** (49). Parity đo thật trên Helix: fused-on vs tiled median \|Δ\| **0.000 ADU**, corr 0.99999; peak/sky 9.02 ↔ 5.56 khi tắt gate.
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
5. Muốn biết đang thiếu gì? → [[Nợ kỹ thuật và rủi ro]] → [[Kiểm kê thuật toán và kế hoạch vượt Siril]]

## Bước kế tiếp khả thi (2026-11-16)

> [!todo] Ưu tiên để tiếp tục nhanh, an toàn (doctrine #10: **CPU trước — make it work, make it right — rồi mới nâng lên GPU**)
> 0. **N-50 — đóng đinh chữ "chỉ tiêu" trước tiên** (card 50): harness head-to-head với Siril CLI trên ≥3 field thật, xuất *matrix* số đo trung tính (FWHM/elongation, số sao giữ được, SNR/giây, ΔE nền, tồn dư hot/cold, gradient, artifact). Chưa có cái này thì "vượt Siril" và "tự động" đều không kiểm chứng được.
> 1. **N-47d — Auto-PCC (policy + CLI, chưa động GUI)**: hàm lõi/`cmd_spcc` tự chọn v2 khi `star_integrity.ok` + `assess_catalog_readiness` đạt, ngược lại v1 **kèm lý do** trong header (`PCCFALLBACK=`) + báo cáo. **Không** thêm bộ chọn v1/v2 cho user — selector bắt user phải biết PCC v2 tồn tại.
> 1b. **N-47h — Autopilot one-command**: một lệnh chạy hết chuỗi, mọi quyết định do policy chọn + self-check không cho xuất ảnh hỏng + báo cáo "đã chọn X vì Y". Mục tiêu thật của app; các item khác là viên gạch.
> 1c. **GUI = giai đoạn SAU** (user 2026-11-16: chỉ làm khi phần mềm đã đạt chỉ tiêu) ⇒ mọi việc liên quan `main_window.py`/30 widget xếp xuống P3, không thêm/xoá knob GUI lúc này.
> 2. **Estimator A/B trong production** (N-47a, CPU): PSF σ-chung ↔ per-channel σ ↔ aperture r=kσ; gate scatter giảm ≥1.5× và |ΔK| ≤5%; thêm flag saturation/crowding cho path v2.
> 3. **White reference thành output** (N-47b): spread `teff:6500` ↔ SED galaxy (đo 18% trên K_R) vào `sigma_gains`/provenance/UI.
> 4. **N-48c** (CPU logic): lớp `no_reliable_translation` (11/139) tự handoff sang star model + `REGSUP`/`REGSTATE` per-frame trong `status.jsonl`; A/B mạnh hơn (FWHM/aperture retention, 12-frame strided).
> 5. **P2 detector chung** (`DetectedSource` + adapters) — chưa động.
> 6. **Reconcile canon + handoff**: `reports/beauty_20261111/08_CANON.md` với F41–F47 + chuỗi card 40–49; `docs/09_HANDOFF.md` (còn ghi từ 2026-11-07) cập nhật HEAD, suite, blocker.
> 7. **Quyết định cần user (không tự đổi production)**: F44 exposure-strategy CLI/weighting vẫn probe-only; mọi default/CLI mới (mặc định engine PCC v2, estimator mới) cần evidence + quyết định. (ADR 33 amendment sigma auto-route đã ACCEPTED trong `docs/21_ADR_ENGINE_DEFAULT.md`.)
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
- [[Lịch sử và tiến trình]] · [[Chương trình 2026-11]] · [[Chương trình ảnh đẹp 2026-11]] · [[sentinel]] (Sentinel v2) · [[Kiểm kê thuật toán và kế hoạch vượt Siril]] · [[Kế hoạch PCC, WCS và plate solving]]

### 00 — Nguồn chuẩn
- [[Canon — Đã chốt]] — **nguồn duy nhất** cho số liệu, quyết định, tiêu chí

## Đã làm 2026-11-11 (phiên dựng vault)

- Quét toàn repo, đọc AGENTS, README, docs/00–15, reports/program_20261111, reports/beauty_20261111, src key modules.
- Dựng vault Obsidian: 40+ note, ~200 wikilink, 6 cụm tag màu, canvas, quy tắc AI đọc vault.
- Gom [[Canon — Đã chốt]] từ `reports/beauty_20261111/08_CANON.md` làm hub quyết định.
- Chạy `pytest --collect-only`: 1287 test collect (5,1 s).

## Trạng thái tri thức (2026-11-16)

| Vùng | Mức tin cậy | Ghi chú |
|---|---|---|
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
