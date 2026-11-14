# Handoff — 2026-11-13 (vault maintenance + continuity)

> Mục tiêu: giúp phiên sau tiếp tục nhanh. Phân biệt rõ **commit state** vs **working tree dirty**. Nguồn chi tiết: `docs/08_PROGRESS.md`, `docs/astrostackflow/2026-11-13.md`, `docs/astrostackflow/00_Index/Canon — Đã chốt.md`.

## 1) Trạng thái repo

- **HEAD (committed)**: `14a75b6` — `fix(pcc): ASTROSTACK_GAIA_OFFLINE — sparse cache is the offline answer`
- **Working tree**: **DIRTY** (chưa commit). `git status --short` cho thấy nhiều file sửa trong `AstroStack/` (README, docs/08_PROGRESS, drizzle/cfa/fits_stack/cli/gui, registration/phase+pipeline, gpu/registration_gpu, sentinel, star_recovery, ai/n2v, ai/onnx_denoise, stacking/*, utils, nhiều tests) và thay đổi vault obsidian; có untracked như `.archify/`, `AstroStackCli.spec`, `conftest_probe.py`, `docs/FILE_INVENTORY.md`, `open_3d_architecture.bat`, v.v.
- **Ý nghĩa**: kết quả test/behavior hiện tại phụ thuộc working tree; không suy ra từ HEAD.

## 2) Kiểm tra đã chạy trong phiên này (trên dirty tree)

- **52 passed** (21.94s, warnings môi trường cupy/astropy):
  - `py -3.13 -m pytest tests/test_registration_phase.py tests/test_drizzle_similarity_geometry.py tests/test_p111_normalize.py tests/test_sentinel_repair.py tests/test_firststep_drizzle_denoise.py -q`
- **Chưa chạy**: full suite, và regression rộng hơn cho toàn bộ diff (registration/stacking/gpu/fits_stack/cfa/sentinel/AI paths).

## 3) Mốc gần nhất (committed / ghi nhận theo progress+canon)

- **P0.2c/F41–F42**: star-triangle affine out-of-core + out-of-core star-sign contract + two-key registration guard `(model, method)`; `star` identity fail fast. (1474→1478/0 theo progress)
- **R6/F43**: FWHM master 1.51× raw trên NGC7293 resolved là measurement artifact (epoch/exposure khác), không phải regression registration/downsample.
- **F44**: exposure strategy helper/probe done, **CLI/production chưa đổi** (probe-only).
- **F45/P1.11 + P1.12**: per-channel normalize RGB (CPU) + GPU parity path work.
- **P2 R1/R2/R3/S10 + F47**: pinned-staging upload pool (R1), `_ManagedMask`/`_ManagedCudaMask` RAII + leak regression (R2/F47), FD-budget caps + write-site ownership assert (R3), telemetry write-failure loud/count (S10). Canon/progress ghi **1507 passed / 0 failed / 23 skipped** tại mốc commit tương ứng.
- **S14/S18/F46**: `stretch_to_8bit` SP=None auto sky (khớp export) + cosmetic nanmedian-axis0 gate K≤16 parity.
- **ADR 33 amendment ACCEPTED (2026-11-13)**: `--combine sigma` auto-route fused (`docs/21_ADR_ENGINE_DEFAULT.md`).
- **Corpus P0.5**: tiêu chí định tính đo được + 3 master/QA artifacts (NGC7023 821, M33 987) phục vụ review/consensus (ADR 32 context).

## 4) Vault (neural brain / `docs/astrostackflow`) đã cập nhật phiên này

- `00_Index/AstroStack Brain.md`: HEAD/dirty state, smoke 52-test, next steps, tri thức cập nhật.
- `00_Index/Canon — Đã chốt.md`: cap-nhat 2026-11-13, dedupe/sửa xung đột F-id (F41–F47 block), tóm tắt "chưa chốt" hiện tại.
- `60_Research/Lịch sử và tiến trình.md`: trạng thái hiện tại + bước kế tiếp khả thi.
- `10_Architecture/Fused engine (frame-major).md`: sigma auto-route (ADR 33 accepted), provenance/RAII/N7 context.
- `60_Research/Kiểm kê thuật toán và kế hoạch vượt Siril.md`: cập nhật trạng thái P0/P1/P2/P3 theo tiến độ đã ghi nhận.
- `50_Lessons/Nợ kỹ thuật và rủi ro.md`: cap-nhat (nội dung R4–R6 đã có trạng thái giải quyết trong note).

## 5) Bước kế tiếp khả thi (đề xuất)

1. **Regression mục tiêu trên dirty tree** (ưu tiên cao): chạy nhóm tests bao phủ diff chính, ví dụ registration/stacking/fits_stack/gpu-guarded/drizzle/cfa/sentinel; ghi kết quả + môi trường. Mở rộng dần đến full suite nếu cần trước commit.
2. **Triage & tách commit theo chủ đề**: (a) registration + guard/tests, (b) stacking/resource/provenance/RAII, (c) drizzle/cfa/similarity/AI paths, (d) docs/vault/scripts. Tránh commit hỗn hợp khó review.
3. **Reconcile canon đầy đủ**: đồng bộ `reports/beauty_20261111/08_CANON.md` với F41–F47, P1/P2, S14/S18, ADR notes (nguồn: `docs/08_PROGRESS.md`, daily 2026-11-13, vault canon).
4. **Không tự đổi production mà không quyết định**: F44 exposure strategy CLI/weighting vẫn probe-only; bất kỳ thay đổi default behavior/CLI/acceptance criteria cần evidence và xác nhận.

## 6) Lưu ý kỷ luật

- Theo `AGENTS.md` / vault rules: phân biệt LOCKED vs PROVISIONAL; không claim "vượt Siril" hay "fixed" nếu chưa có bằng chứng/A-B phù hợp.
- Dirty tree lớn: luôn kiểm tra `git diff --stat`, `git status`, và test liên quan trước khi kết luận.
