# Handoff — chốt phiên 2026-11-06 (cuối)

## 1. Trạng thái repo

| Hạng mục | Giá trị |
|---|---|
| Git | HEAD = `8e237eb` (sau 14 commit trong phiên); working tree chỉ còn `reports/acceptance_825/.astrostack-telemetry.jsonl` (bẩn mỗi run — bỏ qua) |
| Full suite | `py -3.13 -m pytest -q` → **854 passed / 4 skipped / 0 failed** |
| Runtime chính | `py -3.13` (numba 0.68.1, cupy-cuda12x, PySide6) |
| Hardware | Ryzen 9 8940HX (16c/32t) · RAM 15.3GB · RTX 5060 8GB |
| Lệnh cấm | `python` thường. Dùng `py -3.13` |

## 2. Chuỗi commit trong phiên (tất cả đã verify)

| Commit | Nội dung |
|---|---|
| `0e2f37b` | **P0**: CUDA sigma-clip batch-local → global two-pass (parity max\|Δ\|=0, false-rej 12.7×→1.0×) |
| `93a15a5` · `8a3b...` | Docs: CPU+GPU research + risk audit + baseline |
| `98cf238` | Cleanup: proto_*.jpg (27.4MB) |
| `edfe39a` | **Slice 1** golden-master corridor (synthetic fixtures, calibration full-chain, provenance) |
| `4931807` | **Slice 2** registration gates (G1 0.019px; canary 16/16; GPU parity 0.066px) |
| `d8f4b51` | **Sentinel Step 2+3** gate-pass (core offender scoring; residual −0.21σ; order-deterministic) |
| `b1de136` | OpenBLAS pin + registration workers cap ≤4 |
| `8ffda6d` | Numba median kernel (median 11.4×, cosmetic 2.75×) |
| `4ad3b76` | **Slices 3-4** normalize+combine + rejection gates |
| `b6e6a75` | GPU cosmetic kernel (34.6×) + fix pool-cap OOM |
| `77c02eb` · `49ab91f` | **Slice 5** star-recovery gates + fix blend flux (A=max(A_lsq,F/V); bright flux 0.731→0.909) |
| `85c963b` | **Slice 6** drizzle+denoise gates; Phase 3 prefetch negative-result (reverted) |
| `cfac53f` · `8e237eb` | GPU registration wiring tests; Slice 7 validation (parity chưa đạt → chưa đổi default) |

## 3. Kết quả đo (đáng tin)

- **Slides 1-6 gate PASS**: synthetic golden-master corridor (data model → calibration → registration → normalize/combine → rejection → star recovery → drizzle/denoise).
- Registration: G1 shift err 0.019px (60px drift 0.029); canary 16/16 sao; CPU/GPU parity ≤0.066px.
- Star recovery: vị trí 20/20; phantom 0; neighbor 5.5σ@10px aperture 0.866; bright flux median 0.909. *Còn 8/16 sao chưa blend (temporal gap gate) → min flux 0.433.*
- Rejection: CR speck mean 0.151σ; trail band −0.031σ; clean false-rej 0.1108% (theory 0.27%); CPU/GPU |Δ|=0.
- Perf: GPU cosmetic 0.0565s/frame (34.6×); GPU registration 0.157s/frame (CPU 0.898s); end-to-end 50-frame GPU stack **267.6s** (OPT-WMEAN, PHASE).
- GPU registration parity chưa đạt (max|Δ| ~1950 ADU star-core) — GPU dùng single-scale PHASE, CPU dùng hierarchical + DFT-upsampled.

## 4. User đánh giá mắt (ngày 2026-11-06)

- **S1 (mean + cfa-split, 50 frames thật) — KHÔNG ỔN** (user reject, chưa nói chi tiết).
- **Directive mới (bắt buộc)**: chỉ làm **50 frame** đến khi mọi bước xử lý ảnh xong; **mỗi bước phải dừng trình preview để user xem mắt trước khi sang bước kế**. Không tự chạy 150/825. Hiện tại đang ở S1 (validation_f50_stepwise/).
- User muốn **cập nhật lại phương pháp qua session mới** — chưa chốt phương pháp thay thế.

## 5. VẤN ĐỀ MỞ (ưu tiên cho session mới)

1. **Cập nhật phương pháp stepwise** — S1 mean/cfa-split bị reject; cần đề xuất lại (có thể xem ảnh gốc trước, điều chỉnh render/display, hoặc đổi thứ tự bước).
2. **GPU registration parity**: port hierarchical + DFT-upsampled sang GPU để đạt parity → mới đổi `--device auto` default → cuda.
3. Star-recovery còn 8/16 sao chưa blend được (temporal gap gate loại) → min aperture flux 0.433.
4. Sigma-clip divergence flagged (CPU 582 vs GPU 1 rejects tại σ=1.6) — chưa điều tra.
5. `cfa._refine_peak` / `_parabolic_offset` ValueError ở biên ảnh (chưa fix).

## 6. File mới / chưa commit

- `tests/synth/frames.py` + `tests/test_firststep_*.py` (slices 1-6) + `tests/test_sentinel_*.py` — đã commit.
- `reports/acceptance_825/validation_f50/` — 50-frame GPU stack + render + core crop (chờ mắt).
- `reports/acceptance_825/validation_f50_stepwise/` — S1_mean.fits + preview + core (bị reject).
- `reports/acceptance_825/validation_slice7/` — contact sheet CPU vs GPU.
- `reports/perf_cpu_gpu/PHASE1-4_*.md` — các kết quả benchmark.

## 7. Lệnh nhanh

```
py -3.13 -m pytest -q
PYTHONPATH=src py -3.13 -m astrostack.cli stack <frames> <out> --device cuda \
  --register-grbg --registration-model translation --combine opt_wmean \
  --star-recovery --star-recovery-detect-mode psf_fdr --overwrite --tile-mb 64
PYTHONPATH=src py -3.13 scripts/render_master.py <master.fits> <out.png> --subtract-bg 100 --stretch mtf
```

## 8. Quy ước bắt buộc

- Cập nhật `08_PROGRESS.md` mỗi phiên; không `git add` FITS; chạy full suite trước khi báo xong.
- **GPU batch check** cho mọi phương pháp mới.
- **Chỉ 50 frame** + mắt người gate mỗi bước (directive mới); không chạy 150/825 trước khi duyệt hết.
- Không chạy GPU tests trùng GPU stack.

## 9. Phiên 2026-11-06 — gate kỹ thuật speed-phase (đã commit)

- Commits: `90f2a7c` (GPU registration hierarchical), sigma-clip tight-parity tests, star-recovery doc, `e2c4d2c` (fused warp cubic order=3).
- **F50 real parity PASS**: CPU vs GPU hierarchical worst |Δ| = 0.0000 px (49 frames NGC7293) — mở khóa slice-7 blocker (GPU ≠ CPU determinants).
- **Benchmark registration thật**: CPU 1.001s/frame vs GPU 1.054s/frame → 0.9×. **Default GPU CHƯA đổi** (wall-neutral). Next: cắt GPU per-frame prep/transfer overhead (batched device prep, stream overlap, giảm D2H profile download) → re-measure bằng `probe_f50_parity.py` → target ≥3× rồi mới flip default.
- Suite: **857 pass / 0 fail / 4 skip** (py -3.13).
- Probe chuẩn: `reports/perf_cpu_gpu/probe_f50_parity.py`; gate doc: `docs/14_REGISTRATION_GATES.md` §14b.

## 10. Speed phase step 1 (2026-11-06, commit 985ec1d) — đã xong

- F50 real parity **0.0001px PASS** + speedup **2.1×** (số thật; probe cũ sai do silent-CPU-fallback artifact — đã fix pool-cap guard + probe).
- Bottleneck đã tách: cosmetic prep ~150ms/frame (networks + class stats sort-based). Batching giúp không đáng kể.
- **NEXT**: nếu muốn ≥3× để flip default GPU → fused RawKernel (1-pass sorting network cho median/MAD/cross) + selection-based class stats (est. prep 60–80ms/frame → ~3.5×). Chưa làm — chờ quyết định.
- Suite 860 pass / 0 fail. Docs 14b đã sửa số đúng.

## 11. GUI FITS viewer research (2026-11-06) — chờ session mới dùng REA

- **Đã làm (chứng cứ):** Siril 1.2.6 source (DND → open_single_image → LINEAR min/max mặc định; GTK3+Cairo LUT 8-bit; histogram lazy; AutoStretch là nút xử lý). ASIFitsView HelpDoc PDF chính thức (AUTO-STRETCH mặc định, không đổi data, auto-debayer theo header, BIN 1/2/4).
- **Quyết định chờ:** user muốn GUI AstroStack align theo 1 trong 2 (A: ASIFitsView auto-stretch ngay; B: Siril Linear + nút AutoStretch). Chưa chốt.
- **REA:** zcode registration ALIGNED (npx rea-agents@6.8.0 mcp; Ghidra 12.1.4 OK; Hopper missing) nhưng MCP KHÔNG nạp trong session này → **bắt buộc restart ZCode ở session mới để load REA tools**, rồi `open_binary` ASIFitsView (ASIStudio 1.22 setup exe trong Downloads; AppData\Local\ASIFitsView có config) nếu cần binary-level.
- **Trạng thái code:** mọi commit clean; suite 863 pass (GPU opt_wmean 3.7×, crop-margin, m_color_planes guard, plate_solve module).
