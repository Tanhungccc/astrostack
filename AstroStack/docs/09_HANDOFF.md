# Handoff — BÁO CÁO CHỐT PHIÊN 2026-11-07 (cho user xác nhận)

> Báo cáo consolidated toàn phiên: **display ASIFitsView-alignment + MCP installs +
> star-quality research wave + cards**. Mọi con số đều đo/verified, nguồn ghi trong từng mục.

## 0. Trạng thái repo

| Hạng mục | Giá trị |
|---|---|
| Git | HEAD ~`3c19f7b`; **working tree CHƯA commit** — chứa work của nhiều session AI song song (display của tôi + P0/PR1-5 của session khác đã report DONE 910 tests). **Chờ user đồng bộ rồi commit** |
| Tests (phần tôi) | `test_preview.py` 18/18 + `test_gui_status.py` — **33/33 pass** (run cuối); test dft từng fail do edits concurrent — đã xanh sau khi session kia sửa |
| Runtime | `py -3.13` (numba, cupy-cuda12x RTX 5060, PySide6) — lệnh cấm `python` |
| Environment | MCP mới: `arxiv`, `env-doctor`, `duckdb` (đã register `~/.zcode/cli/config.json`, JSON validated, **cần restart ZCode để load tools**) |

## 1. Phần A — Display pipeline (ASIFitsView-aligned) — TRẠNG THÁI CUỐI

### 1.1 Hành trình (4 vòng user phản hồi — bài học đã chốt thành 7 rules STANDING)
Đốm trắng (white point p99.9 clip hot pixel) → fix p99.99 → stats panel (phát hiện bug
`ndarray` không có `__dict__` — mọi setattr im lặng fail từ trước, GUI re-read FITS mỗi render
→ cache per-file) → REA ASIFitsView nhiều vòng (4 lần sửa: domain raw, dấu black, byte-config,
**12-bit ×16 scaling**) → **verify bằng cách chạy thật app + log runtime + screenshot** →
side-by-side khớp.

### 1.2 Mô hình display ASIFitsView (REA + runtime-log VERIFIED)
```
debayer → gray-world AWB (R,B scale về mean G) → histogram 4096-bin (exclude bin 0)
→ median + 1.4826·MAD → black = median − 2.8σ → midtones GIẢI MTF để median → screen 0.15
(m = 0.85t/(0.7t+0.15)) → white = full scale → LUT 65536 → >>8 screen (linear, no gamma)
```
- **On-open CÓ auto-stretch + AWB** — chứng cứ: runtime log `autoStretch minValue 18659 /
  midValue 29244` = (median−2.8σ)·16 với median_raw 1301 → **data 12-bit được scale ×16**
  (white hiệu dụng 4096, không phải 65535). File sáng (avg 22743) cũng 12-bit scaled.
- Tilt của ASIF: 4 quadrant + center zone, stat = mean top-75%, ≥21 sao,
  arrow `d_k = R·(1+(q_k−q̄)/q̄)` — không arcmin. **"Aberration detection" = 9 crop
  visual, KHÔNG thuật toán** → AstroStack vượt được.
- `convertRaw16ToRaw8` = `>>8` thuần (không gamma); Reset stretch = linear identity {0,0.5,1}.

### 1.3 Đã ship trong AstroStack
- **Modes**: `auto` (default = AWB + autoStretch + 12-bit×16) · `native` (linear >>8) ·
  `manual` (2 slider %lo/%hi) · `linear` · `ghs` — + checkboxes **Mono**, **Auto-WB**
- **Stats panel**: min/max/avg/std per R-G-B/L dưới histogram (kiểu ASIF), cache per-file
- Fix cũ giữ nguyên: white-point display (7068→191 px clip), export path giữ 99.9 (test ghim)
- **Evidence**: `reports/preview_speckle/side_by_side_live.png` (cùng file 051941: AstroStack
  vs ASIFitsView LIVE — khớp mây/nền/sky 69 vs 60), `native_vs_auto_m45.png`,
  `speckle_before_after.png`, `modes_*.png`

## 2. Phần B — MCP installs (ngoài repo)

| Server | Điểm | Trạng thái |
|---|---|---|
| `arxiv` (0.8.2) | 5/5 research-card payoff (BibTeX/LaTeX/citation graph) | ✅ probe OK, registered |
| `env-doctor` (1.30.0) | CUDA12/RTX5060 diagnostics | ✅ probe OK, registered |
| `duckdb` (0.1.0) | SQL trên benchmark CSV/Parquet | ✅ probe OK, registered |
| craft-anything | KHÔNG cài (user chọn) — verdict đã ghi memory | — |

## 3. Phần C — Star-quality research wave (`reports/research_20261107/`, 3/3 digests + 3 cards)

| Digest | Nội dung | Kết luận chính |
|---|---|---|
| 41 ✅ | astrometry.net (C source thật, local copy `_src/`) | simplexy constants (dpsf=1.0/plim=8/saddle=5σ); **negative: detection KHÔNG có PSF fit**; borrow dsigma pair-diff noise + saddle deblend + **log-odds Bayes verify** plate-solve + dmedsmooth (10× rẻ); SKIP index-files |
| 42 ✅ | Star size (siril/ASTAP/DSS/nightlight/astra_lite — file:line) | 3 họ size chỉ trùng khi Gaussian; Moffat β≤2.5 moment phân kỳ → HFR gravity-center + aperture cut; weight chuẩn `n·snr/HFR²`; **phát hiện `quality/tilt.py:_estimate_fwhm` SAI** (2.355·std) |
| 43 ✅ | REA tilt/aberration (decompile-verified) | xem §1.2 — aberration = visual-only |

**Cards viết xong (chờ duyệt):** `44_research_card_hfr_core.md` (item 17) ·
`45_research_card_tilt_aberration.md` (item 18) · `46_research_card_simplexy_annotation.md`
(item 19) — đủ 11 sections: domain contract, golden tests, perf budget, fallback loud,
open questions gắn gate (cần đo frames50).

**PLAN/REPORT đã cập nhật**: `BUILD_PLAN_FROM_SCRATCH.md` §2.11 amended + build order items
17-19; `docs/08_PROGRESS.md` rows; `INDEX.md` đầy đủ.

## 4. Phần D — Tự kiểm điểm (STANDING memory `hard-topic-investigation-lessons.md`)

7 rules rút từ 4 vòng sai: (1) domain contract trước công thức, (2) runtime log > decompile,
(3) mỗi assumption 1 falsification observable, (4) cấm tự vệ bằng số sinh từ model bị nghi,
(5) DONE = side-by-side tham chiếu thật, (6) test tolerance = precision phương pháp,
(7) capture vệ sinh (đã xóa 1 file chụp trúng browser cá nhân).

## 5. Files thay đổi (phần display của phiên này — chưa commit)

- `src/astrostack/preview.py` — white-point, `channel_stats`, `asif_*` (params/LUT/render),
  modes auto/native/manual, stats cache helpers
- `src/astrostack/stretch.py` — `shadows_value`/`highlights_value` explicit (export giữ 99.9)
- `src/astrostack/gui/main_window.py` — combo modes, Mono/Auto-WB checkboxes, manual %lo/%hi,
  stats label + `_load_linear_meta` cache, reset
- `src/astrostack/gui/post_worker.py` — passthrough mono/awb/manual
- `tests/test_preview.py` — 18 tests (7 mới: white-point pin, export-default pin,
  channel_stats, midtones golden, params golden, LUT monotonic, 12-bit window, native >>8,
  AWB neutralize)
- `docs/08_PROGRESS.md`, `BUILD_PLAN_FROM_SCRATCH.md`, `docs/09_HANDOFF.md` (file này)
- `reports/preview_speckle/*` (8 PNG evidence), `reports/research_20261107/*` (digests+cards)
- Ngoài repo: `~/.zcode/cli/config.json` (+3 MCP), `~/AppData/.../memory/*` (4 memory files)

## 6. CHỜ USER XÁC NHẬN (3 quyết định)

1. **COMMIT**: display work (preview/stretch/gui/tests/docs) — tree còn trộn work session
   khác (P0/PR1-5 đã report 910 tests). Đề xuất: commit riêng phần display của tôi
   sau khi session kia commit phần của họ, hoặc user gộp 1 commit.
2. **CARDS 44/45/46**: duyệt (hoặc sửa) → thứ tự code đề xuất 44 → 45 → 46.
3. **RESTART ZCode** để load 3 MCP mới.

## 7. Parked / chưa pin (không chặn)

- Vị trí phép ×16 trong code ASIF (nghi `runDeBayer` RAW16 wrapper FUN_180012020) — hành vi
  đã khớp render thật.
- AWB channel-mapping: gray-world R,B→G là assumption chuẩn khớp stats (3 avg bằng nhau) —
  pin byte cần decompile `runAutoWhiteBalance` (chỉ làm nếu so màu lệch).
- `getStretchParams_seestar` biến thể tồn tại trong DLL, exe đường display không dùng —
  đã ghi, chưa đào.
- ASIFitsView app đang mở trên desktop (PID 4940) — user tự đóng khi thấy phù hợp.
