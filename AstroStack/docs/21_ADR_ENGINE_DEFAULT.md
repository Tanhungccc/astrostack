# ADR 33 — Engine default routing (fused auto-route)

Ngày: 2026-11-12 · Trạng thái: ACCEPTED · B Replace: ADR 32 (tier ladder discipline)

---

## AMENDMENT (ACCEPTED 2026-11-13) — sigma-clip auto-eligible

### Đề xuất

Cho phép `--combine sigma-clip` (kappa) trên **auto-eligible path** tương
tự mean: `--engine auto` route fused khi flag-eligible + Bayer + CUDA kể cả
khi combine = `sigma-clip`. Golden default `--combine winsorized-sigma`
**vẫn tiled** (không đổi) cho tới khi user chốt không cần winsorized-in-fused.

### Cơ sở đo được (P0.4, 2026-11-13)

| So sánh (cùng registration/normalize) | NGC7293 (200f) | NGC7023 (821f, nửa-res) |
|---|---|---|
| \|Δ\| tiled-winsorized vs fused-kappa median | **0,673 ADU** (0,06% nền) | **1,353 ADU** (0,04% nền) |
| p99 | 2,961 (= F32) | 8,246 |
| Per-star peak ratio kappa/winsorized | **0,9686** median (p10 0,927) | **0,9910** |
| Verdict (F35) | B_WINS 3/5 cả 3 master, gates ≤0,04 % | (verdict-neutral như 7293) |

Khác biệt = **estimator bản chất**: kappa LOẠI outlier (peak −3 %) vs
winsorized KẸP biên (giữ flux cạnh sáng). Đã đo, đã hiểu, verdict-neutral.
Winsorized-streaming trong fused: **không khả thi O(1)** (ADR 33 §Hệ quả);
band/segmented là implementation nặng chưa có bằng chứng chất lượng.

### Chốt 2026-11-13

ACCEPT. Route đã pin bằng 2 test (`test_engine_auto_sigma_clip_routes_fused`,
`..._non_default_iterations_tiles` — suite 1440/0). Parity gap mới phát hiện
trong đợt này (tiled loud-refuse mixed exposure, fused chưa refuse) ghi Nợ
kỹ thuật — không chặn amendment này vì nó thuộc exposure-diversity contract,
không thuộc estimator.

### Hệ quả nếu ACCEPT

- Đóng item "winsorized estimator (golden default — cần band/segmented,
  ĐANG MỞ)": không làm card band/segmented trừ khi một gate DoD fail.
- `--combine sigma-clip` + `--engine auto` → fused (tiết kiệm ~4–10× wall
  so tiled-sclip, đo 2026-11-12: 10,2 s vs 42,3 s trên 50×4K).
- Golden default winsorized-sigma tiled **không đổi** — route chỉ mở thêm
  cho sigma-clip.

### Hệ quả nếu REJECT

- Giữ nguyên ADR 33; fused sigma chỉ qua `--engine fused` tường minh.

---

## Bối cảnh

Fused engine (frame-major, card S3) đã đóng đủ hợp đồng năng lực đường tiled
default: masters + kappa-sigma (F27), normalize IKSS ≡ tiled (F29/F31, gap
2,882 → 0,000 ADU), trần frame bỏ, E25 ramp gate cùng core (F37),
resume/checkpoint bit-exact (F34), WCS output cùng `_wcs_bootstrap_seed`
(F38), header provenance đồng bộ (ENGINE/COLORORD/DEBAYER/REGMAP/VDITHER/
REG·HISTORY). Verdict scoreboard M45 không đổi (F35).

Trước ADR này, fused chỉ chạy qua `--fused-engine` (flag tường minh) — một
đường nhanh đã đo nhưng không bao giờ được chọn mặc định.

## Quyết định

1. **`--engine auto` (default)**: route fused khi invocation **fused-eligible**
   VÀ CUDA khả dụng; mọi case khác → tiled.
   - *Flag-eligible* (`_fused_unsupported(args, include_device=False)` = rỗng):
     combine `mean|sigma-clip`, registration translation, không
     drizzle/cfa-split/equalize-cfa/dark-optim/rejection-map/sentinel/
     quality-weights/filter-*/reject-saturated/star-recovery/palette/
     star-removal.
   - *Data-eligible*: frame 0 có Bayer CFA pattern (peek header — fused là
     Bayer-only; frame mono → tiled, im lặng, không phải lỗi người dùng).
   - *CUDA probe*: `device.gpu_available()` (honor `ASTROSTACK_GPU=0`). Probe
     shallow — nếu deep init fail bên trong fused → StackError loud; user
     escape bằng `--engine tiled`. Chỉ in MỘT stderr notice khi blocker duy
     nhất là thiếu CUDA (ADR-32 loud-fallback posture); flag-ineligible →
     tiled im lặng (đó là đường bình thường của golden default
     winsorized-sigma).
2. **`--engine fused`** (và legacy `--fused-engine` alias): force fused,
   loud-refuse mọi flag không hỗ trợ — refuse trước khi đọc frame nào.
3. **`--engine tiled`**: luôn tiled.
4. **Header provenance**: fused stamp `ENGINE=FUSED` + `NSTACK`; tiled giữ
   header nguyên (`NFRAMES`, không `ENGINE`).

## Bằng chứng gate (ADR-32: promotion phải đo được ≥2×)

| Gate | Số đo (2026-11-12, 50×4K `bench_siril/in`) |
|---|---|
| Speed ≥2× | fused-mean **1,80–1,90 s** warm vs tiled-mean 21,0 s ≈ **11×** (wall CLI 8,5 vs 21,0 s) |
| Parity | fused-mean ≡ tiled-mean: median/p99 **0,000 ADU** (F31) |
| Verdict | M45 20 frame: B_WINS 3/5 cả ba master, gates lệch ≤0,04 % (F35) |
| Suite | **1432 passed / 0 failed** với auto-route ON |

## Hệ quả

- Golden default `--combine winsorized-sigma` **không đổi route** (fused
  chưa có winsorized estimator — F32/§12) → vẫn tiled cho đến khi
  winsorized-streaming khả thi (đã ghi: không khả thi streaming O(1);
  cần band/segmented — OPEN).
- Dữ liệu mono (non-Bayer) tự động tiled — không cần người dùng can thiệp.
- Fused `--resume` hoạt động qua auto-route (F34 hash không đổi).
- Blast radius đã kiểm: full suite xanh; các test CLI cũ test tiled-behavior
  đã explicit `--engine tiled` hoặc dữ liệu mono/CFA-ineligible tự tile.

## Rollback

`--engine tiled` tắt route ngay không cần code change; revert code = xoá
khối auto-route trong `cli.py` (fused vẫn chạy qua `--fused-engine`).
