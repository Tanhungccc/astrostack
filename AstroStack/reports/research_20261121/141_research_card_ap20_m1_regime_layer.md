# Card 141 — AP-20 M1: lớp đo đạc regime (regime-aware policy, phần 1/4)

Date: 2026-11-23 · Status: **M1 landed** · Roadmap: **AP-20** (mở theo
card 52 "não phải biết đang chụp loại gì rồi mới quyết" + card 95 §7:
regime smartscope là khoảng trống thị trường thật — DSPX fail nguyên session
với Dwarf 3, claim "2907 frame Seestar" chưa ai xác minh).

## 1. Phạm vi của M1 — đo, KHÔNG phán

`src/astrostack/pilot/regime.py`: **lớp đo đạc**. Nó đọc đúng thứ session đã
có sẵn (header + dict `ImageAnalyzer.analyze_files` — **0 đọc pixel mới**,
Đ4) và ghi regime như data. Nguyên tắc của card: **chỉ phân loại ở đâu đã có
rule có tên**; trục nào chưa có ngưỡng đo trên đúng regime thì giữ
`"unknown"` — đúng câu "không vay ngưỡng của Helix cho narrowband". Bảng
quyết định theo regime (M2), arbitrate khi chạy (M3), acceptance band + retry
(M4) xây trên lớp này, không dựng ngược.

## 2. Bằng chứng đo — hai session thật, cùng rig (Seestar S30 Pro)

| trục | Helix LP (2026-07-24) | M45 IRCUT (2026-08-12) | nguồn |
|---|---|---|---|
| sensor | osc_cfa (GRBG) | osc_cfa (GRBG) | `BAYERPAT` |
| band | **broadband_lp** | **broadband** | `FILTER` → `FILTER_CLASSES` |
| exposure | 10,0 s đồng nhất | 10,0 s | `EXPTIME` |
| dither | `header-claim:no` | `header-claim:no` | key `DITHERED/DITHER` — **claim, không phải đo** |
| flat/dark/bias | không / không / không | idem | analysis flags |
| noise | high_noise=True (median_snr 2,96 < 15) | idem | rule `agent.py:372` |
| crowding | 3,62 sao/Mpx | (đo tương tự) | `mean_star_count`/area — raw, chưa phân lớp |
| EQMODE | 1 (raw) | 1 (raw) | header — **cố ý chưa map** |
| field_rotation | `unknown` | `unknown` | chưa có bảng đo |
| sky_limited | `unknown` | `unknown` | data không có `READNOIS` |

`FILTER_CLASSES` là **rules-as-data** (card 95 §6.3): IRCUT/CLEAR/L → broadband;
LP/CLS/LPRO/IDAS → broadband_lp; L-EXTREME/SV220/HAOIII/ALP-T → dual_band;
HA/OIII/SII/HB → narrowband; **không có trong bảng → `unknown`**, không bao
giờ âm thầm thành "broadband". Hai filter trong một session → `mixed` (một
regime riêng).  Trung thực ba lần: `dither` mang nhãn `header-claim:` vì key
đó là lời khai của header (Seestar không có key ⇒ "absent" không bao giờ
đọc thành "measured: not dithered"); `EQMODE=1` giữ raw vì chưa có bảng đo
nghĩa; `field_rotation`/`sky_limited` = `unknown` vì thiếu đo.

## 3. Corpus loop — `(regime, plan, outcome)` trong plan.json

Mỗi run giờ ghi **`regime`** (trước) + **`outcome`** (sau) vào
`<master>.plan.json` — outcome lấy **đo sẵn có** của chain (self-check block:
fwhm/n_stars/peak_sky/sky_level/bg_gradient_pct/delta_e_sky + bản đồ
warm-site cho trục FPN + REGMETH/REGMODEL/STACKMTH/NSTACK + số frame bị
loại). `regime_key` = bucket corpus ổn định
(`osc_cfa|broadband_lp|10s|noflat|noise`) — **bỏ qua serial camera/gain**
(hai run cùng regime phải cùng bucket), đổi filter/exposure/flat là bucket
khác.  "Mỗi lần sai thành 1 golden vector" — giờ có chỗ để chứa nó.

Acceptance (product `process`, 20 frame Helix LP): regime/outcome đầy đủ
trong plan.json, `self_check_ok=true`, master **0,000000 ADU / 0 px** vs
anchor card135 (regime chỉ là metadata).  9 test: golden vector Hai session
thật, mono, unknown-never-guessed, mixed filter/exposure, claim-vs-measured,
key stability, fold_outcome, schema pin qua run thật.

## 4. Ba lỗi bị test bắt (ghi lại vì chúng là bệnh cũ)

1. Trục `dither` được **tính nhưng không trả về** (biến cục bộ rơi rụng) —
   test golden vector soi ngay.
2. `fold_outcome` thiếu `regime_key` (đặt ở caller) — gộp về một nơi.
3. Golden vector M45 truyền header M45 kèm analysis của Helix ⇒ band ra
   `broadband_lp`: input không nhất quán, không phải code sai — nhưng nó hé lộ
   đúng thứ tự ưu tiên: **filter đọc từ từng file (analysis) thắng header
   một frame**; test đã sửa theo và hành vi được ghi trong docstring.

## 5. Còn lại của AP-20

- **M2 — bảng quyết định theo regime** với ngưỡng *đã đo trên đúng regime đó*
  (ví dụ: ngưỡng cosmic/warm khác cho narrowband; combine/rejection khác cho
  session nghìn sub). Cần đo per-regime trước khi viết ngưỡng.
- **M3 — arbitrate khi chạy** (hình mẫu card 48/49/S24: rẻ để quyết, mắc để
  trả lời).
- **M4 — verify sau chạy**: master phải nằm trong acceptance band của regime;
  lệch → retry có trần (đổi registration model / chỉnh combine) rồi mới tới
  tay người.  Lớp outcome (§3) là đầu vào của acceptance band.
