# Card 140 — AP-31(a): estimate trước run + confidence học từ lịch sử cục bộ

Date: 2026-11-23 · Status: **landed** · Closes **AP-31** (both parts — (b)
provenance = card 139).  Mẫu: DSPX card 95 §6.1.

## 1. Cái gì đã mọc

`src/astrostack/pilot/estimate.py` — pure core + một file lịch sử nhỏ:

- **Status line trước khi bấm Start**: `Estimate: 20 frames -> ~42 s (10 %
  confident), ~1029 MB RAM, ~203 MB disk` (kèm tag `[STREAMED]` khi nhu cầu
  > ¾ free RAM — đúng luật card 95 §6.1).
- **Model, mọi hằng số có nguồn** (doctrine #9):
  `wall = (6.6 + n×1.25 + out_mpx×1.218) × scale` — FIXED 6.6 s từ
  `docs/21_ADR_ENGINE_DEFAULT.md:92`, hai hệ số còn lại giải từ phase map
  card 134 (41.7 s = 6.6 + 20×1.25 + 8.29×1.218; services nằm trong MPX).
  `need_ram = frame_px×112 + out_px×12` (card 132: 28× float32 cho MỘT
  full-frame call + master float32 (3,H,W)).  `disk = out_px×12 ×(1 hoặc 2
  finish copy) + 4 MB pad`.
- **Confidence đúng spec từng chữ**: seed 10 %, +10 % mỗi run được đếm,
  **100 % chỉ sau 10 run** và 5 run cuối phải lệch ≤10 % (khi chưa đủ 10 run
  trần là 0.90).  Run hủy/lỗi/<5 s **không được đếm**.  `scale =
  median(actual/predicted)` kẹp [0.25, 4.0] — đây là phần "dạy máy này nhanh
  cỡ nào".
- **Lịch sử**: 200 run cuối, một file nhỏ `~/.astrostack/run_history.json`
  (đúng convention user-state sẵn có: `models/`, `gaia_cache/`), override qua
  `ASTROSTACK_RUN_HISTORY`.  Ghi **atomic** (os.replace — S32) và **không bao
  giờ làm chết run**: lỗi ghi trả token `HISTORY-SKIP(<loại>)` vào audit
  (đúng luật "report must never kill run").

Nối vào `pilot.run`: estimate hiện TRƯỚC engine (`_report` 1 %), actuals
(wall/peak RAM/master MB/error %/history note) ghi SAU, cả hai vào
`<master>.plan.json` — audit không bao giờ chỉ có lời hứa.

## 2. Acceptance (20-frame Helix LP, cửa `process`)

Run 1 (lịch sử rỗng): estimate 41.7 s @10 % → actual 60.4 s (+44.9 %),
`history: ok`, mẫu ghi vào file.  Run 2: estimate **60 s @20 %** (scale 1.449
tự học) → actual 33.6 s (−44.3 %).  Master **0.000000 ADU / 0 px** vs anchor
card135 (provenance chỉ là metadata).  `peak_ram_mb` đo được 3357 MB.

Hai run liên tiếp lệch nhau 1.8× là **machine noise thật** (peer load, lớp
đã biết ở cards 103/117/126 — một phép đo wall đơn lẻ có thể lệch 2×); thang
confidence sinh ra để nói đúng điều đó: 20 % = "máy này tôi mới thấy 2 run và
chúng nó bất đồng".  Không bịa số mượt hơn.

## 3. Ba con bọ trong lúc nối (đều có test ghim)

1. `save_history` rơi `.tmp` khi `os.replace` fail (mục tiêu là thư mục) —
   test bắt được, giờ dọn `.tmp` trong except.
2. `peak_ram_mb` trả **None âm thầm** trên Windows hai lần: (a) sai số classic
   `GetCurrentProcess()` pseudo-handle `(HANDLE)-1` bị ctypes truncate khi
   thiếu `restype=c_void_p`, (b) thiếu `argtypes` ⇒ `OverflowError: int too
   long to convert`.  Cả hai nằm trong `except: return None` — con bọ thứ ba
   chính là sự im lặng đó; test ghim `peak_ram_mb > 0` (S23: contract cần pin
   chạy được bằng CPU).
3. Tên biến `engine_facts` (keyword của RunResult) vs `facts` (biến cục bộ)
   ⇒ NameError nuốt trong except — sửa, và actuals giờ luôn được ghi (kể cả
   run <5 s ghi `not-counted(<5s)`, không đếm nhưng vẫn trung thực).

## 4. Test

`tests/test_pilot_estimate.py` (13): golden của model theo ledger 41.7 s;
RAM/disk theo công thức nguồn; thang confidence 0.10 → 0.60 (5) → 0.90 (9) →
1.00 (10) và luật 5-run-cuối; run <5 s / fail / hủy không đếm; scale
median+kẹp; cửa sổ 200; round-trip file + không bao giờ raise + không rơi
`.tmp`; tag STREAMED; schema pin của `estimate`/`actuals` trong plan.json
qua run thật.
