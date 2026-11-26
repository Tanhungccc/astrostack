# Card 162 (nhịp 3a) — hot loop = COMBINE 79,24 s; header LRU hoàn hảo 100/800

Date: 2026-11-24 · Status: **3a landed (bit-exact) — 3b đã đủ dữ kiện**.

## 1. SỐ CHỐT: `phase_combine_s = 79,24 s / elapsed 79,48 s`

Event `done` (phát SAU tile loop) trả về: **99,7 % hot loop là combine** —
sigma-clip streaming accumulate (cube 6,7 GB > budget 2,1 GB → route
streaming, telemetry xác nhận).  Bao trùm trong span này: đọc (900 calls,
17,2 GB, 114 s thread-time chồng lấp), prep sortnet_device (GPU), và warp
CPU cv2.

**Lỗi đo nền tảng tìm ra**: event `phases` phát ở dòng 7251 — **TRƯỚC**
tile loop (8086+) — chính comment trong code ở `done` event đã ghi nhận điều
này ("Measured after the tile loop... reported here instead of the
pre-dispatch phases event").  Mọi số hot_* đọc từ `phases` đều là 0 vì lý do
đó — giải thích trọn vẹn 3 nhịp timer = 0,0.

## 2. Header LRU — hoàn hảo (yêu cầu user)

**header_opens = 100, header_hits = 800** cho 900 lượt đọc ⇒ mỗi frame mở
header ĐÚNG 1 lần, 800 lượt sau đi cache (`_RAW_META_CACHE` per
path/size/mtime).  Không còn mở/parse lặp — nghi vấn của user được đóng bằng
số.  (Số MB 17,2 GB là bytes float32 TRẢ VỀ — bytes đĩa uint16 thật ~8,6 GB.)

## 3. Gốc `normalize_active` (dữ kiện 3b)

`fits_stack` warp eligibility: `if normalize != "none": warp_block_reason =
"normalize_active"` — mà addscale là MẶC ĐỊNH ⇒ device warp không bao giờ
chạy trong product.  Câu hỏi biên/NaN/padding của user là đúng trọng tâm:
hiện normalize (scale+offset per frame) áp TRÊN HOST trước khi warp; đưa nó
lên device (fold vào prep kernel hoặc áp sau warp trên device) sẽ đổi thứ tự
tính float ⇒ cần bảng parity (max_abs_diff, RMS, FWHM, delta_e_sky) đúng
hợp đồng.

## 4. Nghiệm thu 3a (bit-exact)

| mục | đo |
|---|---|
| DATASUM | **908133363 bit-exact** ✓ |
| peak_ram_mb | 3639,9 (trong trần streaming ✓) |
| header LRU | 100 opens / 800 hits ✓ |
| Siril A/B (xen kẽ, fresh) | **17,21 s** |
| total (fresh, xóa reg cache) | 168,9–174,8 s (pre 23,7 · engine 112,5 · post 38,6) |

## 5. 3b (bước tới) — đã đủ dữ kiện

Mục tiêu: gỡ `normalize_active` để device warp chạy.  Theo số 3a, combine
79,24 s bao trùm warp — phần warp CPU bên trong cần tách thêm 1 nhịp đo
(timer đã bọc `_keys_remap_channel` — đọc từ event `hot_loop` khi emit đã
hoạt động).  Parity bắt buộc: max_abs_diff / RMS / FWHM / delta_e_sky +
A/B Siril xen kẽ.

## 6. Test

35 passed (pilot_run + sentinel + frame_stats).  Header counters + warp timer
không đổi contract (DATASUM bit-exact qua mọi instrumentation).
