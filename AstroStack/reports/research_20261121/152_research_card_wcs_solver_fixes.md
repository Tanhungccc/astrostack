# Card 152 — Solver WCS: 5 bug xếp lớp, Gaia WB chạy thật

Date: 2026-11-24 · Status: **landed, nghiệm thu ĐẠT** · Nguồn: user (khóa
chọn cache tất định + sửa CD + WB phải chạy thật).

## 1. Nghiệm thu

| | trước | sau |
|---|---|---|
| WCSFIELD | `…_2.240_**12.0**.csv` (516 sao, **đổi giữa các run**) | `…_2.146_**18.0**.csv` (16.469 sao, **tất định**) |
| CATSNAP | 58–77 / 284 | **1144 / 10511** |
| WBSTARS | **1** (WB = identity) | **67** |
| WBGAINR / WBGAINB | 1,0 / 1,0 | **0,99819 / 0,99642** |

Còn lại trung thực: **WCSRMS = 6,05″** — không về 1″ như mong muốn; chẩn
đoán ở §3.

## 2. Năm bug xếp lớp (mỗi cái che cái sau)

1. **Matcher dùng 600 dòng ĐẦU CSV** (`solve_plate`'s internal cap) — một
   lát không gian tùy hứng ⇒ field sâu 16.469 sao chỉ match **18**, thua
   field 516 sao (32).  Sắp theo độ sáng trước khi match → field sâu match
   **32** ngang bằng.
2. **Screen cũng dùng `df[:30]`** — cùng bệnh ⇒ điểm screen của field sâu là
   rác.
3. **Vòng lặp tự cắt catalogue `mag < 12.0`** ✗✗ — ĐÂY là gốc: mọi field
   (kể cả file mag<18) bị chặt còn ~500 sao trước khi vào matcher, nên thứ
   tự theo độ sâu không có gì để sắp.  Đồng bộ **một hợp đồng mag<18** như
   `project_catalog`.
4. **Cơ chế 2-pass theo screen score** — score phụ thuộc top-12 sao SÁNG
   NHẤT phát hiện được (đổi theo input) ⇒ không tất định; field sâu bị đẩy
   xuống pass 2 và thua mọi run.  Thay bằng **một lượt tất định, sâu nhất
   trước**; chốt đúng/sai là `SOLVE_MIN_INLIERS` (card 101: số match, không
   phải rms) chứ không phải screen.
5. **WB có ngưỡng `> 240 ADU` cứng** trên trung vị 5×5 — hằng số không
   nguồn, so trên pedestal 1200 chỉ vài sao sáng nhất lọt ⇒ 28 ứng viên
   white còn **1** ⇒ WB âm thầm thành identity.  Bỏ: `snap_catalog_stars`
   đã bảo đảm ≥20σ — đó là ngưỡng.

Và một bug nhặt được trên đường: model tiled có **hai đường chạy** (nhánh
cũ ở postprocess:1140 tự trừ không-mask + `continue` ⇒ đường masked trừ
lần hai) — đã gộp về một (test NaN bắt được).

## 3. Fit: similarity thay affine tự do — và giới hạn thật

`_fit_similarity` (Umeyama, cho phép phản xạ) thay `_fit_affine` 6 tham số:
CD hết bất thường hướng (x 3,94 vs y 3,67″/px nơi quang học cho 3,74 đều)
và **parity tự quyết** (ảnh gương cho det<0 thay vì lật im lặng).  Refit
2.5σ hai vòng; rms báo trên tập đã clip.

**WCSRMS vẫn 6,05″** và — quan trọng — **đồng đều trên 32 match** (clip
không loại gì): không phải outlier mà là **méo quang học toàn trường**
(ống kính 2,2° có distortion thật; mọi mô hình toàn cục CD đều không ôm
được).  Việc đúng tiếp theo là **SIP** (các bậc distortion) — đã tên, không
tự ý làm trong card này.  Hằng số trước đây "5,3″ là rms của fit" giờ được
hiểu đúng: nó là sai số mô hình, không phải centroid.

## 4. Test

43 passed nhóm solver/finish (test_solve_quality_gate,
test_plate_matcher_selection, test_finish_*, test_chroma_denoise_mid,
test_scnr, test_auto_pcc).  Lời hứa kế tiếp: test ghim thứ tự chọn field
tất định (deep-first) + WBSTARS>1 trên fixture — làm cùng card SIP.
