---
tags: [bai-hoc, on-tap]
aliases: [Flashcards, Ôn tập, Active recall]
cap-nhat: 2026-11-11
---

# Ôn tập nhanh

> [!tip] Cách dùng
> Che đáp án, tự trả lời, rồi mở. Sai 2 lần → quay lại note gốc. Đây là active recall, không phải đọc lại.

> [!question]- 1. Vì sao stack không hết RAM dù dataset 825 frame?
> **Đáp:** Vì chia **tile** (dải hàng) và giữ kết quả trên **memmap**. Bộ nhớ làm việc là O(tile), không phải O(dataset). → [[Mô hình tile out-of-core]]

> [!question]- 2. Output của CLI stack có layout gì?
> **Đáp:** `(3,H,W)` float32 — channels-first. GUI pipeline thì `(H,W,3)`. → [[Hai layout ảnh]]

> [!question]- 3. Ba engine stacking là gì?
> **Đáp:** (1) tile engine `fits_stack` (production), (2) `stacking/pipeline.py` in-memory, (3) `gpu/stacking_gpu.py::StreamingStack` (non-parity). → [[Ba engine xếp chồng]]

> [!question]- 4. Sigma-clip đọc dữ liệu bao nhiêu lần?
> **Đáp:** `sigma_iterations + 1` lần. Pass 0 không clip, các pass sau clip theo moment toàn cục. → [[TileStacker]]

> [!question]- 5. Vì sao không được clip theo batch?
> **Đáp:** Vì clip trên tập con là estimator khác; frame partition sẽ đổi thứ bị loại, phá parity. → [[Sigma clipping và rejection]]

> [!question]- 6. `detect_cfa_pattern` trả gì khi không có metadata?
> **Đáp:** `None` (mono). Không đoán. → [[fits_io]]

> [!question]- 7. Bảng đổi pattern RGGB sang GRBG?
> **Đáp:** `[2,0,3,1]`. BGGR `[1,3,0,2]`, GBRG `[0,2,1,3]`. → [[CFA debayer và pattern]]

> [!question]- 8. Vì sao shift trên green superpixel phải nhân 2?
> **Đáp:** Superpixel là nửa kích thước; 1 px ở đó = 2 px sensor. → [[cfa]]

> [!question]- 9. Fallback GPU→CPU phải làm gì?
> **Đáp:** Raise hoặc telemetry-loud + notice; không im lặng. `STACKDEV` phải phản ánh CPU. → [[Dispatcher thiết bị và fallback]]

> [!question]- 10. OOM giữa chừng thì retry bao nhiêu lần?
> **Đáp:** Giảm đôi chunk rows tối đa **4 lần**, sau đó chuyển hẳn sang CPU. → [[Dispatcher thiết bị và fallback]]

> [!question]- 11. Giai đoạn nào chiếm 87% wall time?
> **Đáp:** Registration pre-pass (898 s/412 frame), chủ yếu là `read_green` trên CPU. → [[Luồng 14 giai đoạn]]

> [!question]- 12. Vì sao `weights_s` và `normalize_s` bằng nhau?
> **Đáp:** Chạy song song; timer normalize đo từ submit → thu kết quả. Không cộng dồn. → [[Telemetry và chẩn đoán]]

> [!question]- 13. Black point của ASIF display?
> **Đáp:** `median − 2.8σ`, σ = 1.4826·MAD; histogram 4096 bin bỏ bin 0. → [[preview]]

> [!question]- 14. Vì sao stretch phải dùng chung limit cho RGB?
> **Đáp:** Per-channel limit kéo mỗi kênh khác nhau → color cast. → [[Công thức stretch]]

> [!question]- 15. MTF(m) bằng bao nhiêu?
> **Đáp:** 0.5. Công thức `((m−1)x)/((2m−1)x−m)`. → [[Công thức stretch]]

> [!question]- 16. Saturation boost chạy trên dtype nào?
> **Đáp:** uint8 (HSV trên ảnh 8-bit), không phải float 0–1. → [[stretch và export]]

> [!question]- 17. Vì sao master từng mất sao?
> **Đáp:** AI denoise per-frame ăn sao (5/40 frame còn), sigma-clip xoá nốt. → [[star_recovery]]

> [!question]- 18. Temporal gate trong star recovery để làm gì?
> **Đáp:** Loại burst (knot/trail xuất hiện theo cụm frame) khỏi candidate. → [[star_recovery]]

> [!question]- 19. Sentinel hoạt động dựa trên ý tưởng gì?
> **Đáp:** Split-half: tín hiệu thật giống nhau ở 2 nửa, trail chỉ có ở một nửa → z-map. → [[sentinel]]

> [!question]- 20. Vì sao offender dùng P75?
> **Đáp:** Mask dilated làm median bị pha loãng; P75 nhạy hơn với trail core. → [[sentinel]]

> [!question]- 21. Vì sao bỏ percentile clip lại sửa smear?
> **Đáp:** Clip sau high-pass làm phase correlation trả `(0,0)` cho drift lớn → master smear 41 px. → [[registration]]

> [!question]- 22. `source_map` map chiều nào?
> **Đáp:** Output/reference → source. Nhân sai chiều → lệch 1–2 px. → [[registration]]

> [!question]- 23. Pool cap GPU được tính thế nào?
> **Đáp:** `min(90% VRAM, tile + headroom)`. Cap 512 MiB từng gây OOM ma. → [[gpu]]

> [!question]- 24. Ba điều kiện bật một kernel GPU?
> **Đáp:** ≥2× canary, parity ≤1e-6, fallback loud. → [[gpu]]

> [!question]- 25. Vì sao job train phải detached?
> **Đáp:** Đóng console → MKL abort `forrtl: error (200)`. → [[ai]]

> [!question]- 26. Vì sao không gõ `python`?
> **Đáp:** Trỏ vào bản 3.13 không có dependency. Dùng `py -3.13`. → [[Runtime và môi trường]]

> [!question]- 27. Gate G3 của golden master là gì?
> **Đáp:** Determinism: chạy lại cho sha256 giống nhau. → [[Kiểm thử và golden tests]]

> [!question]- 28. Vì sao không so pixel tuyệt đối với Siril?
> **Đáp:** Chỉ hợp lệ khi calibration + registration tương đương; khác thì so morphology. → [[Dữ liệu thật và quy trình kiểm chứng]]

> [!question]- 29. CAP-EXCEED là gì?
> **Đáp:** Comment một dòng giải thích khi vượt cap LOC/params/complexity. → [[Coding doctrine]]

> [!question]- 30. Bốn root cause lớn của repo?
> **Đáp:** Star-less master, smear 41 px, OOM pool 512 MiB, tile 1 hàng (11.520 tile). → [[Bài học điều tra]]
