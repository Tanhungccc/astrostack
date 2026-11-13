---
tags: [bai-hoc]
aliases: [Lessons, Root causes, Bài học]
cap-nhat: 2026-11-11
nguon: [docs/09_HANDOFF.md, docs/08_PROGRESS.md]
---

# Bài học điều tra

> [!summary] Ý chính
> Bảy quy tắc rút ra sau 4 vòng sửa sai liên tiếp. Giá trị của chúng nằm ở chỗ: mỗi quy tắc đều gắn với một bug thật đã làm hỏng ảnh.

## 7 quy tắc

1. **Domain contract trước công thức.** Biết ảnh là 12-bit hay 16-bit, Bayer gì, đã calibrate chưa — trước khi viết method.
2. **Runtime log > decompile.** Hành vi thật của app tham chiếu (ASIF) lấy từ log chạy thật, không từ suy đoán assembly.
3. **Mỗi giả định cần một quan sát có thể bác bỏ.** "Chắc là do X" không phải giả thuyết nếu không nêu cách kiểm.
4. **Cấm tự vệ bằng số sinh từ model đang bị nghi.** Nếu nghi estimator, dùng tham chiếu độc lập.
5. **DONE = so sánh cạnh nhau với tham chiếu thật.** Không phải "test xanh".
6. **Tolerance test = độ chính xác của phương pháp.** Đừng đòi 1e-12 cho phép tính vốn chỉ đúng 0.1 px.
7. **Capture vệ sinh.** Ảnh/log dùng làm bằng chứng phải sạch, không lẫn dữ liệu cá nhân.

## Bốn câu chuyện root-cause đáng nhớ

### 1. Master không có sao (2026-11-04)

- Triệu chứng: stack ra ảnh "sạch" nhưng trống.
- Đo: master max 1437 vs raw 33522.
- Nguyên nhân: AI denoise per-frame ăn sao (chỉ 5/40 frame còn), sigma-clip xoá nốt.
- Fix: `star_recovery` + `--star-recovery`. Xem [[star_recovery]].

### 2. Smear 41 px (2026-11-05)

- Triệu chứng: mọi sao thành vệt, FWHM master 41 px.
- Nguyên nhân: percentile clip 0.5/99.5 sau high-pass làm phase correlation trả `(0,0)` cho drift 60 px.
- Fix: bỏ clip (phase-only scale-invariant), CPU + GPU đồng bộ. Xem [[registration]].

### 3. OOM "ma" (2026-11-04)

- Triệu chứng: VRAM còn 7 GB nhưng vẫn OOM, chạy chậm.
- Nguyên nhân: pool cap 512 MiB từ import-time, không ai re-tune.
- Fix: cap theo free VRAM; test A/B. Xem [[Dispatcher thiết bị và fallback]].

### 4. 11.520 tile (2026-11-05)

- Triệu chứng: ước tính 74 giờ cho 412 frame.
- Nguyên nhân: `bytes_per_sample` khai 96/64 thay vì 8/6 → tile 1 hàng.
- Fix: sửa hệ số; tile đa hàng. Xem [[Mô hình tile out-of-core]].

> [!tip] Mẫu số chung
> Cả bốn đều **không** phải lỗi thuật toán cao siêu. Chúng là lỗi **đơn vị / mặc định / metadata**. Kiểm tra thứ nhàm chán trước.

## Liên kết

- [[Dữ liệu thật và quy trình kiểm chứng]] · [[Coding doctrine]] · [[Gotchas]] · [[Lịch sử và tiến trình]]

> [!question]- Tự kiểm tra
> 1. Vì sao "test xanh" chưa đủ để DONE?
> 2. Bug smear 41 px dạy gì về preprocessing?
> 3. Bốn root cause có điểm chung nào?
