# Hướng Dẫn Sử Dụng AstroStack

## 🚀 Bắt Đầu Nhanh

### 1. Khởi Động Ứng Dụng
```bash
PYTHONPATH=src python src/astrostack/gui/main_window.py
```

Hoặc nếu đã cài đặt:
```bash
python -m astrostack.gui.main_window
```

---

## 📁 Bước 1: Tải Ảnh (Load Files)

### Cách 1: Chọn Folder
1. Nhấn **"Open folder..."**
2. Chọn folder chứa ảnh thiên văn (*.fits, *.fit, *.tif, *.tiff, *.png)
3. Ứng dụng sẽ tự động quét tất cả ảnh trong folder

### Cách 2: Kéo Thả (Drag & Drop)
- Kéo folder hoặc nhiều file trực tiếp vào cửa sổ

### Lọc Loại Frame
Tick các checkbox để lọc:
- ✅ **Lights**: Ảnh chính (bắt buộc)
- ☐ **Bias**: Ảnh nhiễu điện tử
- ☐ **Dark**: Ảnh nhiễu nhiệt
- ☐ **Flat**: Ảnh hiệu chỉnh vignetting

---

## 🔍 Bước 2: Đánh Giá Chất Lượng (Assess Quality)

1. Sau khi load ảnh, nhấn **"Assess quality"**
2. Ứng dụng sẽ phân tích từng ảnh:
   - **Score**: Điểm chất lượng tổng hợp (0-10)
   - **FWHM**: Độ sắc nét sao (arcsec) - càng thấp càng tốt
   - **SNR**: Tỷ lệ tín hiệu/nhiễu - càng cao càng tốt
   - **Stars**: Số lượng sao phát hiện được
   - **Status**: `ok` hoặc `error` (hover để xem chi tiết lỗi)

3. Nếu có ảnh lỗi → hover chuột vào cột **Status** để xem nguyên nhân

### Ý Nghĩa Các Chỉ Số
- **Score < 3.0**: Ảnh kém, nên loại bỏ
- **FWHM > 5.0**: Ảnh bị mờ, tracking kém
- **SNR < 2.0**: Nhiễu quá cao
- **Stars < 10**: Không đủ sao để alignment

---

## ⚙️ Bước 3: Cấu Hình Xử Lý (Processing Settings)

### Panel Bên Phải

#### **Mode** (Chế độ xử lý)
- **fast**: Nhanh, độ chính xác thấp (~2-3 phút cho 500 ảnh)
- **balanced**: Cân bằng (khuyến nghị) (~5-7 phút)
- **best**: Chất lượng cao nhất (~10-15 phút)

#### **Stacking** (Phương pháp gộp)
- **sigma_clip**: Loại bỏ outlier thông minh (khuyến nghị)
- **average**: Trung bình đơn giản
- **median**: Loại nhiễu tốt nhưng mất chi tiết
- **weighted**: Ưu tiên ảnh chất lượng cao

#### **Registration** (Phương pháp căn chỉnh)
- **auto**: Tự động chọn (khuyến nghị)
- **star**: Dựa vào sao (chính xác nhất)
- **dft**: Phase correlation (nhanh, kém chính xác)

#### **Quality ≥** (Ngưỡng lọc)
- Slider 0-100
- Chỉ giữ lại ảnh có Score ≥ ngưỡng này
- Khuyến nghị: 30-50 (giữ ảnh tốt, loại ảnh kém)

#### **Use NVIDIA GPU (CUDA)**
- ✅ Bật để tăng tốc 5-10x (nếu có GPU NVIDIA)
- Hiển thị GPU đang dùng: RTX 5060 Laptop

#### **AI workflow suggestion**
- ✅ Bật để AI phân tích dataset và gợi ý workflow tối ưu
- Hiển thị kết quả phân tích:
  - Số lượng frame và loại
  - Đánh giá chất lượng trung bình
  - Gợi ý registration method dựa vào số sao
  - Gợi ý stacking method phù hợp
  - Gợi ý background removal

**Lưu ý**: AI workflow sẽ mất 3-4 giây để phân tích trước khi hiện Save Dialog

---

## 🎯 Bước 4: Xử Lý (Process)

1. Nhấn **"► Process"**
2. **Nếu bật AI workflow**: Đợi 3-4 giây → màn hình workflow suggestion xuất hiện
3. Dialog "Save stacked output" hiện ra:
   - Default path: `<folder_gốc>/astrostack_output/stacked.fits`
   - Chọn vị trí và tên file output

4. Theo dõi tiến trình trong panel **Log**:
   ```
   Starting pipeline: 475 frames, mode=balanced, stack=sigma_clip...
   Processing frame 1/475...
   Alignment completed: 470/475 frames aligned
   Stacking in progress...
   Background removal...
   Saved: C:\path\to\astrostack_output\stacked.fits
   ```

5. Khi xong, ảnh stack sẽ xuất hiện trong **Preview** panel (stretch asinh)

### Nút Dừng
- Nhấn **"Stop"** nếu muốn hủy giữa chừng
- Worker thread sẽ dừng an toàn

---

## 📊 Hiểu Kết Quả Workflow AI (Dataset Suggestion)

Ví dụ output:
```
Dataset: 475 files (lights=True, bias=False, dark=False, flat=False)

Suggested workflow:
  ✓ quality_assessment: Quality-scored 10 sampled frames
  ✓ frame_selection: Reject frames below quality 30 (mean=9)
  ✓ registration: Rich star field (30 stars avg) → triangle matching
  ✓ stacking: 475 frames — sigma-clip rejects outliers efficiently
  ✓ background_removal: Low-order background surface subtraction
```

### Giải Thích
- **quality_assessment**: AI đã sample 10 ảnh để đánh giá
- **frame_selection**: Ngưỡng quality=30, điểm trung bình dataset=9
- **registration**: Có ~30 sao/frame → dùng triangle matching (chính xác)
- **stacking**: 475 ảnh → sigma-clip tối ưu (loại outlier, giữ chi tiết)
- **background_removal**: Trừ background gradient bậc thấp

---

## 🛠️ Xử Lý Lỗi

### Lỗi 1: "ValueError: signal only works in main thread"
**Nguyên nhân**: PyQt6 signal conflict  
**Đã sửa**: Xóa `signal.signal(SIGINT)` khỏi worker thread

### Lỗi 2: "App đứng 3-4 giây khi nhấn Process với AI workflow"
**Nguyên nhân**: AI đang phân tích dataset (CPU-bound)  
**Bình thường**: Đợi 3-4 giây, không crash  
**Cách khắc phục**: Tắt checkbox "AI workflow suggestion" nếu muốn nhanh

### Lỗi 3: Status hiện "error" sau Assess Quality
**Nguyên nhân**: Ảnh bị corrupt, không đọc được, hoặc không có sao  
**Cách xử lý**: 
- Hover chuột vào cột Status để xem chi tiết
- Bỏ qua ảnh lỗi (sẽ không được dùng trong stacking)

### Lỗi 4: "No write permission"
**Nguyên nhân**: Folder gốc không có quyền ghi  
**Đã sửa**: Auto tạo subfolder `astrostack_output` trong folder gốc

### Lỗi 5: GPU không được dùng dù đã tick checkbox
**Kiểm tra**:
```bash
python -c "import torch; print(torch.cuda.is_available())"
```
- True → GPU OK
- False → Cài PyTorch với CUDA:
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
  ```

---

## 💡 Mẹo Sử Dụng

### 1. Dataset Nhỏ (< 50 ảnh)
- Mode: **fast** hoặc **balanced**
- Stacking: **average** hoặc **median**
- Quality ≥ 20

### 2. Dataset Vừa (50-200 ảnh)
- Mode: **balanced**
- Stacking: **sigma_clip**
- Registration: **star**
- Quality ≥ 30

### 3. Dataset Lớn (> 200 ảnh)
- Mode: **balanced** (hoặc **best** nếu có thời gian)
- Stacking: **sigma_clip** hoặc **weighted**
- Registration: **auto**
- Quality ≥ 40
- ✅ Bật GPU

### 4. Deep-Sky Object (DSO) Mờ
- Giữ Quality ≥ thấp (20-30) để có nhiều ảnh
- Stacking: **sigma_clip** (giữ chi tiết mờ)
- Mode: **best**

### 5. Planetary (Sao Thổ, Sao Mộc)
- Quality ≥ 60 (chỉ giữ ảnh sharp nhất)
- Stacking: **weighted** (ưu tiên ảnh tốt)
- Mode: **fast** (nhiều ảnh, cần nhanh)

---

## 🔧 Troubleshooting

### App không khởi động
```bash
# Kiểm tra dependencies
pip list | grep -E "(PySide6|torch|numpy|astropy)"

# Cài lại nếu thiếu
pip install -e .
```

### FITS không mở được
- Kiểm tra header: `fitsinfo <file.fits>`
- Cần extension: `*.fits`, `*.fit`, `*.fts`

### Preview trắng xóa
- Ảnh quá sáng → điều chỉnh stretch trong code
- Hoặc mở bằng DS9/SIRIL để kiểm tra

---

## 📞 Liên Hệ / Báo Lỗi

- GitHub Issues: [your-repo]/issues
- Email: your-email@example.com

---

## 📝 Changelog

### v1.0.0 (2026-10-27)
- ✅ Sửa lỗi signal thread crash
- ✅ Save mặc định vào `astrostack_output/`
- ✅ AI workflow suggestion (3-4s analyze)
- ✅ Hiển thị error tooltip trong Status column
- ✅ GPU acceleration với CUDA
- ✅ Hỗ trợ 475+ frames dataset
