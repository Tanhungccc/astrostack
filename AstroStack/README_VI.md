# AstroStack — Phần mềm stack ảnh thiên văn AI

**Phiên bản:** 0.1.0  
**Hỗ trợ:** Windows 10/11, Python 3.10+, GPU NVIDIA (CUDA 12)

## Tính năng

✅ **Đánh giá chất lượng tự động** (FWHM, SNR, saturation) — GPU 10–20× nhanh hơn CPU  
✅ **Registration DFT/star-based** với sub-pixel correction  
✅ **Stacking sigma-clip/median/weighted** — streaming cho 475+ frames (16 GB VRAM)  
✅ **Debayer CFA tự động** (RGGB/GRBG/BGGR/GBRG) — GPU 20× nhanh hơn  
✅ **Color calibration** (background neutralization + star white balance)  
✅ **GUI PySide6** với preview zoom/pan, progress bar thời gian thực  
✅ **Export JPG** với MTF stretch (Siril-style midtones)

## Cài đặt nhanh

```bash
# Clone repo
git clone https://github.com/your-username/AstroStack
cd AstroStack

# Tạo môi trường ảo
python -m venv venv
venv\Scripts\activate

# Cài dependencies
pip install -e .[gpu,gui]

# Chạy GUI
python -m astrostack.gui.main_window
```

## Sử dụng

### GUI

```bash
python -m astrostack.gui.main_window
```

1. **Open folder** → chọn thư mục chứa FITS frames  
2. **Assess quality** → đo FWHM/SNR cho từng frame (GPU batch ~0.5s/frame)  
3. **Process** → chọn output path, mode (fast/balanced/best), quality threshold  
4. Theo dõi progress bar (Quality → Registration → Stacking → Color calib → Save)

### CLI

```bash
# Stack 475 frames với GPU
python -m astrostack.cli stack \
  --input "Eagle nebula" \
  --output stacked.fits \
  --mode best \
  --quality-threshold 0 \
  --gpu

# Thời gian ước tính: ~15-20 phút (RTX 5060)
```

## Cấu trúc dự án

```
AstroStack/
├── src/astrostack/          # Core modules
│   ├── integration/         # Pipeline orchestrator
│   ├── quality/             # FWHM/SNR/saturation
│   ├── registration/        # DFT/star alignment
│   ├── stacking/            # Sigma-clip/median/weighted
│   ├── gpu/                 # CUDA kernels (CuPy)
│   ├── gui/                 # PySide6 GUI
│   └── cfa.py               # Debayer CFA patterns
├── tests/                   # Pytest test suite
├── examples/                # Usage examples
├── docs/                    # Documentation
└── Eagle nebula/            # Example dataset (475 frames, 10s, GRBG)
```

## Giải quyết vấn đề

### "No frames passed quality threshold"

**Nguyên nhân:** Threshold mặc định trong GUI đã được giảm xuống **0.0** (accept tất cả).  
Nếu bạn chỉnh lên 50.0 và frames có chất lượng thấp (tracking kém, guiding sai, mây che), không frame nào qua được.

**Giải pháp:**  
- Giảm threshold xuống 0–20 cho dataset chất lượng thấp  
- Hoặc xem bảng quality scores và chọn cutoff phù hợp

### "App đứng im khi processing"

**Nguyên nhân:** Mỗi frame 4K debayer+register+stack mất ~2–3s trên GPU. Với 475 frames:
- Quality pass: ~3–5 phút
- Registration: ~10–15 phút (DFT shift cho mỗi frame)
- Stacking: ~5 phút (2 passes cho sigma-clip)

**Giải pháp:** Progress bar cập nhật real-time. Chờ đợi — không phải treo!

### Preview hiển thị ảnh xám/xanh

**Đã sửa:** Preview giờ tự động debayer CFA mosaic → RGB full-color.

## Benchmark

**Hardware:** RTX 5060 Laptop GPU (8 GB), Intel i7-13700H  
**Dataset:** 475 frames × 3840×2160 GRBG (10s exp, ISO200, IMX585)

| Operation | CPU | GPU | Speedup |
|-----------|-----|-----|---------|
| Quality (1 frame) | 0.8s | 0.05s | 16× |
| Debayer (1 frame) | 0.32s | 0.02s | 16× |
| DFT shift (1 frame) | 1.2s | 0.15s | 8× |
| **Full pipeline (475 frames)** | ~90 min | ~18 min | 5× |

## License

MIT License — xem [LICENSE](LICENSE)

## Credits

- Siril registration/quality algorithms
- PixInsight MTF stretch
- CuPy CUDA acceleration
