# AstroStack — Architecture Report

## 1. Phân tầng hệ thống

### Tầng UI và điều phối — Python
- PySide6/Qt GUI.
- Chọn file FITS đầu vào.
- Chọn CFA pattern: RGGB, GRBG, BGGR, GBRG.
- Chọn alignment: star-based, RANSAC; DFT/phase correlation chỉ dùng khi chỉ định rõ.
- Chọn stacking: mean, median, sigma clipping, weighted stacking, Drizzle 2x.
- Chọn xuất: FITS khoa học, PNG/JPEG preview, FITS + preview, hoặc không preview.
- Hiển thị preview, histogram theo miền dữ liệu thật, tọa độ X/Y khi hover, trạng thái CPU/CuPy/native CUDA, thông báo frame bị loại do alignment thất bại.
- Quản lý cấu hình, logging, benchmark và regression tests.

### Tầng Binding — cầu nối Python/C++
- pybind11 hoặc Python C API.
- Chuyển numpy.ndarray sang buffer C++ và trả kết quả về NumPy.
- Kiểm tra dtype, shape, layout, số channel và CFA pattern.
- Quản lý lifetime buffer.
- Chọn backend CPU C++, OpenMP, native CUDA hoặc CuPy.
- Chuẩn hóa biểu diễn: mono `(H,W)`, RGB channels-first `(3,H,W)`, RGB channels-last `(H,W,3)`.

### Tầng Core Logic — C++
- FITS I/O.
- CFA/debayer.
- Star detection và star matching.
- RANSAC alignment, affine transform.
- Resampling và Drizzle.
- Accumulation/stacking và float32 output.
- OpenMP/CUDA tùy chọn.

## 2. Các module lõi C++

### FITS I/O
Đọc `.fit`/`.fits`, header và metadata (`BITPIX`, `NAXIS`, `NAXIS1`, `NAXIS2`, `BAYERPAT`, `XBAYROFF`, `YBAYROFF`, `EXPTIME`, `GAIN`, `OFFSET`, `DATE-OBS`), đọc pixel theo tile/toàn ảnh, ghi FITS kết quả với `BITPIX = -32` (IEEE single precision), không nén FITS khoa học mặc định, và ghi provenance: CFA, số frame, alignment, Drizzle/scale, backend.

### CFA và Debayer
Đọc CFA từ metadata hoặc override; không suy đoán theo tên camera; hỗ trợ RGGB/GRBG/BGGR/GBRG; normalize CFA trước xử lý; interpolation nearest-neighbor để debug, bilinear, VNG/nâng cao nếu tích hợp; xuất RGB và mono/green registration image.

### Star Detection
Tách background, ước lượng noise, threshold vùng sáng, connected-component/blob detection, centroid; lọc theo SNR, diện tích, FWHM, độ tròn, khoảng cách biên. Mỗi star gồm `x`, `y`, `flux`, `background`, `fwhm`, `snr`, `quality`.

### Star Matching và RANSAC Alignment
Chọn sao tham chiếu tốt; tạo descriptor/triangle signature; ghép frame hiện tại với reference; ước lượng translation/similarity/affine và field rotation; dùng RANSAC loại outlier; tính inlier count/ratio, reprojection error, rotation, scale, translation; reject nếu thiếu sao, thiếu cặp hợp lệ, inlier ratio thấp hoặc error lớn; không fallback im lặng sang DFT ở strict star mode. Kết quả gồm `matrix[3][3]`, `inlier_count`, `inlier_ratio`, `reprojection_error`, `accepted`.

### Resampling và Drizzle
Áp dụng affine transform, hỗ trợ 1x và 2x; ảnh `W x H` thành `2W x 2H`; scale tọa độ transform và pixel footprint; hỗ trợ mono/RGB; Drizzle là biến đổi hình học trong pipeline, không chỉ là export option.

### Stacking và Integration
Nhận frame đã alignment, loại frame invalid, accumulation có thể float/double nội bộ nhưng scientific output bắt buộc float32; mean, median, sigma clipping, weighted/exposure-weighted; theo dõi weight map, valid pixel count, mask và rejection statistics; không ép uint8/clamp `[0,255]` sớm.

## 3. Luồng dữ liệu
1. Python nhận danh sách `.fit/.fits`; FITS I/O đọc header/pixel và metadata CFA.
2. CFA ưu tiên user override, rồi `BAYERPAT`, rồi `XBAYROFF/YBAYROFF`; thiếu thì báo hoặc yêu cầu chọn, không đoán theo camera.
3. Calibration bias/dark/flat; chuyển miền float; bảo toàn representation và metadata.
4. Tạo registration image từ RGB/luminance hoặc green sau normalize CFA.
5. Quality estimation: background, noise, SNR, FWHM, star count, sharpness, histogram shift.
6. Star detection và tính centroid/thuộc tính.
7. Triangle/descriptor star matching.
8. RANSAC similarity/affine; tính inlier/error; reject frame không đáng tin; lưu full transform.
9. Warp 1x hoặc Drizzle 2x.
10. Stacking mean/median/sigma/weighted với accumulator và mask/weight.
11. Validate NaN/Inf/range; chuyển kết quả cuối thành float32; histogram từ dữ liệu float thật.
12. Ghi FITS không nén, `BITPIX=-32`, IEEE single precision và processing metadata; PNG/JPEG chỉ preview.

## 4. Dependencies
| Module | Thư viện | Vai trò |
|---|---|---|
| FITS I/O | CFITSIO | FITS/header/image HDU |
| FITS I/O | CCfits | C++ wrapper cho CFITSIO nếu dùng |
| Debayer | OpenCV | interpolation, morphology, image processing |
| Debayer/Alignment | Eigen | matrix, fitting, transforms |
| Star Detection | OpenCV | threshold, connected components, blob detection |
| Alignment | OpenCV `estimateAffine2D` | RANSAC affine nếu phù hợp |
| Resampling/Drizzle | OpenCV | warp/remap/interpolation |
| Stacking | Eigen/OpenCV | vectorized accumulation/mask |
| CPU parallel | OpenMP | parallel theo frame/row/tile |
| Python binding | pybind11 | expose C++ API |
| Array bridge | NumPy C API/pybind11 NumPy | buffer exchange |
| GPU | CUDA Runtime/Toolkit | native CUDA kernels |
| GPU math | cuBLAS/cuSolver | vector/matrix operations nếu cần |
| Python GPU | CuPy | GPU arrays từ Python |
| GUI | PySide6/Qt | GUI, histogram, preview |
| Python | NumPy | arrays và representation adapters |
| Astronomy | Astropy | FITS metadata/WCS/catalog nếu dùng |
| Testing | pytest | unit/integration/regression |
| Build | CMake | C++/CUDA extension |
| Python build | scikit-build-core hoặc setuptools | packaging binding |

Backend status: CPU có thể test/benchmark; CuPy dùng khi có GPU; native CUDA phải giữ optional/blocked nếu thiếu CMake, nvcc, MSVC, pybind11; không claim 10–40x nếu chưa benchmark reproducible.

## 5. Mermaid.js

```mermaid
flowchart TD
    USER[User] --> GUI[PySide6 / Qt GUI]
    subgraph UI["UI Layer - Python"]
        GUI --> INPUT_CTRL[Input file selector]
        GUI --> CFA_CTRL[CFA pattern selector]
        GUI --> CAL_CTRL[Calibration settings]
        GUI --> ALIGN_CTRL[Alignment mode selector]
        GUI --> STACK_CTRL[Stacking method selector]
        GUI --> DRIZZLE_CTRL[Drizzle 1x / 2x selector]
        GUI --> EXPORT_CTRL[Export format selector]
        GUI --> HIST[Histogram and hover readout]
        GUI --> STATUS[Backend and processing status]
        INPUT_CTRL --> PY_PIPELINE[Python pipeline orchestrator]
        CFA_CTRL --> PY_PIPELINE
        CAL_CTRL --> PY_PIPELINE
        ALIGN_CTRL --> PY_PIPELINE
        STACK_CTRL --> PY_PIPELINE
        DRIZZLE_CTRL --> PY_PIPELINE
        EXPORT_CTRL --> PY_PIPELINE
    end
    subgraph PYTHON["Python orchestration and representation"]
        PY_PIPELINE --> REPRESENTATION[Canonical representation adapters]
        REPRESENTATION --> MONO[Mono layout H x W]
        REPRESENTATION --> RGB_CF[RGB channels-first 3 x H x W]
        REPRESENTATION --> RGB_CL[RGB channels-last H x W x 3]
        PY_PIPELINE --> CONFIG[ProcessingConfig]
        PY_PIPELINE --> QUALITY_CTRL[Quality and frame selection]
        PY_PIPELINE --> BACKEND_SELECT[Backend selection CPU / CuPy / Native]
    end
    subgraph BINDING["Binding Layer - Python to C++"]
        BACKEND_SELECT --> PYBIND[pybind11 / Python C API]
        PYBIND --> BUFFER_CHECK[Buffer, dtype, shape and layout validation]
        BUFFER_CHECK --> CPP_API[C++ processing API]
        BACKEND_SELECT --> CUPY[CuPy GPU path]
        CUPY --> GPU_PY_OPS[Python GPU array operations]
    end
    FILES[Raw .fit / .fits files] --> FITS_READ
    subgraph CORE["Core Logic Layer - C++"]
        FITS_READ[FITS I/O reader]
        FITS_READ --> HEADER[Read FITS header and metadata]
        FITS_READ --> RAW_BUFFER[Read raw pixel buffer]
        HEADER --> CFA_META{CFA metadata available?}
        CFA_META -->|BAYERPAT or offsets| CFA_NORMALIZE
        CFA_META -->|Missing| CFA_OVERRIDE{Explicit user override?}
        CFA_OVERRIDE -->|Yes| CFA_NORMALIZE
        CFA_OVERRIDE -->|No| CFA_ERROR[Report missing CFA metadata]
        RAW_BUFFER --> CFA_NORMALIZE[CFA normalization]
        CFA_NORMALIZE --> DEBAYER[Debayer module]
        DEBAYER --> RGB_DATA[RGB float image]
        DEBAYER --> REG_IMAGE[Mono or green registration image]
        REG_IMAGE --> CALIBRATION[Bias / dark / flat calibration]
        RGB_DATA --> CALIBRATION_RGB[RGB calibration]
        CALIBRATION --> QUALITY[Quality estimation]
        CALIBRATION_RGB --> QUALITY_RGB[RGB quality checks]
        QUALITY --> QUALITY_GATE{Frame quality accepted?}
        QUALITY_GATE -->|No| REJECT[Reject frame with reason]
        QUALITY_GATE -->|Yes| STAR_DETECT[Star detection]
        STAR_DETECT --> STAR_LIST[Star centroid, flux, SNR, FWHM]
        STAR_LIST --> STAR_MATCH[Star matching and triangle signatures]
        STAR_MATCH --> RANSAC[RANSAC transform estimation]
        RANSAC --> TRANSFORM_GATE{Enough inliers and low error?}
        TRANSFORM_GATE -->|No| ALIGN_REJECT[Reject frame or report alignment failure]
        TRANSFORM_GATE -->|Yes| AFFINE[Affine / similarity transform]
        AFFINE --> DRIZZLE_GATE{Drizzle enabled?}
        DRIZZLE_GATE -->|No| WARP_1X[Warp at native resolution]
        DRIZZLE_GATE -->|Yes, 2x| WARP_2X[Warp and resample at 2x resolution]
        WARP_1X --> ALIGNED[Aligned float frame]
        WARP_2X --> ALIGNED_2X[Aligned 2x float frame]
        ALIGNED --> ACCUMULATOR[Stacking accumulator]
        ALIGNED_2X --> ACCUMULATOR
        ACCUMULATOR --> STACK_METHOD{Stacking method}
        STACK_METHOD --> MEAN[Mean / weighted mean]
        STACK_METHOD --> MEDIAN[Median]
        STACK_METHOD --> SIGMA[Sigma clipping]
        STACK_METHOD --> WEIGHTED[Quality or exposure weighted stack]
        MEAN --> INTEGRATED[Integrated float image]
        MEDIAN --> INTEGRATED
        SIGMA --> INTEGRATED
        WEIGHTED --> INTEGRATED
    end
    CFITSIO[(CFITSIO / CCfits)] -.-> FITS_READ
    OPENCV[(OpenCV)] -.-> DEBAYER
    OPENCV -.-> STAR_DETECT
    OPENCV -.-> WARP_1X
    OPENCV -.-> WARP_2X
    EIGEN[(Eigen)] -.-> STAR_MATCH
    EIGEN -.-> RANSAC
    OPENMP[(OpenMP)] -.-> ACCUMULATOR
    CUDA[(CUDA Runtime)] -.-> CPP_API
    CUPY -.-> GPU_PY_OPS
    INTEGRATED --> VALIDATE[Validate NaN, Inf, range and masks]
    VALIDATE --> FLOAT32[Convert final scientific output to float32]
    FLOAT32 --> FITS_WRITE[FITS writer]
    FITS_WRITE --> BITPIX[Set BITPIX = -32]
    BITPIX --> FITS_OUTPUT[Scientific output .fit / .fits]
    FLOAT32 --> PREVIEW_CONVERT[Display-only preview conversion]
    PREVIEW_CONVERT --> PNG[PNG preview]
    PREVIEW_CONVERT --> JPG[JPEG preview]
    FITS_OUTPUT --> GUI_RESULT[Display result in GUI]
    PNG --> GUI_RESULT
    JPG --> GUI_RESULT
    INTEGRATED --> HIST_DATA[Histogram from actual float data]
    HIST_DATA --> HIST
    HIST --> HIST_COORD[Mouse hover X/Y and value readout]
    CPP_API --> STATUS
    GPU_PY_OPS --> STATUS
    CFA_ERROR --> STATUS
    REJECT --> STATUS
    ALIGN_REJECT --> STATUS
    FITS_OUTPUT --> STATUS
```

## Điểm bất biến

- CFA chỉ từ metadata/override.
- Layout chỉ qua adapter.
- Star alignment bảo toàn affine.
- Không fallback im lặng.
- FITS scientific `float32`/`BITPIX=-32`.
- PNG/JPEG chỉ preview.
- Histogram lấy float thật.
- Drizzle 2x nằm trong resampling/stacking.
