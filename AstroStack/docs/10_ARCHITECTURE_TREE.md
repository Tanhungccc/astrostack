# AstroStack — Architecture Tree & Data Flow (Mermaid)

> 📐 **Bản 3D tương tác:** [`10_ARCHITECTURE_3D.html`](./10_ARCHITECTURE_3D.html) — mở trong trình duyệt (xoay/zoom/pan, 3 chế độ: Luồng dữ liệu / Cây module / Ma trận backend).

> Cập nhật 2026-11-04. Cây kiến trúc nhìn theo **dòng chảy dữ liệu**
> (Input → cấp dữ liệu → xử lý → xuất), kèm ghi chú backend và bước
> rẽ fallback chủ yếu. Vẽ bằng Mermaid (xem trên GitHub/VS Code).

## 1. Sơ đồ luồng tổng thể (Flowchart — chiều dữ liệu)

```mermaid
flowchart LR
    subgraph INPUT["INPUT"]
        D[Directory FITS] --> P[Paths]
        C[Calibration masters<br/>bias/dark/flat] --> P
        M[Metadata<br/>CFA pattern / exp / quality] --> P
    end

    subgraph PRE["PRE-FLIGHT (CPU)"]
        I[inspect_inputs<br/>frame filter] --> R[Rejection scan]
        R --> W[Auto-weight<br/>--weight auto]
        R --> N[IKSS normalize pre-pass<br/>--normalize]
        R --> REG[Registration estimation<br/>translation/similarity]
    end

    subgraph TILE["TILE STACKING (GPU/CPU)"]
        T[load frame tile<br/>_cached_read_tile] --> C1[Calibrate batch<br/>bias/dark/flat]
        C1 --> CO[Cosmetic GPU batch<br/>_cosmetic_gpu_batch_core]
        CO --> S[Split planes / remap<br/>cfa-split | register-grbg]
        S --> CM[Combine<br/>mean/median/sigma-clip/WSC/GESD/...]
        CM --> RR[Rejection-map sidecar<br/>+ FITS _rej.fits]
        CM --> DZ[Drizzle<br/>GPU raw kernel / CPU fallback]
    end

    subgraph POST["POST-PROCESS"]
        P1[Auto-Crop] --> P2[ABE background]
        P2 --> P3[Photometric calib]
        P3 --> P4[Smart stretch / MTF]
        P4 --> P5[Denoise / RL deconv]
        P5 --> P6[Star removal<br/>--star-removal]
    end

    subgraph OUT["OUTPUT"]
        O1[Master linear .fits]
        O2[_AI_optimized.fits]
        O3[JPG/PNG preview]
        O4[Telemetry .jsonl]
        O5[Rejection maps FITS]
    end

    P --> PRE
    PRE --> TILE
    TILE --> POST
    POST --> OUT
    TILE --> OUT
    PRE --> OUT
```

## 2. Cây module (Mindmap — kiến trúc)

```mermaid
mindmap
  root((astrostack))
    fits_stack.py
      stack_fits
      _stack_tile_shape
      aligned_frame_tiles
      calibrate_batch
      _cached_read_tile
      _estimate_frame_normalization
      _compute_auto_weights
      _prepare_aligned_planes/tile
    backends.py
      CpuBackend
      CudaBackend
        calibrate_batch_device
        fused_grbg_batch
        remap_rgb
        median / WSC
      create_backend
    device.py / gpu
      detect_device
      adaptive_config
      memory pool cap
      NVRTC patch
    cfa.py
      split_cfa_planes
      convert_pattern_to_grbg
      debayer_any_pattern
    fits_io.py
      read_tile
      detect_cfa_pattern
      integer_saturation_limit
    cosmology/stacking
      drizzle.py
      linear_fit_rejection.py
      weighted_sigma_clip
      gesd
    algorithms
      statistics
      wavelet / RL / ghost / transient
      patch-mae / deblend-pais
      lucky
    postprocess
      export.py MTF
      stretch.py
      background (ABE)
      photometric_calib.py
      star_removal.py
    auto_optimize.py
      auto_crop / abe / calib / stretch / deconv
    integration/pipeline.py
      GUI in-memory pipeline
    gui
      main_window.py
      workflow_panel.py
      ai_tweaks.py
    cli.py / cli_advanced.py
    guards.py
    atomic_memmap.py
```

## 3. Ma trận tính toán × backend

| Chức năng | CPU | CUDA (CuPy) | Fallback khi GPU lỗi |
|---|---|---|---|
| Calibrate (batch) | numpy | calibrate_batch (+ _device) | GPU→CPU backend |
| Cosmetic correction | numpy | _cosmetic_gpu / _batch_core | CPU (try/except) |
| CFA split | numpy | (GPU: qua batch pipeline) | — |
| Registration (translation) | FFT cv2 | phase correlation batching | **G2: chưa có fallback** |
| Combine mean/median/sigma-clip | numpy | kernel/accum | OOM halve→CPU |
| WSC | numpy | GPU sort/gather | CPU copy |
| GESD / MAD / percentile | numpy | (CPU-only) | — |
| Drizzle | bincount | raw kernel atomicAdd | kernel compile fail→CPU |
| Stretch / export | numpy | — | — |

## 4. Ma trận phương pháp (combine × mode)

| Combine | Streaming | Rejection-map | Drizzle | Normalize | GPU |
|---|---|---|---|---|---|
| mean | ✅ | ✅ | ✅ | ✅ | ✅ |
| median | ✅ (buffer cả tile) | ✅ | ✅ | ✅ | ✅ |
| sigma-clip | ✅ | ✅ | ✅ | ✅ | ✅ |
| winsorized-sigma | ✅ | ✅ | ✅ | ✅ | ✅ |
| weighted | ✅ | ⚠️ | ✅ | ✅ | ✅ |
| weighted_sigma_clip | ✅ | ✅ | ✅ | ✅ | ✅ |
| linear-fit | ✅ | ✅ | ✅ | ✅ | ❌ |
| mad / median-sigma / percentile | ✅ | ✅ | ✅ | ✅ | ❌ |
| gesd | ✅ | ✅ | ✅ | ✅ | ❌ |
| min/max/sum | ✅ | ✅ | ✅ | ✅ | ✅ |

> Ghi chú: các combine dùng `TileStacker` (buffered) được `robust=True`
> chọn tile nhỏ hơn; rejection-map luôn đi kèm drizzle (L+H).

## 5. Dữ liệu vào-ra

| Giai đoạn | Vào | Ra |
|---|---|---|
| Input | FITS (+ masters; metadata CFA) | paths/jobs; coefficients |
| Pre-flight | full-frame downsample reads | weights, norm_coeffs, registrations |
| Tile | frame crop (host) | aligned planes/generator |
| Combine | cube/stream (GPU/CPU) | stacked tile (3,H,W)/(H,W) |
| Post | master linear | _AI_optimized.fits / preview |
| Output | — | .fits, .jpg/.png, telemetry, rejection FITS |

## 6. Tài liệu audit liên quan

- `reports/acceptance_825/AUDIT_DATAFLOW.md` — đo pha, bottleneck, tối ưu
- `reports/acceptance_825/AUDIT_WIRING.md` — module chết, nối sai (F1/F3), trùng lặp
- `reports/acceptance_825/AUDIT_FALLBACK.md` — 32 fallback, 8 gap (G1–G8)
