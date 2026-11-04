# Quy trình Siril vs AstroStack — đối chiếu từng bước

(Benchmark tốc độ: xem §8 REPORT.md. Tài liệu này đối chiếu **quy trình khoa học**.)

| Bước Siril | Lệnh Siril | AstroStack | Trạng thái |
|---|---|---|---|
| 1. Convert RAW → FITS CFA | `convert` | Đọc FITS CFA trực tiếp (`_load_image_with_cfa`, `detect_cfa_pattern`) | ✅ |
| 2. Preprocessing (calibrate) | `preprocess` với bias/dark/flat masters | Master auto-discover (GUI: thư mục bias/dark/flat; CLI `--bias/--dark/--flat`) + warm repair pre-debayer (cosmetic.py — mạnh hơn Siril mặc định) | ✅ |
| 3. Registration (sao) | `register -2pass` | Star triangle + RANSAC match-based, sub-pixel centroid 13×13, full-res refine, gate đồng thuận xoay ≤15° | ✅ (+ sửa bug dấu xoay 2×) |
| 4. Apply registration | `seqapplyreg` | Warp trong lúc stack (`_apply_affine` Lanczos-4) | ✅ |
| 5. Stack | `stack rej 3 3` | Sigma-clip GPU streaming (4σ), median/weighted, drizzle | ✅ |
| 6. Canvas crop | crop tay | Tự động `_clip_to_common_overlap` + header CLIP* | ✅ |
| 7. Background Extraction | `BackgroundExtraction` GUI | `postprocess` low-order/quadratic/RBF + **auto-finish** tự chạy | ✅ |
| 8. ColorCalibration | `ColorCalibration` / SPCC | `color-calibrate` CLI: star-wb / **PCC Gaia** (`photometric_calib.py`, cần WCS + astroquery); GUI tab Post-process → "Colour cal" | ✅ (mới wire GUI) |
| 9. SCNR (khử xanh) | `scnr` | Auto-finish SCNR 0.6 (`stretch.scnr_green`) | ✅ |
| 10. Denoise | GUI (NL-means/…) | Soft-threshold / NL-means / **N2V-ONNX tự học từ data bạn** (5-7× sạch hơn NL-means) | ✅ |
| 11. Stretch | `asinh` / GHS / MTF | GHS/asinh/MTF (preview + export) | ✅ |
| 12. Narrowband palette | Hubble palette script | SHO/HOO/FORAXX tự động khi filter narrowband + `combine` multi-session | ✅ |
| 13. Plate solving / annotate | GUI annotated | Offline `celestial/plate_solving` (catalog vendored) + annotate | ✅ |
| 14. Photometric PCC online | SPCC | PCC Gaia qua astroquery (cần internet) | ✅ |

## Lợi thế AstroStack
- AI auto-config: phân tích dataset → tự chọn tham số (Siril phải tay)
- Auto-finish 1 nút: BE → WB → SCNR → N2V
- GPU: cosmetic/median/detect/debayer/stack (825 frame 3.3h → 16 phút)
- Provenance header đầy đủ (NSTACK/CLIP*/PALETTE/COLMETH/AUTOFIN...)

## Lợi thế Siril (còn thiếu)
- Tốc độ C thuần 32-thread (registration ~40× nhanh hơn — AstroStack bù bằng GPU nhưng pass-1 vẫn CPU-bound)
- Đồ thị preview/print chất lượng cao, ecosystem plugin
- STFH/sequence viewer trưởng thành

## Việc tiếp theo (lấp gap)
- Batch GPU registration cho pass-1 ( đăng ký nhiều frame song song trên GPU)
- PCC dùng catalog offline (vendored stars.csv) thay vì astroquery online
- GUI denoise chọn N2V/NL-means/soft-threshold
