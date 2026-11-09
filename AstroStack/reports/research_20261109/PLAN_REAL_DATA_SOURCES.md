# PLAN — Nguồn data thật bổ sung (đã verify, 2026-11-09)

> Verification: HTTP/API live probe (PS1 cutout FITS thật), Zenodo per-record license.

## Bảng nguồn (chọn lọc)
| Nguồn | Loại | License | Phù hợp | Khối lượng |
|---|---|---|---|---|
| **Zenodo Seestar campaigns** (10.5281/zenodo.23080220, .22970298, .17843622) | raw FITS S50/S30 | **CC BY 4.0** | a/b/c/d (đúng domain) | ~80–110GB |
| Pan-STARRS DR2 cutouts (ps1images.stsci.edu) | survey stack | public domain (không license text; cite) | b/c | 0.5–1.5GB/1000 cutout |
| Legacy Surveys DECaLS DR10 (portal.nersc.gov) | coadd tiles g/r/z | freely downloadable; cite | b/c/d | 1–2GB/10 tile |
| ZTF/IRSA refs | science/stack | public; án phép; cite | b/c/d | 6–15GB/100 frame |
| MAST (HST/JWST/TESS) | calibrated | public domain sau window | d (domain gap) | 0.3–1GB/visit |

> **Verified 2026-11-09 (đọc header thật, không suy đoán):** record **23080220 = Seestar
> S30 Pro** (`TELESCOP='S30 Pro_29c6fb9c'`, `INSTRUME=imx585`, 160 mm, 2.9 µm → **3.74″/px**,
> 2160×3840, EXPTIME 2 s) — cùng domain quang học với corpus local
> (`S30 Pro_98338f53`, 2.640 frame, 10 s). `.22970298` và `.17843622` **chưa tải → chưa
> verify**; phải đọc `TELESCOP/INSTRUME/FOCALLEN` trước khi trộn vào train
> (S50 = imx462, 1920×1080 — khác domain, phải verify từng record).

## Bẫy pháp lý (đã verify)
- CC BY-NC (vd Zenodo focus-offset record) → cấm train/distillation.
- M35 GitHub (astro53396) — KHÔNG license (all-rights-reserved) + không có FITS → không dùng.
- HSC-SSP: policy registration-bound → tránh. DSS/GSC copyright → tránh.
- PS1: giới hạn 10 threads; không bulk mirror.

## Khuyến nghị
1. **Zenodo Seestar campaigns** = nguồn duy nhất *đúng domain* (Seestar raw OSC) + CC BY 4.0 → ưu tiên cho fine-tune/calibration/cross-field.
2. PS1 cutouts: nhanh, rẻ, dùng cho noise/background stats (c) + diversity (b/d).
3. Tải 1–3h; D: cần ~150GB trống (hiện ~110GB → gọn pool đầu).
4. Sau khi kéo về: repack → crops chuẩn training; kiểm SHA-256 từ API metadata.

## Ghi chú
Chờ Alcyone v1 battery xong rồi mới kéo pool lớn (tránh tranh GPU/đĩa với train). PS1 tiện để thí điểm gate cross-field ngay.
