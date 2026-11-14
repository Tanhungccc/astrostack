# PLAN — Seestar S30 Pro star-science projects (feasible, 2026-11-09)

> Nguồn: research digest verified (2026-11-09, agent + ZWO official + Zenodo/AAVSO/BAA).
> App/photometry pipeline: **build sau** (defer). AstroStack xử lí FITS (stack/WCS/centroid) dùng chung.

## Instrument (verified)
- 30mm f/5.3 ED, sensor IMX585 8.3MP, 3.7–4.3″/px, FOV 4.6°; UV/IR-cut + dual-band OIII/Hα; KHÔNG Johnson V.
- Photometry mode: CSV/exposure, comps Gaia G, mag err thực tế 0.075–0.105.
- Limit: ~1 mag nông hơn S50 → target ≲12 mag (photometry).

## Dự án khả thi (xếp hạng)

| # | Dự án | Target | Cadence | Metadata bắt buộc | Ghi chú |
|---|---|---|---|---|---|
| P1 | **EB/contact binaries O−C** (SW Lac + mở rộng 2–4 EW/EB thấy từ Hungary) | 8–12 | liên tục |i–2h/đêm | band "WG" + comps Gaia G | chính: times of minima → AAVSO EB list |
| P2 | **RR Lyrae maxima timing** | 8–11 | vài đêm | ≥5 điểm quanh max | replicate Dai&Dai (13 sao) |
| P3 | **Asteroid rotation LCs** | 9–12 | vài giờ | chống trail; motion check | Vesta-class |
| P4 | **Mira/LPV monthly** | 2–8 | hàng tháng | cố định comps + exposure; tránh saturation | chu kỳ dài |
| P5 | **Wide double-star astrometry** | 6–12 | epochs | cặp ≥4–6″ | USNO neglected pairs |

## Không khả thi (đã loại)
Exoplanet transits (noise 0.08 ≫ dip 1–3%) · δ Scuti biên độ nhỏ · SN ngoài thiên hà · CMD tuyệt đối · starspot cycles dài hạn (marginal).

## Cảnh báo bắt buộc
1. Focus-dependent photometric offsets (Akella 2026) → re-solve comps sau mỗi focus.
2. Gaia G ≠ V (vd T CrB lệch 0.8) → cấm magnitude tuyệt đối; dùng "WG" + ghi chú.
3. Update app có thể thay đổi photometry → re-validate sau mỗi update.
4. Airmass >2.5 cắt; mùa đông Esztergom ưu tiên target phía E/W ngắn.

## Deferred (build sau)
- `seestar_photometry.py`: parse CSV + phase fold + plots (style `szamosphoto-maker/Seestar-photometry`: viridis_r error colorbar, running median 15, annotation panel, title "<TARGET> — Seestar S50 photometry" → sửa label cứng S50).
- Wire vào AstroStack gates làm photometric diagnostics bên ngoài cho Alcyone.

## File gốc tiện ích
`vag/hedgehog` n/a · Models: `astro53396/M35-photometry-full-data` (S50 validation) · Dai&Dai Zenodo 10.5281/zenodo.23226808 / .22970298 / .23080220.
