---
tags: [bai-hoc, do-luong]
aliases: [Flux gate, Aperture photometry, Eagle flux]
cap-nhat: 2026-11-11
nguon: [reports/eagle_flux_20261111/REPORT.md, scripts/restack_master_v3.py]
---

# Đo flux sao

> [!summary] Bài học
> "Master mất flux" là một **kết luận đo lường**, không phải quan sát trực tiếp. Nếu aperture quá chặt hoặc PSF giãn, gate sẽ báo FAIL dù không có sao nào biến mất.

## Phép đo cũ (và vì sao nó sai)

`restack_master_v3.compare_star_flux`: aperture **r = 7 px**, annulus 10–14, 60 sao sáng nhất của frame 0, lấy **tổng** flux.

| Chỉ số | Eagle 344 frame |
|---|---|
| sum ratio | **0.753** (report: 0.756) |
| median per-star ratio | **0.408** |
| sao có ratio < 0.5 | 56% |
| sao có ratio 0.8–1.2 | 10% |

Tổng bị vài sao sáng chi phối; đa số sao "mất" hơn nửa flux — nhưng đó là vì **flux tràn ra ngoài r = 7**.

## Ba phép đo độc lập

| Phép đo | Kết quả | Diễn giải |
|---|---|---|
| aperture ratio theo bán kính | 0.071 / 0.037 / 0.040 (inner/mid/outer) | **phẳng** → không phải smear do rotation |
| peak ratio theo bán kính | 0.687 / 0.686 / 0.689 | phẳng → không phải mép bị nhoè |
| fit Gaussian 2D, `2πAσ²` | σ 0.90 → **1.53 px**, model flux **0.807** | PSF giãn 1.72×; **không mất photon** (injection 0.9992/kênh) — flux hụt là do aperture r=7 quá chặt |

## Thí nghiệm phủ định

Chọn **25% frame sắc nhất** (86/344) rồi stack lại:

| Master | NSTACK | σ PSF | model flux |
|---|---|---|---|
| đầy đủ | 344 | 1.53 | 0.81 |
| sharp25 | 80 | **1.67** | **0.81** |
| 20 frame đầu | 20 | **1.45** | **1.04** |

=> **Frame selection không sửa được.** 20 frame đã σ 1.45 → PSF giãn là **per-frame**
(không phải tích luỹ theo N). 20 frame giữ flux 1.04 → flux 0.81 của master đầy đủ chủ yếu là
trung bình transparency/reference, không phải stack xoá sao.

### Kiểm chứng quyết định: injection–recovery

Chèn sao Moffat flux 127.897 ADU vào 5 frame, bù shift để rơi đúng (1000,400), stack `--register-grbg`:
thu hồi **127.790 / 127.789 / 127.760** (R/G/B) = **0,9992 mỗi kênh**, peak offset **(0,0)**.
=> Đường stack **không mất photon**. Mọi con số "flux 0,68–0,81" là **PSF giãn + aperture quá chặt**, không phải mất flux.
Fix đúng là giảm PSF giãn (CFA drizzle, bỏ warp-trước-scatter), không phải "cứu flux".

## Vậy nguyên nhân là gì

Còn lại hai khả năng, chưa chốt:

1. **Sai số sub-pixel của lattice** trên field Eagle (docstring ghi p50 0.13 px trên M42, chưa đo lại trên Eagle).
2. **Nội suy warp** (Keys cubic) làm mỗi frame mờ thêm ~1.2 px trước khi cộng.

Cả hai đều **không** được sửa bằng block-stacking theo thời gian — block vẫn dùng cùng estimator và cùng warp.

> [!warning] Trước khi làm T2
> Đo residual shift sau khi align (centroid của 2 frame) và so σ PSF của master 20 frame vs 344 frame. Nếu 20 frame đã σ ~1.5 → lỗi per-frame, không phải tích luỹ.

## Quy tắc đo flux từ nay

1. **Báo cáo cả ba**: aperture ratio, peak ratio, `model_flux = 2πAσ²`.
2. **Chia theo bán kính** — nếu không phẳng, mới nghĩ đến rotation.
3. **Aperture phải ≥ 2×FWHM**; r = 7 chỉ hợp lệ khi FWHM ~3 px.
4. **Không dùng một con số tổng** làm gate duy nhất.
5. Gate nên tách: `flux_loss` (model flux < 0.8) vs `psf_broadening` (σ ratio > 2).

## Liên kết

- [[registration]] · [[star_recovery]] · [[Kiểm thử và golden tests]] · [[Nợ kỹ thuật và rủi ro]]
- Report: `reports/eagle_flux_20261111/REPORT.md`

> [!question]- Tự kiểm tra
> 1. Vì sao sum ratio 0.75 nhưng median per-star chỉ 0.41?
> 2. Phép đo nào phân biệt "PSF giãn" với "mất flux"?
> 3. Vì sao frame selection không sửa được PSF giãn?
