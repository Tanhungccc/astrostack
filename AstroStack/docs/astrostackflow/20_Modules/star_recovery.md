---
tags: [module, sao]
aliases: [star_recovery, Phục hồi sao, Suppressed stars]
cap-nhat: 2026-11-11
nguon: [src/astrostack/star_recovery.py, docs/08_PROGRESS.md, docs/09_HANDOFF.md]
---

# star_recovery

> [!summary] Vấn đề gốc
> Camera Seestar chạy **AI denoise per-frame**. Nó ăn luôn sao thật: đo trên 40 frame chỉ còn **5/40** giữ sao. Sigma-clip sau đó xoá nốt những mẫu sáng còn sót → master "sạch" nhưng **không có sao**.

## Ý tưởng

Không thể lấy lại thứ đã bị xoá khỏi từng frame. Nhưng nếu một ngôi sao bị ăn ở **hầu hết** frame, nó vẫn còn dư âm ở một số frame. `recover_suppressed_stars` tìm dư âm đó, kiểm chứng chéo nhiều frame, rồi blend lại vào master.

## Pipeline

```
master (3,H,W) + danh sách frame
 → chuẩn bị evidence từng frame (calibrate + warp + normalize)
 → diff = frame − master
 → candidate: local max + z + compactness + elongation
 → cross-frame consistency ≥ min_frames
 → temporal gates (span ≥5% stack, median gap ≥2)  ← chống burst
 → fit PSF geometry MỘT lần trên shared excess
 → per-plane amplitude refit
 → blend A = max(A_lsq, F/V)
```

## Vì sao cần temporal gates

Một knot sáng 3–4 px xuất hiện thành **burst** ở frame 71–75, 112–116. Shape gates không loại được (nó compact, tròn). Chỉ có phân bố thời gian mới phân biệt: trail/knot đến theo cụm, sao thật rải đều.

## Con số đã đo

| Thí nghiệm | Kết quả |
|---|---|
| 825 frame, strict priors | 118k pixel blended, sao + Helix quay lại |
| Flux recovery (fix 2026-11-06) | median 0.731 → **0.909** ở sao sáng ≥10σ |
| Neighbor aperture | 0.866 (không làm hỏng sao lân cận) |
| Gaia cross-check | 90/252 recovered MATCH, 162 no-match (chủ yếu faint neutral 300 ADU) |

> [!warning] Không đạt 100% flux
> 8/16 sao mờ không bao giờ được blend vì temporal gap gate loại chúng như satellite. Đây là trade-off có chủ ý: thà thiếu sao mờ còn hơn thêm phantom 60k ADU.

## Bẫy

- `--star-recovery` **cần `--cfa-split`** (làm việc trên plane). Không có → `StackError`.
- Threshold MAD sụp khi N=825; phải dùng robust scale + frac filter, nếu không blend hàng triệu pixel.
- Blend compact-Moffat under-adds wings → aperture flux chỉ 0.43–0.92. Fix `A = max(A_lsq, F/V)`; đừng bỏ.
- `psf_fdr` chậm (~40 phút/150 frame) và **không cải thiện đo được** so với legacy → giữ legacy làm chuẩn.

## Test bảo vệ

`test_star_recovery.py`, `test_firststep_star_recovery.py`, `test_stack_star_preservation.py`, `test_faint_detection.py`.

## Liên kết

- [[sentinel]] · [[quality]] · [[Bài học điều tra]] · [[CFA debayer và pattern]]

> [!question]- Tự kiểm tra
> 1. Vì sao không thể "phục hồi" bằng cách chạy lại stack không sigma-clip?
> 2. Temporal gate giải quyết hiện tượng gì?
> 3. Vì sao flux trung bình chỉ đạt ~0.91?
