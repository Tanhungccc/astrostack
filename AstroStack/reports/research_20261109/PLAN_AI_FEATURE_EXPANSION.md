# PLAN — Nâng cấp tính năng bằng AI (tận dụng Alcyone) — 2026-11-09

> Research agent đã verify (arXiv/GitHub/Wayback). Chi tiết: digest trong session.
> Nguyên tắc: independent implementation + self-trained weights (tránh copyleft/non-commercial).

## Ma trận ứng viên (tóm tắt)
| # | Bước | Ý tưởng AI | Chi phí | Rủi ro | License |
|---|---|---|---|---|---|
| a | cosmetic | **CR/hot-pixel mask học được** (deepCR/Cosmic-CoNN style) | nhỏ–vừa | thấp–vừa | tự train = an toàn |
| b | bg/deconv mask | học star–galaxy mask (AutoSourceID) | vừa–lớn | vừa | độc lập |
| c | PSF/deconv | PSF từ master đã denoise (FiDeR/PSFGAN) | nhỏ | thấp | — |
| d | registration/faint | **đưa master denoised vào detection** (psf_fdr, star detection) | rất nhỏ | thấp | — |
| e | quality | encoder transfer → telemetry scorer | vừa–lớn | vừa | — |
| f | deconv | AI deconvolution | — | **CAO (hallucination)** | KHÔNG làm default |
| g | background | learned bg (GraXpert-like) | vừa–lớn | vừa | weights CC BY-NC-SA → cấm bundle |
| h | stacking | ML frame-weighting | vừa–lớn | cao | nghiên cứu sau |
| i | đa bước | N2N/N2V-style (đã có n2v) | nhỏ | thấp | — |
| j | photometry | đo trên master denoised (đã plan) | nhỏ | thấp | — |

## License audit (đã verify)
- deepCR: BSD-3 ✅ · Cosmic-CoNN: **GPL-3.0** (không bundle weights, tự train) · StarNet v1 weights CC BY-NC-SA (đã loại từ trước) · GraXpert code GPL-3.0 + AI weights **CC BY-NC-SA** (cấm bundle).
- Kết luận: policy "tự train" giữ ta sạch.

## Roadmap đề xuất
- **P0** (2–4 ngày): routing master denoised vào registration star detection + psf_fdr (`registration/star_alignment.py`, `faint_detection.py`, `ai/model_manager.py`).
- **P1** (3–6 tuần): head CR/hot-pixel mask trên Alcyone (sidecar masks, assist `cosmetic.py` dưới confidence calibrate; card mới theo template 28).
- **P2** (1–2 tuần): PSF stats từ master cleaned (`quality/psf.py` + Gaia SPCC cross-check).
- **P3** (4–8 tuần): encoder transfer → quality scoring (labels từ injection-recovery).
- **P4** (research): ML frame-weighting; LOẠI trừ AI deconv default.

## Điểm chốt
P0+P1 tấn công 2 pain point lớn nhất (faint-field registration, CR mask classic) với chi phí rẻ nhất sau Alcyone v1.
