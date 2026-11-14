# Card 54 — Retrospective Conference: Session 2026-11-08 review (items 26/27 + card 49)

Ngày: 2026-11-08 · Nguồn: 3 agents (SCIENCE / INTERACTIONS / RED) — read-only, không sửa code.
Scope: review ngược từ khúc cuối session về đầu: **item 26** (bc530cc), **item 27** (0d5b34c), **card 49** (42d6553).

---

## 1. Verdict table (tổng hợp 3 agents)

| Claim / code | Verdict | Bằng chứng |
|---|---|---|
| 26: residual gate "DAOPHOT closure" | **KILLED (HIGH-1)** — no-op vật lý: `resid ≡ 0` vì `region = before + effective` theo construction; blend lệch tâm được giữ nguyên (đo: nhánh revert dead code) | SCIENCE |
| 26: falsification placement 0.000px | **AMENDED** — truth = design target (world-anchored) ⇒ registration error bị triệt tiêu khỏi metric; chỉ đo centroid precision trên synthetic sạch | RED |
| 26: "clones 0" = FP=0 | **KILLED** — metrics chỉ chấm 20 blends trong 8px của target; **100 blends còn lại** (cách 22–708px, median 229) chưa được đối chiếu baseline sạch | SCIENCE + RED |
| 26: flux 1.010/1.094 | survives (caveated) — aperture tự-matched tại recovered peak + có thể crowding; band ≤3 vẫn đáng tin tương đối | RED |
| 26: 5-of-40 | amended — sensitivity probe hữu ích nhưng phi-representative (point source tĩnh, không dither/temporal variance) | RED |
| 27: corner B/G 1.003–1.014 | **AMENDED/KILLED as stated** — ranges chỉ đạt SAU `--subtract-bg 256`; neutralize đơn lẻ để B/G ≈1.07–1.08; replicate full chain cho B/G tới 1.021, G/R 0.986 (ngoài range claim) | RED |
| 27: sky ~136/255 | confirmed — bright grey do black-point choice (`black_mad=1.0`), không phải bug; plateau mid-grey đã hết | RED |
| 27: border 200×200 | survives — rim ≤12 levels, không nhiễu đo | RED |
| 49: F1 L=120 5/5, L=60 3/5 | **SURVIVES** — replicate chính xác (avg cov 0.879 / 0.961) | SCIENCE + RED |
| 49: F3 clean FP=0 | **SURVIVES** — 10-30 seeds sạch, floor 2.5 explicit | SCIENCE + RED |
| 49: F3 **star-field** FP=0 | **FAILED (MEDIUM-3)** — mở rộng 50 seeds → 2/50 FP (2 sao thẳng hàng tạo segment; coherence 5.1 vs 5.0; blob gate không bảo vệ core sao nhỏ) | SCIENCE |
| 49: wide-bar reject | amended — vẫn reject (ratio bar 1.225 < 1.5) nhưng **drift card**: card freeze `WIDTH_AMP_RATIO_MIN=3.0`, code=1.5; `RUN_MIN` 3.0 → 0.0 | RED |
| 26: "bounded by construction" | **LOW-4** — LSQ closed-form tỉ lệ outlier (1e6 → −7471); an toàn thật đến từ evidence gate + cap (cũng phồng theo peak nhiễm), không phải bản chất | SCIENCE |
| INTERACTIONS: normalize-fallback mismatch | **HOTFIX cần ngay (medium-high)** — nếu main stack rơi per-tile normalize còn recovery tái ước lượng global → scale lệch âm thầm; cần guard mirror `fits_stack.py:7672` | INTERACTIONS |
| INTERACTIONS: low items | `.gitignore` thiếu sidecar/telemetry; comment stale `render_master.py:168`; OSError unwrapped `star_recovery.py:1820`; docs/11 drift; `cfa_pattern` fallback GRBG; frame shape-skip silent | INTERACTIONS |

## 2. Hotfix bắt buộc theo thứ tự

1. **HIGH-1**: residual gate thật sự phải kiểm tra evidence dư. Thiết kế đúng (theo DAOPHOT + research): blend xong, đo **residual so với master evidence tại vị trí blend** (master gốc + addition) — nhưng vì addition đã cộng đúng, residual = noise thuần; vấn đề thật là **đo lại amplitude/centroid trên vùng sau blend so với kỳ vọng** (dùng `_band_statistics` trên master bị blend so với evidence field). Cách đơn giản + đúng: sau blend, chạy lại `_plane_blend_params` trên patch đã blend → nếu refit amplitude lệch >30% so với amplitude đã ghi → revert.
2. **Falsification v3** (bắt buộc trước khi claim tiếp): (a) truth = observed warp output (`expected_master_pos` từ dx/dy thật); (b) baseline sạch: chạy recovery ON trên 50 frames gốc không injection → mọi blend xa target đếm thành FP; (c) `_clean_position` phải thật sự tránh sao sáng (hiện chỉ tránh injection cũ).
3. **Sentinel star-field FP**: thêm gate mỏng (blob gate mở rộng cho core σ≤1.5°) hoặc nâng coherence_min 5.0→5.5 (đo lại F1+F3) — ghi follow-up P1.
4. **Đối chiếu card/code**: amend card với phân phối post-detrend đo được (WIDTH 1.5, RUN_MIN 0.0) hoặc freeze lại giá trị test.
5. **Item 27**: báo cáo corner balance tách riêng (neutralize vs flatten); cân nhắc black-point retune để sky <0.3.

## 3. Nguồn

Digests: SCIENCE (verified claims table, math audit HIGH-1/MEDIUM-2/MEDIUM-3), INTERACTIONS (call-site audit 8 findings), RED (3 block attacks, mandatory follow-ups 1-5).
