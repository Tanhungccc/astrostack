# Research Card — Tilt + aberration analysis module (vượt ASIFitsView)

- Date: 2026-11-07 · Status: draft (chờ user duyệt)
- Target phase: P-analysis · Plan ref: BUILD_PLAN_FROM_SCRATCH.md §11 item 18
- Primary digest(s): reports/research_20261107/43_asif_tilt_aberration.md (REA-verified) · 42 (HFR)
- Reference baseline: ASIFitsView 1.22 (exe sha256 c9848e26…, decompiled-verified)

## 1. Goal
Post-stack analysis report: **tilt** (plane-fit thật, px/px + arcmin khi có WCS) +
**aberration** per-zone classification — vượt baseline ASIFitsView (chỉ quadrant-stat + 9 crop
visual). ASIF-parity mode giữ làm comparison.

## 2. Algorithms
1. **ASIF parity mode** [verified — digest 43 §3, decompiled]:
   - Partition: 4 quadrant chia từ tâm + center circle `r < 0.25·halfDiag`.
   - Zone stat = **mean của top 75%** zone HFDs (bỏ floor(0.25n) nhỏ nhất — FUN_14005af30).
   - Gate: ≥21 sao, đủ 5 zone non-empty, else empty result (không đoán).
   - Arrows: `d_k = R·(1+(q_k−q̄)/q̄)`, `R = 0.25·full diagonal`, angles 315/45/225/135°;
     payload 5 floats [TL,TR,BL,BR,CENTER] px.
2. **AstroStack upgrade — plane fit** [mới, vượt ASIF]:
   - Per-star HFD (từ card 44) → robust LSQ plane `z = a·x + b·y + c`
     (trim k-σ 2 vòng, k=2.5) → tilt vector `(a,b)`, magnitude, direction.
   - **arcmin** = slope × diag_px × plate_scale_as/60 — chỉ khi có WCS (plate_scale
     3.74″/px seed từ R6); không WCS → chỉ px, JSON ghi `units: "px"` (không fake số).
3. **Aberration classification** [mới — ASIF KHÔNG có]:
   - Curvature: `HFR(corner zones) / HFR(center)` ratio theo bán kính chuẩn hóa.
   - Coma hướng: fit gradient HFD theo góc (asymmetry index per quadrant cặp đối).
   - Ngưỡng phân loại = đo trên frames50 (open Q1) — không chốt số trừ khi có measure.
4. Detection parity với ASIF (chỉ khi so-sánh): GaussianBlur 3×3 → threshold mean+3σ →
   size ∈ [1.5, 30) px, green channel (digest 43 §2) — mode riêng, không phải default.

## 3. Data flow
In: stacked master `(H,W)` luminance + centroids + HFD (card 44) + optional plate_scale.
Out: `TiltReport` JSON sidecar `{tilt: {px: [a,b,c], arcmin: …|null, direction_deg},
zones: [TL,TR,BL,BR,CENTER], asif_arrows: [4 tips], aberration: {curvature, coma,
confidence}, n_stars, gate_passed}` + GUI report card. Không đụng FITS.

## 4. File map
- TẠO `src/astrostack/analysis/tilt.py` (thay file cũ cùng tên — cũ có `_estimate_fwhm`
  2.355·std SAI, digest 42 — xóa khi port).
- TẠO `src/astrostack/analysis/report_schema.py` (JSON schema + units).
- SỬA GUI `main_window.py` — report card panel (sau annotate_check pattern).

## 5. Interfaces
```python
def tilt_report(hfd: xp.ndarray, xy: xp.ndarray, *,
                plate_scale_as: float | None = None,
                asif_parity: bool = False) -> TiltReport  # pure
def aberration_classify(hfd: xp.ndarray, xy: xp.ndarray, *,
                        thresholds: AberrationThresholds) -> AberrationReport
```

## 6. Params & defaults
| Param | Default | Nguồn |
|---|---|---|
| min_stars | 21 | ASIF decompiled (digest 43) |
| center_radius | 0.25·halfDiag | ASIF decompiled |
| zone_stat | mean top-75% | ASIF FUN_14005af30 |
| arrow_R | 0.25·diagonal | ASIF decompiled |
| trim_k | 2.5 | đo (robust LSQ chuẩn) |
| curvature/coma thresholds | TBD (open Q1) | đo trên frames50 |

## 7. Edge cases
- <21 sao hoặc zone rỗng → `gate_passed: false` + reason string (không đoán, ASIF also empty-emit).
- Mono file: same path (green channel chỉ là ASIF choice cho OSC).
- WCS thiếu → arcmin = null (explicit), không convert ước lượng.
- Sao cụm sát nhau → HFD phồng: dùng usable mask từ card 44.
- Frame đã crop/crop-margin: diagonal tính trên frame hiện hành.

## 8. Test plan
- Golden ASIF-parity: synthetic zone sizes [tl,tr,bl,br,c] → arrows khớp công thức
  `d_k` từng phần tử (verify lại decompile — mọi hằng số có nguồn digest 43).
- Plane-fit recovery: synthetic `HFD = 2.0 + 3e-4·x − 2e-4·y` + noise → (a,b) ±2%;
  outliers 10% → vẫn đúng (robust trim).
- Gate: 20 sao → `gate_passed=false`; 21 sao → true.
- JSON schema round-trip test.
- Gates: `tests/test_analysis_tilt.py::test_*`.

## 9. Perf budget
Toàn bộ <5 ms sau khi có HFD (chỉ LSQ 21-2000 điểm + zone sums). Không cần GPU.

## 10. Fallback policy
Gate fail → report `gate_passed:false` + telemetry counter; KHÔNG fallback sang đoán.
Plate-scale thiếu → arcmin null, không substitute.

## 11. Open questions
1. Ngưỡng curvature/coma phân loại — cần đo phân bố trên frames50 (files khỏe vs tilt)
   trước khi chốt; gate: card 45 blocked tới khi có measure.
2. `sizeB = HFD` của ASIF chỉ inferred từ tooltip (core FUN_140056cb0 chưa decompile) —
   chỉ matters nếu muốn parity tuyệt đối số với ASIF; AstroStack tự define HFD chuẩn.
3. GUI hiển thị arrows kiểu ASIF hay heat-map HFR per zone — hỏi user lúc implement UI.
