# ALCYONE CONFERENCE — RESOLUTION (2026-11-09)

> Hội nghị 4 phiên: Bayes-theory · Detection-statistics · Algorithm-design · Adjudicator.
> Mọi ref verified (PAU 2611.05447, deepCR 1907.09500, ASTERIS 2602.17205,
> AstroSURE 2604.16793, Noise2Astro 2209.07071).

## Chẩn đoán (hợp nhất)
1. Gate cũ `0.90@8 ADU/frame` **phi vật lý**: ở σ_sky=28 (frame đơn), sao 8 ADU ≈ 0.02σ aperture.
   0.21 = noise floor tại FPR≈21% (z=20.1 vs 1%); số âm chứng minh metric không phải xác suất → **loại**.
2. Bayes: unbiased recovery cần **A/σ_eff ≳ 5**; σ_eff = 28/√N.
   - A=8: cần N≈300–470 (σ_eff≈1.3–1.6) để đạt ≥0.90.
   - A=16: N≈100; A≥32: N≈36.
3. L1 (median) = kẻ giết flux mờ nhất; **L2 (posterior-mean)** + matched-filter term là tối ưu gần Bayes.
4. ELU(α=0.1) có DC dương + không chặn trên → over-subtraction; thay bằng **bounded gain ±1** (tanh) trong chuẩn hoá σ.

## Quyết định (D1–D8)
- **D1**: train ở σ_train = σ_eff(N=100) = 2.8 ADU (master emulation); fallback N=300.
- **D2**: loss = L2 (masked) + λ·matched-filter (ψ̄⋆r)² + μ·aperture-flux²; λ=1.0, μ=0.5; anomaly mask áp mọi term.
- **D3**: thay canary bằng battery FPR-calibrated (G1–G7) — C(64)≥0.90, C(32)≥0.30, flux-ratio ±0.1 mag @≥5σ, null aperture, whiteness |ρ₁|≤0.10, PSF integrity, M87 holdout, ≥5 seeds×2 runs, cấm best-of-k.
- **D4**: thứ tự rẻ trước (whiteness/PSF → null → flux-ratio → completeness → M87).
- **D5**: 30k iters, star-heavy amp 8–64 ADU (master units), sidecar `{sigma_ref:2.8, mode:master_gaussian}`.
- **D6**: N2V + model 20k cũ = baseline; teacher distillation pre-gated (phải beat model mới trên battery).
- **D7**: determinism bitwise; báo cáo đủ seeds, không chọn best.
- **D8**: giữ U-Net 1.1M; không đổi architecture.

## Pipeline
Step 0 battery self-check (pure noise) → Step 1 retrain σ=2.8×30k → G1 synthetic (5 seeds×2 runs) → Step 3 inject 6 masters thật (không M87) → Step 4 M87 holdout (sha256 audit) → Step 5 head-to-head vs N2V/20k cũ → ship.

## Không làm
Không đuổi 0.90@8/frame · không best-of-k · không teacher trước pre-gate · không N=36 mục tiêu · không đổi architecture · M87 không bao giờ vào training.

## Risk register
L2 halo (tanh cap + gate halo) · MF overfit PSF synth (eval PSF thật + M87) · σ_train lệch deployment (khai báo depth + telemetry σ_eff) · cỡ mẫu (250/bin; 5000 aperture nếu sát ngưỡng) · M87 leakage (sha256 audit).
