# Card 44 — PCC v2: engine vật lý XP-spectra × sensor response (SPCC-parity)

**Date:** 2026-11-15 · **Status:** draft — implementation next
**Supersedes:** phần expectation model của `photometric_calib.py`
(BP-RP → Ballesteros Teff → blackbody → sRGB, card 40)
**Evidence:** card 43 §12 (head-to-head, bench_spcc_reimpl_20261115.json)

## 1. Bài toán

Expectation model hiện tại (blackbody→sRGB) thiếu sensor response → gains
lệch hướng B so với Siril trên M45/M33 (1.40–1.44 vs 0.84–0.92), gain gate
[0.5,2.0] rớt oan trên fit r² 0.71–0.91. PoC card 43 §12 chứng minh: dùng
XP spectra thật (L1x packs) × sensor response curves + linear fit +
whiteref-eval reproduces Siril ≤2% (M45) / ≤8% (M33).

## 2. Thuật toán (spec từ Siril, reimplement sạch — không copy code GPL)

Tài liệu spec: `src/algos/photometric_cc.c:372-665`,
`src/algos/spcc.c:88-120, 230-247` (Siril 1.4.5, đọc 2026-11-15,
shallow clone `/tmp/siril_src`).

1. **Per-star spectrum** từ L1x pack (`decode_xp_sampled_records`,
   có sẵn): flux W·m⁻²·nm⁻¹ trên grid 336–1020nm step 2nm.
2. **Photon weighting** (`flux_to_relcount`): y ×= λ, normalise tại
   550nm (index 82).
3. **Instrument response** R_ch(λ) = sensor_ch(λ) × filter(λ). Sensor +
   filter curves: user-installed JSON (schema = Siril spcc-database,
   GPL — pack sẽ KHÔNG ship; mặc định bundled = generic CMOS 47-47-47
   hoặc query SVO; item "sensor profile" trong GUI Installer).
4. **Expected ratio**: F_ch = trapz(spectrum × R_ch), crg = F_R/F_G,
   cbg = F_B/F_G.
5. **Photometry**: PSF-fit photometry tại vị trí catalog (FORCED — không
   cần detect; bài học NGC 7293). Bắt đầu bằng aperture + PSF-fit
   (Gaussian χ²) như Siril `psf_get_minimisation`; aperture thuần chỉ
   dùng khi S/N cao.
6. **Linear fit** (repeated median fit, có sẵn ở ta:
   `_repeated_median_fit`): image_ratio = a + b·catalog_ratio.
7. **White reference**: spectrum của whiteref (mặc định = Teff 6500K
   blackbody scaled; lựa chọn khác = galaxy SED packs) × R_ch → wrg, wbg.
   K_R = 1/(a + b·wrg), K_G = 1, K_B = 1/(a + b·wbg), max-normalise.
8. **Uncertainty per gain** (mới — Siril không có): từ scatter của fit
   (deviation) + số sao: σ_K ≈ K × max(dev_rg, dev_bg)/√n_good; ghi vào
   `PCCProvenance.gain_uncertainty`. Gate mới: K phải lệch 1 nhiều hơn
   2σ_K mới áp dụng (else giữ star_wb + label).

## 3. Teff white point

- L0/L1 pack astro record có `teff_k` (đã decode ở card 42); L1x đủ.
- White point mặc định: **Teff 6500K** blackbody (giữa A0V 9700K và
  G2V 5800K; Siril SPCC mặc định "Average Spiral Galaxy" ≈ SED galaxy
  trung bình). Cho user chọn trong GUI: Teff (2800–30000K) hoặc SED
  preset. Rationale: quantified, không GPL-packable, đủ cho astro.
- So sánh Siril "Average Spiral Galaxy": dùng file whiteref của họ chỉ
  trong BENCH (không ship).

## 4. Gates v2 (giữ tinh thần card 40, đổi ngưỡng theo v2)

- `too_few_matches` → `too_few_phot_stars` (n_good < 20; Siril warn < 20,
  error < 5).
- `gain_outside_sanity_bounds` giữ [0.5, 2.0] nhưng áp cho K v2 (đã
  bao gồm whiteref + sensor response — gains dự kiến nằm gần 1 hơn).
- MỚI `fit_scatter_too_high` (dev > 0.1 dex, như Siril's imprecise
  warning → vẫn cho qua nhưng WARN + ghi provenance; > 0.3 → fallback).
- MỚI `gain_not_significant` (|K−1| < 2σ_K → giữ star_wb, loud label).

## 5. File map

- `src/astrostack/celestial/calib/photometry_psf.py` — PSF-fit photometry
  (pure, xp-agnostic; golden test trên synthetic PSF).
- `src/astrostack/celestial/calib/synphot.py` — response-curve loader
  (JSON schema) + integrate_xpsampled + flux_to_relcount (pure, golden
  trên vector known).
- `src/astrostack/photometric_calib.py` — v2 engine thay expectation cũ
  (giữ v1 làm `method="photometric_gaia_v1"` opt-in cho parity anchor).
- Response JSON: `data/calib/sensor_profiles/` (user-installed, dạng
  schema Siril; không redistribute curve GPL trong exe).

## 6. Test plan

- Golden: synthetic star (known SED) qua response curves → expected
  ratios chính xác trapz tay.
- Parity: v2 trên M45/M33 phải cho K khớp bench §12 trong 1% (regression
  gate); v1 giữ nguyên như anchor.
- NGC 7293 là acceptance test của PSF photometry (scatter < 0.3 dex).
- GPU: không cần (1-D integrations, numpy đủ; measure-first).

## 7. Perf budget

- Per star: trapz 343-pt × 3 channels + PSF fit ~ O(100µs); 2000 sao
  < 1s trên M45 4K. Vector hoá được (batch fit).
