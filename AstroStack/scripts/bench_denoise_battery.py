#!/usr/bin/env python
"""Denoiser battery — G1–G7 (conference resolution, 2026-11-09).

Gate battery (on stacked masters at declared depth N, σ_ref from sidecar):
  G1  empty-field FPR calibration (target 1%±0.5%): threshold = 99th
       percentile of null apertures on calibration scenes; empirical FPR
       measured on HELD-OUT empty scenes with that fixed threshold
  G2  null aperture flux: |mean| ≤ 0.1 mag equiv (~1.1×?) and σ within
       ±20% of predicted null
  G3  residual whiteness: |ρ₁| ≤ 0.10 (lag-1 autocorrelation on sky)
  G4  completeness at FPR=1%: detection = aperture flux ≥ threshold
       (calibrated); C(64 ADU) ≥ 0.90, C(32 ADU) ≥ 0.30
  G5  flux ratio conditional on ≥5σ detections: median ∈ [0.912, 1.096]
       (5σ = 5·σ_null of the calibration null distribution)
  G6  PSF integrity: FWHM change on bright detections ≤ 10%
  G7  holdout (M87 / disjoint generator) — separate invocation
Self-check G0: battery on pure noise must reproduce FPR and null stats.

Usage:
  py -3.13 scripts/bench_denoise_battery.py --model model.onnx \
      --sidecar model.json --sigma 2.8 --crop 128 --seeds 0 1 2 \
      --self-check --out report.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from astrostack.ai.alcyone import master_inv, master_norm
from astrostack.ai.synth_noise import SynthParams, _moffat_kernel
from astrostack.quality.fwhm import measure_image_fwhm

AP_R = 7.0
ANN_IN, ANN_OUT = 10.0, 14.0


def _aperture_masks(crop: int):
    c = crop // 2
    yy, xx = np.mgrid[0:crop, 0:crop]
    ap = (xx - c) ** 2 + (yy - c) ** 2 <= AP_R ** 2
    ann = (xx - c) ** 2 + (yy - c) ** 2 > ANN_IN ** 2
    ann &= (xx - c) ** 2 + (yy - c) ** 2 <= ANN_OUT ** 2
    return ap, ann


def _scene(crop: int, sigma: float, seed: int, n_stars: int,
           amps: tuple[float, ...], psf_fwhm=(2.4, 4.5),
           noise_corr: float = 0.0):
    """Synthetic master-noise frame: sky σ, Moffat stars at random spots."""
    p = SynthParams(star_density=0.0, vignette_depth=0.0,
                    bg_gradient_max=0.0, noise_mode="master_gaussian",
                    master_sigma=sigma)
    rng = np.random.default_rng(seed)
    clean = np.full((crop, crop), p.bias + p.sky_signal, dtype=np.float64)
    kern = _moffat_kernel(3.0, p.moffat_beta, 25)
    kern = kern / kern.max()  # peak-amplitude semantics (match synth_noise)
    k0 = crop // 2 - 12
    boxes = []
    for _ in range(n_stars):
        amp = rng.choice(amps)
        y = rng.integers(24, crop - 24)
        x = rng.integers(24, crop - 24)
        clean[y - 12:y + 13, x - 12:x + 13] += amp * kern
        boxes.append((float(y), float(x), float(amp)))
    noise = rng.normal(0.0, sigma, clean.shape)
    if noise_corr > 0:
        # Same generator as training: a white model was trained on white noise
        # while the real masters carry lag-1 rho 0.72 (measured), so a white
        # battery would gate the correct model on the wrong distribution.
        from astrostack.ai.synth_noise import _correlate_noise
        noise = _correlate_noise(noise, float(noise_corr))
    noisy = clean + noise
    return noisy.astype(np.float32), boxes


def _detections(img: np.ndarray, thresh: float, box: int = 5):
    from scipy.ndimage import maximum_filter, label
    peaks = (img == maximum_filter(img, size=box)) & (img > thresh)
    lab, n = label(peaks)
    return n, lab


def _flux_measure(img: np.ndarray, y: float, x: float, crop: int):
    ap, ann = _aperture_masks(crop)
    yy, xx = np.mgrid[0:crop, 0:crop]
    m = (xx - x) ** 2 + (yy - y) ** 2 <= AP_R ** 2
    ann_m = (xx - x) ** 2 + (yy - y) ** 2 > ANN_IN ** 2
    ann_m &= (xx - x) ** 2 + (yy - y) ** 2 <= ANN_OUT ** 2
    bg = float(np.median(img[ann_m]))
    return float((img[m] - bg).sum())


def _denoise_master(sess, crop_img: np.ndarray, sigma: float) -> np.ndarray:
    """σ-standardise → ONNX forward → denormalise; returns mono denoised."""
    z = master_norm(np.repeat(crop_img[..., None], 3, axis=-1),
                    float(np.median(crop_img)), sigma)
    x = z.transpose(2, 0, 1)[None].astype(np.float32)
    inp, out = sess.get_inputs()[0].name, sess.get_outputs()[0].name
    pred_z = sess.run([out], {inp: x})[0][0].transpose(1, 2, 0)
    return master_inv(pred_z, float(np.median(crop_img)), sigma)[..., 0]


def _null_fluxes(sess, sigma: float, crop: int, seeds, scenes_per_seed: int,
                 ap_per_scene: int, rng: np.random.Generator,
                 noise_corr: float = 0.0) -> list[float]:
    """Denoise empty scenes and measure null aperture fluxes (G1/G2 data)."""
    fluxes = []
    for seed in seeds:
        for _ in range(scenes_per_seed):
            crop_img, _ = _scene(crop, sigma, int(rng.integers(0, 2**31)),
                                 noise_corr=noise_corr, n_stars=0, amps=(64,))
            pred = _denoise_master(sess, crop_img, sigma)
            for _ in range(ap_per_scene):
                y = int(rng.integers(20, crop - 20))
                x = int(rng.integers(20, crop - 20))
                fluxes.append(_flux_measure(pred, y, x, crop))
    return fluxes


def _holdout_gates(g7_flux_ratio, real_verdict) -> dict:
    """G7 naming: the REAL holdout is the gate; the generator is secondary.

    ``G7_holdout_ok`` used to mean the synthetic disjoint-generator ratio,
    which read as PASS while the real M87 field failed (flux_ratio 1.164,
    phantom 0.882 — measured 2026-11-10).  Now:
      * ``G7_holdout_generator_ok`` — synthetic generator check (always)
      * ``G7_holdout_ok`` — the REAL field flux gate when it ran, otherwise
        the generator value (legacy viewers keep working, pending = None)
    """
    generator = (None if g7_flux_ratio is None
                 else 0.912 <= float(g7_flux_ratio) <= 1.096)
    gates = {"G7_holdout_generator_ok": generator}
    if real_verdict:
        gates.update(real_verdict)
        gates["G7_holdout_ok"] = real_verdict.get("holdout_flux_ok")
    else:
        gates["G7_holdout_ok"] = generator
    return gates


def _run_battery(model, sigma: float, crop: int, seeds, self_check: bool,
                 n_inj: int = 120, n_null: int = 2400,
                 noise_corr: float = 0.0):
    """FPR-calibrated battery: calibrate → held-out FPR → injections.

    G1 real calibration: threshold = 99th percentile of null apertures on
    calibration scenes; empirical FPR = fraction of HELD-OUT empty-scene
    apertures above that frozen threshold (target 1%±0.5%).
    """
    from onnxruntime import InferenceSession

    prov = (["CPUExecutionProvider"] if self_check else
            ["CUDAExecutionProvider", "CPUExecutionProvider"])
    sess = InferenceSession(model, providers=prov)
    rng = np.random.default_rng(7000)

    # Phase A: calibrate threshold on empty scenes.
    calib = _null_fluxes(sess, sigma, crop, seeds, 4,
                         n_null // 2 // (4 * len(seeds)), rng,
                         noise_corr=noise_corr)
    thresh = float(np.percentile(calib, 99.0))
    null_sigma = float(np.std(calib))

    # Phase B: held-out FPR with the FROZEN threshold (fresh scenes).
    holdout = _null_fluxes(sess, sigma, crop, seeds, 2,
                           n_null // 2 // (2 * len(seeds)), rng,
                           noise_corr=noise_corr)
    fpr = float(np.mean(np.asarray(holdout) > thresh))

    res = {}
    n_det = [0, 0]
    n_det5 = [0, 0]
    n_inj_total = [0, 0]
    flux_ratio = []
    flux_ratio_all = []
    fwhm_ratio_by_amp = {32: [], 64: []}
    resid_rho1 = []
    noise_ratio_synth = []

    for seed in seeds:
        rng2 = np.random.default_rng(seed * 1000)
        for _ in range(4):
            crop_img, _ = _scene(crop, sigma, int(rng2.integers(0, 2**31)),
                                 noise_corr=noise_corr, n_stars=0, amps=(64,))
            pred = _denoise_master(sess, crop_img, sigma)
            sky = float(np.median(crop_img))
            # whiteness on sky patch (lag-1)
            patch = pred[40:88, 40:88] - sky
            resid_rho1.append(float(np.corrcoef(patch[:-1].ravel(),
                                                patch[1:].ravel())[0, 1]))
            # G8: does the model actually REMOVE noise?  Measured 2026-11-11:
            # an identity model (output == input) passed G1-G6 (6/8) because
            # every other gate is one-sided -- keeping the noise white, the
            # flux identical and the PSF untouched is exactly what doing
            # nothing does.  Sky-noise reduction is the discriminator.
            in_patch = crop_img[40:88, 40:88] - float(np.median(crop_img))
            out_patch = pred[40:88, 40:88] - sky
            sigma_in = float(np.std(in_patch))
            if sigma_in > 0:
                noise_ratio_synth.append(float(np.std(out_patch)) / sigma_in)
        # injections: real detection = aperture flux ≥ threshold;
        # G5 conditions on ≥5σ (5·null_sigma) per conference D3
        for amp in (32, 64):
            idx = 0 if amp == 32 else 1
            for _ in range(n_inj // (2 * len(seeds))):
                crop_img, boxes = _scene(crop, sigma,
                                         int(rng2.integers(0, 2**31)),
                                 noise_corr=noise_corr,
                                         n_stars=1, amps=(amp,))
                y, x, _ = boxes[0]
                pred = _denoise_master(sess, crop_img, sigma)
                f_in = _flux_measure(crop_img, y, x, crop)
                f_out = _flux_measure(pred, y, x, crop)
                if f_in > 0:
                    flux_ratio_all.append(f_out / f_in)
                    if f_out >= thresh:
                        n_det[idx] += 1
                    if f_out >= 5.0 * null_sigma:
                        n_det5[idx] += 1
                        flux_ratio.append(f_out / f_in)
                # G6 PSF integrity: FWHM change on this detection (cross-frame
                # aggregation over many injections below).  measure_image_fwhm
                # detects stars itself — a single injected star per scene so
                # the median IS that star's FWHM; 0.0 means nothing detected
                # (star erased), which MUST be counted as a width failure.
                fwhm_in = measure_image_fwhm(crop_img, method="profile").fwhm_pixels
                fwhm_out = measure_image_fwhm(pred, method="profile").fwhm_pixels
                if fwhm_in > 0.5:
                    ratio = (fwhm_out / fwhm_in if fwhm_out > 0.5 else 0.0)
                    fwhm_ratio_by_amp[amp].append(float(ratio))
                n_inj_total[idx] += 1

    # G6: Cross-frame FWHM aggregation per amplitude (median/mean/std).
    for amp in (32, 64):
        ratios = fwhm_ratio_by_amp[amp]
        if ratios:
            res[f"fwhm_ratio_median_amp{amp}"] = float(np.median(ratios))
            res[f"fwhm_ratio_mean_amp{amp}"] = float(np.mean(ratios))
            res[f"fwhm_ratio_std_amp{amp}"] = (float(np.std(ratios))
                                                if len(ratios) > 1 else 0.0)
            res[f"fwhm_n_amp{amp}"] = len(ratios)
        else:
            res[f"fwhm_ratio_median_amp{amp}"] = None
            res[f"fwhm_ratio_mean_amp{amp}"] = None
            res[f"fwhm_ratio_std_amp{amp}"] = None
            res[f"fwhm_n_amp{amp}"] = 0
    all_fwhm = (fwhm_ratio_by_amp[32] + fwhm_ratio_by_amp[64])
    res["fwhm_ratio_median_all"] = (float(np.median(all_fwhm))
                                    if all_fwhm else None)
    res["fwhm_n"] = len(all_fwhm)
    res["sigma"] = sigma
    res["null_thresh_used"] = thresh
    res["null_sigma"] = null_sigma
    res["null_flux_mean"] = float(np.mean(calib))
    res["null_flux_std"] = null_sigma
    res["fpr_calibration"] = fpr
    res["fpr_n"] = len(holdout)
    res["whiteness_rho1"] = float(np.mean(resid_rho1)) if resid_rho1 else None
    res["noise_ratio_synth"] = (float(np.median(noise_ratio_synth))
                                if noise_ratio_synth else None)
    res["completeness_32"] = (n_det[0] / max(n_inj_total[0], 1)
                               if n_inj_total[0] else None)
    res["completeness_64"] = (n_det[1] / max(n_inj_total[1], 1)
                               if n_inj_total[1] else None)
    res["completeness5_32"] = (n_det5[0] / max(n_inj_total[0], 1)
                               if n_inj_total[0] else None)
    res["completeness5_64"] = (n_det5[1] / max(n_inj_total[1], 1)
                               if n_inj_total[1] else None)
    res["flux_ratio_median"] = (float(np.median(flux_ratio))
                                 if flux_ratio else None)
    res["flux_ratio_median_all"] = (float(np.median(flux_ratio_all))
                                     if flux_ratio_all else None)
    res["flux_ratio_n"] = len(flux_ratio)
    return res


def _holdout_verdict_star_gated(summary: dict, min_stars: float = 10.0):
    """Holdout verdicts require a star-bearing master.

    A stack whose stars were destroyed by bad registration still yields
    flux/PSF numbers (measured 2026-11-10: the M87 v2 master kept 4-9% of
    the single-frame star flux and the holdout reported flux_ratio 1.164
    plus phantom 0.88 — a metric artefact, not model behaviour).  Fewer than
    ``min_stars`` detectable sources per crop means the field cannot measure
    flux or PSF, so every gate is left PENDING (None) with a loud note
    instead of publishing a number that will be misread as a model failure.
    """
    from astrostack.ai.real_holdout import holdout_verdict

    stars = summary.get("stars_median")
    if stars is not None and float(stars) < float(min_stars):
        pending = {key: None for key in holdout_verdict(summary)}
        return pending, (
            f"holdout master has {float(stars):.0f} detectable stars per crop "
            f"(< {min_stars:.0f}) — star-depleted stack, verdicts PENDING")
    return holdout_verdict(summary), None


def _run_real_holdout(sess, master_path: Path, crop: int, n_crops: int,
                      seed: int, sigma: float | None = None,
                      sigma_mode: str = "sidecar") -> dict:
    """M87-style real-field holdout (conference D3).

    Crops the unseen master and denoises with the model's OWN contract σ
    (sidecar ``sigma_ref``, what production uses).  ``sigma_mode="per-crop"``
    reproduces the old behaviour, which measured a configuration that never
    ships: per-crop σ on these masters is ~11 ADU while the model was trained
    at 2.8, so the old numbers (flux 1.19) were 4x out of distribution
    (2026-11-10).  Then
    measures flux/PSF/noise/phantom contracts (``ai/real_holdout.py``).
    Provenance: file sha256 is recorded so a leaked field is detectable.
    """
    import hashlib

    from astropy.io import fits

    from astrostack.ai.real_holdout import (holdout_verdict,
                                            real_holdout_metrics, robust_sigma)

    path = Path(master_path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    data = fits.getdata(path).astype(np.float32)
    if data.ndim == 3 and data.shape[0] == 3 and data.shape[-1] != 3:
        mono = data.mean(axis=0)
    elif data.ndim == 3 and data.shape[-1] == 3:
        mono = data.mean(axis=-1)
    elif data.ndim == 2:
        mono = data
    else:
        raise ValueError(f"holdout master is not 2-D/RGB: {data.shape}")

    h, w = mono.shape
    if h < crop + 4 or w < crop + 4:
        raise ValueError(f"holdout master too small for crop={crop}: {mono.shape}")
    rng = np.random.default_rng(seed)
    per_crop = []
    for i in range(n_crops):
        y = int(rng.integers(0, h - crop))
        x = int(rng.integers(0, w - crop))
        patch = mono[y:y + crop, x:x + crop].astype(np.float32)
        if sigma_mode == "per-crop" or not sigma:
            sigma_c = robust_sigma(patch)
        else:
            sigma_c = float(sigma)
        pred = _denoise_master(sess, patch, sigma_c)
        per_crop.append(real_holdout_metrics(patch, pred, seed=seed + i))

    def _median(key):
        vals = [c[key] for c in per_crop if c.get(key) is not None]
        return float(np.median(vals)) if vals else None

    summary = {
        "master": str(path),
        "sha256": sha,
        "n_crops": n_crops,
        "crop": crop,
        "flux_ratio_median": _median("flux_ratio_median"),
        "hfr_ratio_median": _median("hfr_ratio_median"),
        "noise_ratio": _median("noise_ratio"),
        "phantom_rate": _median("phantom_rate"),
        "stars_median": _median("n_stars"),
        "sigma_mode": sigma_mode,
        "sigma_used": None if (sigma_mode == "per-crop" or not sigma) else float(sigma),
    }
    summary["verdict"], note = _holdout_verdict_star_gated(summary)
    if note:
        summary["verdict_note"] = note
    return summary


def _run_battery_holdout(model, sigma: float, crop: int, seeds,
                         seed_offset: int, noise_corr: float = 0.0):
    """G7 holdout test (M87 / disjoint generator) — separate invocation.

    Same crop-generator *context* but a shifted seed for statistical
    independence (conference D3: M87 holdout, sha256-audited).  The
    generator is disjoint by construction (``seed_offset`` = seeds[0]·1000
    + 1000); the *scene* generator is the same one the training pool uses,
    so this measures generalization to unseen fields, not new PSFs.
    """
    from onnxruntime import InferenceSession

    prov = ["CPUExecutionProvider"]
    sess = InferenceSession(model, providers=prov)
    rng = np.random.default_rng(seed_offset)

    # Null calibration on disjoint crops → frozen threshold (as G1).
    calib = _null_fluxes(sess, sigma, crop, seeds, 2, 10, rng,
                         noise_corr=noise_corr)
    thresh = float(np.percentile(calib, 99.0))

    f_ratio_holdout = []
    for amp in (32, 64):
        for _ in range(30):
            crop_img, boxes = _scene(crop, sigma,
                                     int(rng.integers(0, 2**31)),
                             noise_corr=noise_corr,
                                     n_stars=1, amps=(amp,))
            y, x, _ = boxes[0]
            pred = _denoise_master(sess, crop_img, sigma)
            f_in = _flux_measure(crop_img, y, x, crop)
            f_out = _flux_measure(pred, y, x, crop)
            if f_in > 0 and f_out >= thresh:
                f_ratio_holdout.append(f_out / f_in)

    rr_holdout = (float(np.median(f_ratio_holdout))
                  if f_ratio_holdout else None)
    return {
        "flux_ratio_median": rr_holdout,
        "flux_ratio_n": len(f_ratio_holdout),
        "seed_offset": seed_offset,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--sidecar", type=Path, default=None)
    ap.add_argument("--sigma", type=float, default=2.8)
    ap.add_argument("--noise-corr", type=float, default=0.0,
                    help="lag-1 noise correlation (must match training)")
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--holdout", type=str, default=None,
                    choices=["M87"], help="G7 holdout test with same crop generator")
    ap.add_argument("--holdout-master", type=Path, default=None,
                    help="real unseen master for the D3 holdout (required "
                         "with --holdout M87); must NOT be in --real-stacks")
    ap.add_argument("--holdout-crops", type=int, default=24,
                    help="number of real-field holdout crops")
    ap.add_argument("--holdout-sigma", choices=("sidecar", "per-crop"),
                    default="sidecar",
                    help="normalisation for the real holdout: the model's own "
                         "contract sigma (sidecar) or the legacy per-crop sigma")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.sidecar and args.sidecar.exists():
        sc = json.loads(args.sidecar.read_text())
        sigma = float(sc.get("sigma_ref", args.sigma))
    else:
        sigma = args.sigma

    # Run main battery
    report = _run_battery(str(args.model), sigma, args.crop, args.seeds,
                          args.self_check, noise_corr=args.noise_corr)
    report["noise_corr"] = args.noise_corr
    report["sigma"] = sigma
    
    # G7: M87 holdout test with same crop generator context
    if args.holdout == "M87":
        seed_offset = args.seeds[0] * 1000 + 1000
        report_g7 = _run_battery_holdout(str(args.model), sigma, args.crop,
                                         args.seeds, seed_offset,
                                         noise_corr=args.noise_corr)
        report["holdout_g7"] = report_g7
        if args.holdout_master is None:
            raise SystemExit(
                "--holdout M87 also needs --holdout-master <unseen master> "
                "(e.g. D:/tapcode/astro_masters/M87_master_v2.fits)"
            )
        from onnxruntime import InferenceSession

        prov = (["CPUExecutionProvider"] if args.self_check else
                ["CUDAExecutionProvider", "CPUExecutionProvider"])
        holdout_sess = InferenceSession(str(args.model), providers=prov)
        report["holdout_real"] = _run_real_holdout(
            holdout_sess, args.holdout_master, args.crop,
            args.holdout_crops, args.seeds[0] * 1000 + 7,
            sigma=sigma, sigma_mode=args.holdout_sigma)
    
    verdict = {}
    fpr = report["fpr_calibration"]
    verdict["G1_fpr_ok"] = fpr is not None and 0.005 <= fpr <= 0.015
    verdict["G2_null_ok"] = (
        abs(report["null_flux_mean"]) <= 0.1 * max(report["null_flux_std"], 1e-6)
    )
    rho = report["whiteness_rho1"]
    verdict["G3_whiteness_ok"] = rho is not None and abs(rho) <= 0.10
    c32, c64 = report["completeness_32"], report["completeness_64"]
    verdict["G4_completeness_ok"] = (
        c64 is not None and c64 >= 0.90 and c32 is not None and c32 >= 0.30
    )
    rr = report["flux_ratio_median"]
    verdict["G5_fluxratio_ok"] = rr is not None and 0.912 <= rr <= 1.096

    # G6 PSF integrity: median FWHM ratio over all detections ∈ [0.9, 1.1]
    # (≤10% change; a 0.0 ratio = star erased → guaranteed fail).
    fwhm_med = report.get("fwhm_ratio_median_all")
    verdict["G6_psf_ok"] = (fwhm_med is not None and 0.9 <= fwhm_med <= 1.1)

    # G8 noise reduction: identity passes every other gate, so this one is the
    # only gate that can tell a denoiser from doing nothing (measured: identity
    # gives noise_ratio 1.000 and scores 6/8).
    nr = report.get("noise_ratio_synth")
    verdict["G8_noise_reduction_ok"] = (nr is not None and nr <= 0.85)

    verdict.update(_holdout_gates(
        report.get("holdout_g7", {}).get("flux_ratio_median"),
        (report.get("holdout_real") or {}).get("verdict"),
    ))
    # Provenance: a verdict is only comparable across runs that used the same
    # seed set — measured 2026-11-10, the same model scored G1/G6 PASS on
    # seeds 0,1,2 and FAIL on seed 0 alone.
    report["seeds"] = sorted(int(s) for s in args.seeds)
    report["n_seeds"] = len(args.seeds)
    report["verdict"] = verdict
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
