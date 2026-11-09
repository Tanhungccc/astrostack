#!/usr/bin/env python
"""N-realization canary BIAS probe — replaces the 1-realization canary.

WHY THIS EXISTS
---------------
``scripts/train_alcyone.py::_canary_recovery`` reports a star *flux ratio*
from ONE noise realization.  The aperture SNR there is

    SNR_ap = amp * F_ap / (sigma * sqrt(N_ap))
           = 8 * 11.94 / (2.8 * sqrt(149)) = 2.79      (at amp = 8 ADU PEAK)

so the ratio is a draw from a ~N(1, 1/2.8) distribution, not a measurement:
whenever the denominator realization lands near zero the ratio diverges
(observed 1e6).  Only the MEAN over N realizations measures a bias, and
N >= 64 is what brings the error bar (sigma/sqrt(N), 8x better than one
draw) down to the few-ADU scale where attenuation of a faint star is
visible at all.

    F_ap = 11.94 ADU-of-flux per unit peak, = sum of the peak-normalised
           Moffat (FWHM 3.0, beta 4.765) inside r = 7 px.
    N_ap = 149 px (r <= 7 px aperture), N_ann = 296 px (10 <= r <= 14).

FORMULAS (per realization i, per amplitude amp)
    flux_in_i  = sum_ap(noisy)    - N_ap * median_ann(noisy)
    flux_out_i = sum_ap(denoised) - N_ap * median_ann(denoised)
    bias_ADU   = mean_i(flux_out_i - flux_in_i)                [paired]
    SE         = std_i(flux_out_i - flux_in_i) / sqrt(N)
    sigma_ap   = sigma * sqrt(N_ap)
    flux_ratio = median_i(flux_out_i / flux_in_i)
    phantom_rate = mean_i(|flux_out_i| > 5 * sigma_ap)      (null control)

SECONDARY, DECISIVE ESTIMATOR (CSV columns bias_truth / se_truth)
    flux_true  = amp * F_ap     exactly what was injected: the star is
                                centred on the aperture, and the Moffat
                                wings outside r = 7 are 0.4% of F_ap
    bias_truth = mean_i(flux_out_i - flux_true)
    se_truth   = std_i(flux_out_i - flux_true) / sqrt(N)

WHY TWO ESTIMATORS (both unbiased; only the SEs differ)
    The paired estimator carries the input aperture-noise variance, which
does not cancel the way it looks: the annulus-median subtraction alone
contributes N_ap^2 * (pi/2) * sigma^2 / N_ann, so
    sd(flux_out - flux_in) = sigma_ap * sqrt(1 + (pi/2) * N_ap/N_ann)
                           = 34.2 * 1.34 = 45.8 ADU     (amp independent)
    => SE(N=64) ~ 5.7 ADU: sees ~6 ADU, blind to a 1 ADU bias.
Referencing the KNOWN injected flux removes that term, leaving only the
network's own flux scatter (measured: 0.5 ADU on the null, ~3 ADU on stars)
    => SE_truth(N=64) ~ 0.5-3.7 ADU: resolves a few-ADU bias at 2-4 sigma.
``bias_ADU`` is reported exactly as specified; ``bias_truth`` is the same
quantity with the noise floor removed, so agreement between the two means
the bias is real rather than an artefact of the reference.

Denoise contract (identical to training, ``train_alcyone.py:93-95``):
``z = (x - median(x)) / sigma`` on 3 replicated channels -> ONNX forward ->
``out = z*sigma + median(x)``.  Inference runs on the CPU EP by default.

SCOPE
    This replaces ``_canary_recovery`` diagnostics only.  The shipping gate
    is the G1-G7 battery (``scripts/bench_denoise_battery.py``).

Usage
    py -3.13 scripts/canary_bias.py --model alcyone.onnx --n 64 \
        --amps 8 16 32 64 --out canary_bias.csv
"""

# CAP-EXCEED(423>400 LOC: 72 lines are the formula/provenance docstring that
# doctrine 6 makes a contract; the executable body is ~300 LOC)
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:  # probe_mirrors_production pattern
    sys.path.insert(0, str(REPO / "src"))

from astrostack.ai.alcyone import master_inv, master_norm  # noqa: E402
from astrostack.ai.synth_noise import (  # noqa: E402
    SynthParams,
    _moffat_kernel,
    synth_crops,
)

AP_R = 7.0  # aperture radius, px (battery G4-G6 convention)
ANN_IN, ANN_OUT = 10.0, 14.0  # background annulus, px
STAR_FWHM = 3.0  # px (the PSF the G1-G7 battery injects)
KERNEL_SIZE = 25  # odd; the Moffat support used everywhere in this repo
PHANTOM_K = 5.0  # 5 sigma_ap phantom-detection threshold (null control)
SEED_STRIDE = 1000  # seed = SEED_STRIDE * amp + i  (deterministic)
PROVIDER_MAP = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}
CSV_FIELDS = ("amp", "n", "bias_adu", "se_adu", "flux_ratio_median",
              "phantom_rate", "snr_in", "bias_truth_adu", "se_truth_adu",
              "notes")
EXIT_BAD_CONFIG = 2  # missing model / unavailable provider / wrong shape
EXIT_NONFINITE = 3  # a measurement came back NaN/inf


@dataclass(frozen=True)
class Measurement:
    """Frozen scene + metric geometry, built once per run."""

    crop: int
    sigma: float
    params: SynthParams
    kern: np.ndarray  # peak-normalised Moffat (amp = PEAK ADU above sky)
    f_ap: float  # injected aperture flux per unit peak
    ap: np.ndarray  # r <= 7 px mask
    ann: np.ndarray  # 10 <= r <= 14 px annulus mask

    @property
    def sigma_ap(self) -> float:
        """Aperture-flux noise, ADU: sigma * sqrt(N_ap)."""
        return self.sigma * math.sqrt(float(self.ap.sum()))

    @property
    def center(self) -> int:
        """Crop centre = star centre = aperture centre (px)."""
        return self.crop // 2


@dataclass(frozen=True)
class Row:
    """One table/CSV row: the measured bias for one amplitude."""

    amp: int
    n: int
    bias_adu: float
    se_adu: float
    flux_ratio_median: float  # NaN on the null row (no star -> no ratio)
    phantom_rate: float
    snr_in: float
    bias_truth_adu: float  # secondary estimator, see module docstring
    se_truth_adu: float
    notes: str

    def fmt_ratio(self) -> str:
        # ASCII-only output: the Windows console is cp1252 and this tool must
        # not depend on PYTHONUTF8 (AGENTS.md gotcha: ONNX export prints U+2705).
        return "n/a" if math.isnan(self.flux_ratio_median) \
            else f"{self.flux_ratio_median:.4f}"


# ---------------------------------------------------------------------------
# Scene + metric building blocks (pure, no I/O)
# ---------------------------------------------------------------------------

def _masks(crop: int) -> tuple[np.ndarray, np.ndarray]:
    """Star-centred (aperture, annulus) boolean masks for a crop."""
    c = crop // 2
    yy, xx = np.mgrid[0:crop, 0:crop]
    r2 = (xx - c) ** 2 + (yy - c) ** 2
    return r2 <= AP_R ** 2, (r2 > ANN_IN ** 2) & (r2 <= ANN_OUT ** 2)


def _star_kernel(p: SynthParams) -> np.ndarray:
    """Peak-normalised Moffat kernel: ``amp`` = PEAK ADU above sky.

    ``_moffat_kernel`` is INTEGRAL-normalised (peak = 0.0834 for FWHM 3 /
    beta 4.765), so a raw ``amp * kern`` would inject a 12x fainter star
    (integral semantics).  ``kern /= kern.max()`` gives PEAK semantics — the
    fix documented in ``synth_noise._one_crop`` (2026-11-09) and the same
    convention the G1-G7 battery injects with.
    """
    kern = _moffat_kernel(STAR_FWHM, p.moffat_beta, KERNEL_SIZE)
    return kern / kern.max()


def _flux_fraction(kern: np.ndarray) -> float:
    """Star flux inside the r=7 px aperture, per unit peak amplitude.

    11.94 ADU-of-flux per ADU peak, i.e. an amp=8 star puts 95.5 ADU inside
    the aperture — against sigma_ap = 34.2 ADU, hence SNR_ap = 2.79.
    """
    c = KERNEL_SIZE // 2
    yy, xx = np.mgrid[0:KERNEL_SIZE, 0:KERNEL_SIZE]
    return float(kern[(xx - c) ** 2 + (yy - c) ** 2 <= AP_R ** 2].sum())


def _measurement(crop: int, sigma: float) -> Measurement:
    """Flat-scene params: master-domain Gaussian noise, no stars/anomalies.

    Every other SynthParams knob is zeroed so the only signal in the crop is
    the single injected star — anything else would leak into the annulus.
    """
    p = SynthParams(
        noise_mode="master_gaussian", master_sigma=sigma, star_density=0.0,
        cr_rate=0.0, hotpix_rate=0.0, streak_rate=0.0, dropout_rate=0.0,
        vignette_depth=0.0, bg_gradient_max=0.0,
    )
    kern = _star_kernel(p)
    ap, ann = _masks(crop)
    return Measurement(crop=crop, sigma=sigma, params=p, kern=kern,
                       f_ap=_flux_fraction(kern), ap=ap, ann=ann)


def _inject(img: np.ndarray, m: Measurement, amp: int) -> np.ndarray:
    """Add the star at the crop centre in place (no-op for the null control).

    Gaussian noise is additive, so injecting after the noise is exactly
    equivalent (same distribution) to injecting before it.
    """
    if amp > 0:
        k0 = m.center - KERNEL_SIZE // 2
        img[k0:k0 + KERNEL_SIZE, k0:k0 + KERNEL_SIZE] += \
            (amp * m.kern).astype(np.float32)
    return img


def _scene(m: Measurement, seed: int) -> np.ndarray:
    """One flat master-noise realization (mono float32) from synth_crops."""
    crop_obj = next(synth_crops(n=1, crop=m.crop, seed=seed, params=m.params,
                                anomalies=False))
    return np.array(crop_obj.noisy[..., 0], dtype=np.float32)


def _net_flux(img: np.ndarray, ap: np.ndarray, ann: np.ndarray) -> float:
    """Aperture sum minus N_ap * annulus median (background-subtracted flux)."""
    return float(np.sum(img[ap] - float(np.median(img[ann]))))


def _denoise(sess, io: tuple[str, str], img: np.ndarray,
             sigma: float) -> np.ndarray:
    """σ-standardised ONNX denoise (train == infer normalisation contract)."""
    inp, out = io
    mono = np.asarray(img, dtype=np.float32)
    sky = float(np.median(mono))  # per-crop median (trainer contract)
    z = master_norm(np.repeat(mono[..., None], 3, axis=-1), sky, sigma)
    x = np.ascontiguousarray(z.transpose(2, 0, 1)[None], dtype=np.float32)
    (pred_z,) = sess.run([out], {inp: x})
    pred = np.asarray(pred_z[0]).transpose(1, 2, 0)
    return master_inv(pred, sky, sigma)[..., 0]


def _mean_se(samples: np.ndarray) -> tuple[float, float]:
    """(mean, std/sqrt(N)) — the bias and its standard error."""
    n = samples.size
    se = float(samples.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return float(samples.mean()), se


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------

def run_amp(sess, io: tuple[str, str], amp: int, m: Measurement, n: int,
            quiet: bool = False) -> Row:
    """Measure the aperture-flux bias of one star amplitude over ``n`` draws."""
    f_in: list[float] = []
    f_out: list[float] = []
    for i in range(n):
        img = _inject(_scene(m, SEED_STRIDE * amp + i), m, amp)
        f_in.append(_net_flux(img, m.ap, m.ann))
        f_out.append(_net_flux(_denoise(sess, io, img, m.sigma), m.ap, m.ann))
        if not quiet and (i + 1) % 16 == 0:
            print(f"  amp={amp:>3d} {i + 1}/{n}", file=sys.stderr, flush=True)

    a_out = np.asarray(f_out, dtype=np.float64)
    sigma_ap = m.sigma_ap
    bias, se = _mean_se(a_out - np.asarray(f_in, dtype=np.float64))  # spec
    bias_truth, se_truth = _mean_se(a_out - amp * m.f_ap)  # noise-free ref
    # Apertures above the phantom threshold are only 'phantoms' when NO star
    # was injected.  With a star present the same statistic is just the
    # detection rate (it was 1.0 by construction and got misread as an 88%
    # phantom rate, 2026-11-10), so it is reported as NaN for amp > 0.
    detect = float(np.mean(np.abs(a_out) > PHANTOM_K * sigma_ap))
    phantom = detect if amp == 0 else math.nan
    snr_in = amp * m.f_ap / sigma_ap  # expected aperture SNR (2.79 at amp=8)
    ratio = float(np.median(a_out / np.asarray(f_in))) if amp > 0 else math.nan
    checked = [("bias_adu", bias), ("se_adu", se), ("snr_in", snr_in),
               ("bias_truth_adu", bias_truth), ("se_truth_adu", se_truth)]
    if amp == 0:
        checked.append(("phantom_rate", phantom))
    for name, value in checked:
        _require_finite(name, value)
    if amp > 0:  # the null row has no star, so the ratio is undefined
        _require_finite("flux_ratio_median", ratio)

    tail = f"truth_bias={bias_truth:+.2f}+-{se_truth:.2f}"
    if amp == 0:
        notes = (f"null control: phantom_rate={phantom:.3f} "
                 f"(|flux_out|>{PHANTOM_K:g}*sigma_ap="
                 f"{PHANTOM_K * sigma_ap:.1f}), sigma_out/sigma_ap="
                 f"{a_out.std(ddof=1) / sigma_ap:.2f}, {tail}")
    else:
        notes = (f"SNR_in={snr_in:.2f}, detect_rate={detect:.3f} "
                 f"(not a phantom rate: a star is present), {tail}")
    return Row(amp=amp, n=n, bias_adu=bias, se_adu=se, flux_ratio_median=ratio,
               phantom_rate=phantom, snr_in=snr_in, bias_truth_adu=bias_truth,
               se_truth_adu=se_truth, notes=notes)


def _print_table(rows: list[Row], m: Measurement) -> None:
    print(f"  {'amp':>3}  {'N':>4}  {'bias_ADU':>9}  {'SE':>7}  "
          f"{'flux_ratio_median':>17}  notes")
    print(f"  {'-' * 3}  {'-' * 4}  {'-' * 9}  {'-' * 7}  {'-' * 17}  "
          f"{'-' * 5}  (sigma_ap = {m.sigma_ap:.1f} ADU/px)")
    for r in rows:
        print(f"  {r.amp:>3d}  {r.n:>4d}  {r.bias_adu:>+9.3f}  {r.se_adu:>7.3f}"
              f"  {r.fmt_ratio():>17}  {r.notes}")


def _write_csv(path: Path, rows: list[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({
                "amp": r.amp, "n": r.n,
                "bias_adu": f"{r.bias_adu:.6f}",
                "se_adu": f"{r.se_adu:.6f}",
                "flux_ratio_median": ("nan" if math.isnan(r.flux_ratio_median)
                                      else f"{r.flux_ratio_median:.6f}"),
                "phantom_rate": f"{r.phantom_rate:.6f}",
                "snr_in": f"{r.snr_in:.4f}",
                "bias_truth_adu": f"{r.bias_truth_adu:.6f}",
                "se_truth_adu": f"{r.se_truth_adu:.6f}",
                "notes": r.notes,
            })


# ---------------------------------------------------------------------------
# Session / CLI plumbing
# ---------------------------------------------------------------------------

def _die(msg: str, code: int = EXIT_BAD_CONFIG) -> None:
    """Loud exit with an explicit code (ASCII-only: console is cp1252)."""
    print(f"canary_bias: {msg}", file=sys.stderr)
    raise SystemExit(code)


def _require_finite(name: str, value: float) -> None:
    """Loud non-finite guard (assert that survives ``python -O``)."""
    if not math.isfinite(value):
        _die(f"non-finite {name}: {value!r}", code=EXIT_NONFINITE)


def _build_session(model: Path, providers: list[str]):
    """Create the ONNX session; never silently accept a provider fallback."""
    if not model.is_file():
        _die(f"model not found: {model}")
    try:
        from onnxruntime import InferenceSession
    except ImportError as exc:  # pragma: no cover - environment issue
        _die(f"onnxruntime unavailable: {exc}")
    wanted = [PROVIDER_MAP[p] for p in providers]
    sess = InferenceSession(str(model), providers=wanted)
    active = sess.get_providers()
    if not active:
        _die("session exposes no execution provider")
    missing = [w for w in wanted if w not in active]
    if missing:
        _die(f"provider fallback refused: requested {missing}, active {active} "
             "(the canary must name the EP that actually served the run)")
    return sess


def _check_model_shape(sess, crop: int) -> None:
    """Fail loud when the model pins a spatial size different from --crop."""
    shape = sess.get_inputs()[0].shape
    for axis in (2, 3):
        dim = shape[axis] if len(shape) > axis else None
        if isinstance(dim, int) and dim != crop:
            _die(f"model input expects {dim} px on axis {axis}, --crop {crop};"
                 f" rerun with --crop {dim}")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="N-realization canary bias probe (replaces the "
                    "1-realization _canary_recovery flux ratio).")
    ap.add_argument("--model", type=Path, required=True, help="ONNX model path")
    ap.add_argument("--amps", type=int, nargs="+", default=[8, 16, 32, 64],
                    help="star PEAK amplitudes in ADU above sky (the amp=0 "
                         "null control is always measured too)")
    ap.add_argument("--n", type=int, default=64,
                    help="realizations per amplitude (>=64 for a usable SE)")
    ap.add_argument("--crop", type=int, default=128, help="crop side in px")
    ap.add_argument("--sigma", type=float, default=2.8,
                    help="master-domain noise sigma, ADU/px (conference D1)")
    ap.add_argument("--out", type=Path, default=None,
                    help="CSV path (default: <model_stem>_canary_bias.csv "
                         "next to the model)")
    ap.add_argument("--providers", nargs="+", default=["cpu"],
                    choices=sorted(PROVIDER_MAP),
                    help="ONNX execution provider that must serve the run")
    args = ap.parse_args(argv)
    if args.crop < 2 * int(ANN_OUT) + 4:
        ap.error(f"--crop must be >= {2 * int(ANN_OUT) + 4} (annulus fits)")
    if args.n < 1:
        ap.error("--n must be >= 1")
    if not args.sigma > 0:
        ap.error("--sigma must be > 0")
    if any(a < 0 for a in args.amps):
        ap.error("--amps must be >= 0")
    args.out = args.out or args.model.with_name(
        f"{args.model.stem}_canary_bias.csv")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    t0 = time.perf_counter()
    m = _measurement(args.crop, args.sigma)
    sess = _build_session(args.model, args.providers)
    _check_model_shape(sess, args.crop)
    io = (sess.get_inputs()[0].name, sess.get_outputs()[0].name)
    amps = [0] + [a for a in args.amps if a != 0]  # null control first
    print(f"# model={args.model} providers={sess.get_providers()} "
          f"sigma={args.sigma} crop={args.crop} N={args.n} "
          f"sigma_ap={m.sigma_ap:.2f} F_ap={m.f_ap:.3f}", file=sys.stderr)

    rows = [run_amp(sess, io, amp, m, args.n) for amp in amps]

    _print_table(rows, m)
    _write_csv(args.out, rows)
    print(f"\n# CSV: {args.out}  ({time.perf_counter() - t0:.1f}s, "
          f"{len(rows)} rows x {args.n} realizations)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
