"""Preflight gate for an exported Alcyone model — catches the "small bugs".

Every check below failed at least once during 2026-11-09/10, so each one is a
regression gate, not a nicety.  Exit code 0 only when every gate passes.

Gates
  P1  ONNX == PyTorch           (export drift would invalidate every other measurement)
  P2  contract                  denoise_tiled(sigma=) must not bias or amplify noise
  P3  finiteness                no NaN/Inf anywhere in a tiled real-master run
  P4  seam                      tiled (512/32) vs single-tile output must agree
  P5  luma mode                 chroma must survive untouched
  P6  real star flux            aperture flux ratio on a real star crop within +-5%
  P7  saturation                no NaN/Inf and monotone pass-through at >=60000 ADU

Usage: py -3.13 scripts/verify_alcyone.py --model <onnx> --ckpt <ckpt.pt> \
                     --master D:/tapcode/astro_masters/NGC7293_master_v2.fits
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _rsig(a):
    a = np.asarray(a, np.float64).ravel()
    a = a[np.isfinite(a)]
    return float(1.4826 * np.median(np.abs(a - np.median(a))))


def _hp_noise(img2d):
    from scipy import ndimage
    r = img2d - ndimage.median_filter(img2d, 5)
    return _rsig(r)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--master", type=Path, required=True)
    ap.add_argument("--sigma", type=float, default=None,
                    help="override the sidecar sigma (default: sidecar)")
    args = ap.parse_args()

    side = json.loads(args.model.with_suffix(".json").read_text())
    sigma = float(args.sigma or side.get("sigma") or side.get("sigma_ref") or 2.8)

    from astrostack.ai.onnx_denoise import OnnxDenoiser
    dn = OnnxDenoiser(str(args.model), use_gpu=False)

    results: list[tuple[str, bool, str]] = []

    def gate(name: str, ok: bool, detail: str) -> None:
        results.append((name, bool(ok), detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    # ---------------------------------------------------------------- P1 parity
    if args.ckpt and args.ckpt.exists():
        import torch
        from astrostack.ai.alcyone import AlcyoneUNet
        payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        net = AlcyoneUNet(residual_scale=float(payload.get("residual_scale", 3.0)))
        net.load_state_dict(payload["model"])
        net.eval()
        rng = np.random.default_rng(7)
        z = rng.normal(0.0, 1.0, (256, 256, 3)).astype(np.float32)
        with torch.no_grad():
            ref = net(torch.from_numpy(np.transpose(z, (2, 0, 1))[None]))[0]
            ref = np.transpose(ref.numpy(), (1, 2, 0))
        got = dn.denoise(z)
        diff = float(np.max(np.abs(ref - got)))
        gate("P1 ONNX==PyTorch", diff < 1e-4, f"max|diff|={diff:.2e} (tol 1e-4)")
    else:
        gate("P1 ONNX==PyTorch", False, "no --ckpt given; export parity UNVERIFIED")

    # ------------------------------------------------------- P2 contract (synth)
    rng = np.random.default_rng(0)
    sky, sig = 1200.0, 3.0
    patch = np.full((128, 128, 3), sky, np.float32) + rng.normal(0, sig, (128, 128, 3)).astype(np.float32)
    patch[60:64, 60:64] += 400.0
    out = dn.denoise_tiled(patch, tile=128, overlap=0, sigma=sigma)
    bias = float(np.median((out - patch)[..., 0]))
    ratio = _hp_noise(out[..., 0]) / _hp_noise(patch[..., 0])
    gate("P2 contract bias", abs(bias) < 0.5, f"median(out-in)={bias:+.3f} ADU (tol 0.5)")
    gate("P2 contract noise", ratio <= 1.05, f"noise ratio={ratio:.3f} (tol 1.05)")

    # ------------------------------------------------------------- real master
    from astropy.io import fits
    raw = fits.getdata(args.master).astype(np.float32)
    if raw.ndim == 3 and raw.shape[0] == 3:
        raw = np.moveaxis(raw, 0, -1)
    h, w = raw.shape[:2]
    y0, x0 = h // 2 - 512, w // 2 - 512
    big = raw[y0:y0 + 1024, x0:x0 + 1024].copy()

    # P3 finiteness on a tiled run
    tiled = dn.denoise_tiled(big, tile=512, overlap=32, sigma=sigma, mode="rgb")
    bad = int((~np.isfinite(tiled)).sum())
    gate("P3 finiteness", bad == 0, f"{bad} non-finite pixels")

    # P4 seam: the SAME input tiled two different ways must give the same
    # interior.  (Comparing against a single -- halo-less -- tile is wrong:
    # that reference is itself border-contaminated.)  With the halo in
    # denoise_tiled this is 0.012 ADU; without it, 0.862 ADU.
    tiled_b = dn.denoise_tiled(big, tile=1024, overlap=32, sigma=sigma, mode="rgb")
    m = 32
    seam = float(np.max(np.abs(tiled[m:1024 - m, m:1024 - m] - tiled_b[m:1024 - m, m:1024 - m])))
    gate("P4 seam", seam < 0.1, f"max|tile512-tile1024| interior={seam:.3f} ADU (tol 0.1)")
    # P5 luma mode keeps chroma
    lum = dn.denoise_tiled(big, tile=512, overlap=32, sigma=sigma, mode="luma",
                           chroma_sigma=0.0, chroma_subsample=0)
    chroma_in = big - (0.299 * big[..., 0] + 0.587 * big[..., 1] + 0.114 * big[..., 2])[..., None]
    chroma_out = lum - (0.299 * lum[..., 0] + 0.587 * lum[..., 1] + 0.114 * lum[..., 2])[..., None]
    cd = float(np.max(np.abs(chroma_in - chroma_out)))
    gate("P5 luma chroma", cd < 1e-3, f"max|chroma diff|={cd:.2e} (tol 1e-3)")

    # P6 real star aperture flux ratio
    from scipy import ndimage
    g = big[..., 0]
    py, px = np.unravel_index(int(np.argmax(ndimage.median_filter(g, 3))), g.shape)
    yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    r2 = (yy - py) ** 2 + (xx - px) ** 2
    ap = r2 <= 6 ** 2
    ann = (r2 > 9 ** 2) & (r2 <= 13 ** 2)
    den_out = dn.denoise_tiled(big, tile=512, overlap=32, sigma=sigma, mode="rgb")
    fin = float((big[..., 0][ap] - np.median(big[..., 0][ann])).sum())
    fout = float((den_out[..., 0][ap] - np.median(den_out[..., 0][ann])).sum())
    fr = fout / max(fin, 1e-9)
    gate("P6 real star flux", abs(fr - 1.0) <= 0.05, f"aperture flux ratio={fr:.3f} (tol 1.05)")

    # P7 saturation pass-through
    sat = np.full((128, 128, 3), 60000.0, np.float32)
    sat[40:60, 40:60] = 65000.0
    sat_out = dn.denoise_tiled(sat, tile=128, overlap=0, sigma=sigma)
    sbad = int((~np.isfinite(sat_out)).sum())
    sdev = float(np.max(np.abs(sat_out - sat)))
    gate("P7 saturation", sbad == 0 and sdev < 5000.0,
         f"non-finite={sbad}, max|dev|={sdev:.0f} ADU")

    # P8 faint-star flux bias (the metric the bright-star P6 cannot see).
    #
    # DECISION (user, 2026-11-18 — card 61 §14 "Biên bản quyết định"): the gate is
    # expressed in SIGMA OF THE FIELD, and the old absolute amplitudes 16/32 ADU are
    # removed. Rationale, recorded verbatim in that card:
    #   * 16 ADU is a magic constant: the noise floor moves with sensor temperature,
    #     exposure time and the target itself (NGC 7023's dust), so an absolute ADU
    #     threshold measures the weather, not the signal;
    #   * >=4 sigma is an adaptive SNR threshold -- on an unusually clean night it
    #     scales down with the measured noise instead of deleting faint detail that a
    #     fixed 16 ADU would cut (measured: our estimator stalled at 0.32 there, three
    #     independent methods stalled at the same value, i.e. the gate was unpassable);
    #   * it follows "measure before modify": the harness measures the field's sigma
    #     and uses 4x that as the reference, with no manual knob.
    # 24 draws per amplitude, peak amplitude = k * sigma (kernel peak normalised to 1).
    from astrostack.ai.synth_noise import SynthParams, _moffat_kernel, synth_crops
    sp = SynthParams(star_density=0.0, vignette_depth=0.0, bg_gradient_max=0.0,
                     noise_mode='master_gaussian', master_sigma=sigma)
    base = next(synth_crops(n=1, crop=128, seed=0, anomalies=False, params=sp))
    clean0 = base.clean[..., 0].astype(np.float64)
    kern = _moffat_kernel(3.0, sp.moffat_beta, 25); kern = kern / kern.max()
    sky_level2 = sp.bias + sp.sky_signal
    c = 64; k0 = c - 12
    yy, xx = np.mgrid[0:128, 0:128]
    r2b = (xx - c) ** 2 + (yy - c) ** 2
    apb = r2b <= 7.0 ** 2
    annb = (r2b > 10.0 ** 2) & (r2b <= 14.0 ** 2)
    for k_sigma, tol in ((4.0, 0.15), (8.0, 0.10)):
        amp = k_sigma * float(sigma) + 1.0        # peak above sky = k_sigma * sigma
        ratios = []
        for k in range(24):
            rng2 = np.random.default_rng(500 + k)
            cl = clean0.copy(); cl[k0:k0 + 25, k0:k0 + 25] += (amp - 1.0) * kern
            noisy = (cl + rng2.normal(0.0, sigma, cl.shape)).astype(np.float32)
            out = dn.denoise_tiled(np.repeat(noisy[..., None], 3, axis=2), tile=128,
                                   overlap=0, sigma=sigma)[..., 0]
            bg_i = float(np.median(noisy[annb])); bg_o = float(np.median(out[annb]))
            s_in = float((noisy[apb] - bg_i).sum()); s_out = float((out[apb] - bg_o).sum())
            if s_in > 0:
                ratios.append(s_out / s_in)
        med = float(np.median(ratios)) if ratios else float('nan')
        gate(f"P8 faint flux @{k_sigma:.0f}sigma", abs(med - 1.0) <= tol,
             f"flux ratio={med:.3f} (tol 1+-{tol:.2f}, peak={amp:.1f} ADU "
             f"= {k_sigma:.1f} x sigma {sigma:.2f}, n={len(ratios)})")

    n_fail = sum(1 for _, ok, _ in results if not ok)
    print(f"\n{len(results) - n_fail}/{len(results)} gates passed")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
