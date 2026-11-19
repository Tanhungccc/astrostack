# Card 81 — the double-denoise gate (skip the chain's denoise after local_bayes)

Date: 2026-11-19 · Status: **landed** (master 0 px, measured) · Lane:
AP-21 / finish-chain wall.

## 1. The measurement question

After the card-80 profile the chain's biggest block was the denoise
step (`nlmeans_denoise`: 27.7 s wall — skimage's NLM kernel runs 16.5 s
per 3840x2160 plane and the 3-plane thread pool compresses 49.5 s of
CPU work to ~23 s, 2.16x — bandwidth-bound).  But the master the chain
denoises was ALREADY denoised by the local_bayes service (card 61,
mean-preserving, its own record: noise_ratio 0.65).  Was the second
pass buying anything?

## 2. Answer: almost nothing (measured on the clean linear master)

| | fwhm_px | n_stars | delta_e |
|---|---|---|---|
| master (post local_bayes) | 4.233 | 620 | 0.088 |
| + the chain's NLM (29.8 s) | 4.191 (-1 %) | 613 (-1 %) | 0.088 |

The second denoise is a mild OVER-smoothing for ~30 s of wall.

## 3. The gate

`run_auto_finish` now skips the whole denoise step in **"auto"** mode
when the master carries the service's `SERVICES: local_bayes` stamp,
with a NAMED chain tag: `FINCHAIN: BE(low-order)+DENOISE-SKIPPED(local_bayes)+GUIDED+WB+SCNR0.6`
(S31: decided-and-stamped — the stamp is what makes the gate possible).
Explicit `finish_denoiser="onnx"` bypasses the gate (the user demanded a
model).  Masters without the stamp are untouched (the denoise step runs
as before).

## 4. Verification

- master pixels before/after the gate: **0 px** (the gate touches only
  the finish artifact).
- component wall: `run_auto_finish` **58.4 s -> 25.3 s (-33 s)** on the
  2106x3840 master.
- end-to-end `process` sits inside today's wide load band (125.7 s
  measured pre-gate vs 153.6 s post-gate under heavier peer load) — the
  component number is the honest one below the noise floor (S33).
- pins (`tests/test_pilot_services.py`, +3): a stamped master must not
  call `nlmeans_denoise` at all (FINCHAIN shows the named skip); an
  unstamped master must; explicit "onnx" must bypass the gate.

## 5. Chain wall ledger after cards 77-81

engine ~35 s · chain 25.3 s (was 58.4) · local_bayes 7.3 s · colour
2.3 s.  The largest remaining single block is the NLM kernel itself
(16.5 s/plane) — only reachable when NO local_bayes stamp exists; the
doctrinal path there is a Numba twin with golden parity (the WENO
pattern), queued behind need.
