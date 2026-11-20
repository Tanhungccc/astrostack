# Card 83 — registration cosmetic through the device twin + the backend-selection measurement trap

Date: 2026-11-19 · Status: **landed** (0 px, measured) · Lane: AP-21.

## 1. The change

`fits_stack._estimate_registrations.read_green` (the DEFAULT star-model
registration path — the GPU batch route only serves translation) ran the
host `cosmetic_correction` per frame (~2.7 s aggregate in the card-82
py-spy capture).  It now calls `_cosmetic_tile` — the same pinned recipe
(sigma 8.0) whose device route is the sorting-network twin (card 75/D3,
bitwise parity chain pinned).  New explicit keyword `_cosmetic_tile(cp=)`
lets the registration path supply the CUDA module (it has no engine
backend object); `_registration_cosmetic_cp(use_gpu)` resolves it, and a
missing CuPy is a correctness branch (host recipe), never a failure.

Pins (`tests/test_cosmetic_device_route.py`, 2 new):
- the call-site swap is **bit-exact** against the old
  `cosmetic_correction(mosaic, sigma=8.0, warm_fraction=…)` (NaN state
  included);
- the explicit `cp=` keyword engages the twin and passes its output
  through verbatim (CPU-runnable stub, S23).

End-to-end: masters **0 px** and identical registration dx/dy across
route on/off.

## 2. Measurement — and the trap it exposed (S38)

First A/B (the kill switch, on the `stack_fits` API default) showed
"−9.9 s" — and the log banner said `--backend cpu — no CUDA context will
be created`.  **The device route never engaged**: `stack_fits`'s API
default is `device="cpu"`, while the product path is `--device auto`
(ADR 32).  Both arms ran the host recipe; the delta was machine noise
(the same code path measured 152-174 s across runs, +-10% peer load).

Re-measured on the real route (`device="cuda"`, 2x2 interleaved, 50
Helix LP frames):

| cosmetic route | wall (s) |
|---|---|
| device (twin) | 89.4 / 86.3 |
| host | 144.3 / 144.8 |

**-55.1 s (-38.1%), 0 px.**  The switch covers BOTH the tiled route
(card 76) and the new registration route (card 83).

**Card 76 correction (Red):** its "−20% engine wall" was measured the
same wrong way (no `device=` in the harness; the only scratch call site
pinned `device="cpu"`) — the number is noise-credited.  The effect is
real and LARGER than claimed: combined **−38%** under CUDA.  The
bit-exactness claims of card 76 were never in question (tests + pinned
twin parity).

## 3. Rules going forward (S38)

1. a device-route wall claim must prove the route ENGAGED — the `no CUDA
   context will be created` banner is the tell;
2. wall deltas between two arms on the same code path are calibration
   noise (card 55 s1 interleaving, always);
3. `stack_fits` default is `device="cpu"`, product is `--device auto` —
   **every wall number in the ledger must state its device**.

## 4. Remaining (py-spy + wall)

NVRTC medians ~4 s · debayer ~3 s · buffered combine ~5 s consumer-side ·
NLM twin (16.5 s/plane, only without the local_bayes stamp) · C2' CFA
gains riding the existing read · C5 WCS bootstrap (~6 s fixed) · the
fused frame-major stream architecture (own card).
