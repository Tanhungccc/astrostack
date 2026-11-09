"""G7 gate naming: the REAL field holdout is the gate, the generator isn't.

Measured 2026-11-10 on run_s1: the synthetic generator ratio was 1.029
(G7_holdout_ok=true) while the real M87 holdout failed with flux_ratio
1.164 and phantom_rate 0.882. A verdict key that reads PASS while the real
contract fails is a naming bug, not a gate.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

BATTERY = Path(__file__).resolve().parents[1] / "scripts" / "bench_denoise_battery.py"
_spec = importlib.util.spec_from_file_location("bench_denoise_battery", BATTERY)
battery = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(battery)


def test_generator_only_when_no_real_holdout():
    gates = battery._holdout_gates(1.029, None)
    assert gates["G7_holdout_generator_ok"] is True
    assert gates["G7_holdout_ok"] is True  # legacy viewer keeps working
    assert "holdout_flux_ok" not in gates


def test_real_holdout_overrides_the_gate():
    real = {"holdout_flux_ok": False, "holdout_psf_ok": True,
            "holdout_noise_ok": True, "holdout_phantom_ok": False}
    gates = battery._holdout_gates(1.029, real)
    assert gates["G7_holdout_generator_ok"] is True   # generator passed...
    assert gates["G7_holdout_ok"] is False            # ...but the real field did not
    assert gates["holdout_flux_ok"] is False
    assert gates["holdout_phantom_ok"] is False


def test_pending_is_none_not_false():
    gates = battery._holdout_gates(None, None)
    assert gates["G7_holdout_ok"] is None
    assert gates["G7_holdout_generator_ok"] is None


def test_real_pending_flux_does_not_promote():
    real = {"holdout_flux_ok": None, "holdout_psf_ok": True}
    gates = battery._holdout_gates(1.0, real)
    assert gates["G7_holdout_ok"] is None
