"""Golden tests for synphot (card 44 §6): photon weighting, integrals,
blackbody colours, curve loading — every test pins the docstring contract.
"""

import json

import numpy as np
import pytest

from astrostack.celestial.calib import synphot


def test_photon_weight_multiplies_by_lambda_and_normalises_550():
    grid = synphot.XP_GRID_NM
    flat = np.ones((2, grid.size))
    ph = synphot.photon_weight(flat, grid)
    # y = λ / λ(550nm) — the spec contract (Siril spcc.c:88)
    i550 = int(np.argmin(np.abs(grid - 550.0)))
    np.testing.assert_allclose(ph[:, i550], 1.0, rtol=1e-12)
    np.testing.assert_allclose(ph[0], grid / grid[i550], rtol=1e-12)


def test_expected_ratios_flat_spectrum_equal_response_ratios():
    """A flat photon-count spectrum integrates to ∫R·λ per channel; the
    ratios must equal those integrals (analytic identity)."""
    grid = synphot.XP_GRID_NM
    rng = np.random.default_rng(3)
    resp = {ch: rng.random(grid.size) * 0.9 + 0.05 for ch in ("RED", "GREEN", "BLUE")}
    flat = np.ones((1, grid.size))
    crg, cbg = synphot.expected_channel_ratios(flat, grid, resp)
    f_r = np.trapezoid(resp["RED"] * grid, grid)
    f_g = np.trapezoid(resp["GREEN"] * grid, grid)
    f_b = np.trapezoid(resp["BLUE"] * grid, grid)
    np.testing.assert_allclose(crg[0], f_r / f_g, rtol=1e-12)
    np.testing.assert_allclose(cbg[0], f_b / f_g, rtol=1e-12)


def test_hot_star_is_bluer_than_cool_star_through_response():
    grid = synphot.XP_GRID_NM
    sensor, filt = synphot.load_sensor_profile("generic_osc_uvir")
    resp = {ch: c.on(grid) * filt[0].on(grid) for ch, c in sensor.items()}
    hot = synphot.blackbody_spectrum(12000.0, grid)[None, :]
    cool = synphot.blackbody_spectrum(3500.0, grid)[None, :]
    hrg, hbg = synphot.expected_channel_ratios(hot, grid, resp)
    crg, cbg = synphot.expected_channel_ratios(cool, grid, resp)
    assert hbg[0] > cbg[0]  # hot star has higher B/G
    assert crg[0] > hrg[0]  # cool star has higher R/G
    assert cbg[0] < 0.6 and hbg[0] > 0.85  # rough absolute sanity (golden pin)


def test_load_curve_json_handles_angstrom_and_dict_schema():
    import json, tempfile, pathlib
    rec = [
        {
            "name": "t_red",
            "type": "OSC_SENSOR",
            "channel": "RED",
            "wavelength": {"value": [4000.0, 5000.0, 6000.0], "units": "angstrom"},
            "values": {"value": [0.2, 0.6, 0.9]},
        }
    ]
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "t.json"
        p.write_text(json.dumps(rec), encoding="utf-8")
        curves = synphot.load_curve_json(p)
    assert curves[0].name == "t_red"
    np.testing.assert_allclose(curves[0].wl_nm, [400.0, 500.0, 600.0])
    # ascending order preserved under unsorted input
    rec[0]["wavelength"]["value"] = [6000.0, 4000.0, 5000.0]
    rec[0]["values"]["value"] = [0.9, 0.2, 0.6]
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "t.json"
        p.write_text(json.dumps(rec), encoding="utf-8")
        c = synphot.load_curve_json(p)[0]
    assert np.all(np.diff(c.wl_nm) > 0)
    np.testing.assert_allclose(c.values, [0.2, 0.6, 0.9])


def test_white_reference_teoff_and_unknown():
    grid = synphot.XP_GRID_NM
    ws = synphot.white_reference_spectrum("teff:6500", grid)
    assert ws.shape == grid.shape and np.all(np.isfinite(ws)) and ws.max() > 0
    with pytest.raises(ValueError):
        synphot.white_reference_spectrum("bogus", grid)
    with pytest.raises(FileNotFoundError):
        synphot.white_reference_spectrum("sed:nope", grid)


def test_generic_profile_bundled_and_missing_raises():
    sensor, filt = synphot.load_sensor_profile("generic_osc_uvir")
    assert set(sensor) == {"RED", "GREEN", "BLUE"}
    assert len(filt) == 1
    with pytest.raises(FileNotFoundError):
        synphot.load_sensor_profile("does_not_exist_xyz")


def test_ap11_profiles_dir_and_env_short_name_contract(tmp_path, monkeypatch):
    """AP-11: PROFILES_DIR exists, ASTROSTACK_SENSOR_PROFILES resolves short names,
    empty env disables user dir, and sensor dict uses canonical RED/GREEN/BLUE keys."""
    assert synphot.PROFILES_DIR.is_dir()

    prof = tmp_path / "my_cam.json"
    prof.write_text(
        json.dumps([
            {"type": "OSC_SENSOR", "model": "cam_r", "channel": "RED",
             "wavelength": [400, 650, 700], "values": [0.1, 0.9, 0.2]},
            {"type": "OSC_SENSOR", "model": "cam_g", "channel": "GREEN",
             "wavelength": [400, 550, 700], "values": [0.2, 1.0, 0.1]},
            {"type": "OSC_SENSOR", "model": "cam_b", "channel": "BLUE",
             "wavelength": [400, 450, 700], "values": [0.8, 0.9, 0.05]},
        ]),
        encoding="utf-8",
    )
    sed = tmp_path / "sed_my_ref.json"
    sed.write_text(
        json.dumps([
            {"name": "my_ref", "wavelength": [336, 550, 1020], "values": [1.0, 1.0, 1.0]}
        ]),
        encoding="utf-8",
    )

    monkeypatch.setenv("ASTROSTACK_SENSOR_PROFILES", str(tmp_path))
    sensor, filt = synphot.load_sensor_profile("my_cam")
    assert set(sensor) == {"RED", "GREEN", "BLUE"}
    assert filt == []
    spec = synphot.white_reference_spectrum("sed:my_ref", synphot.XP_GRID_NM)
    assert np.allclose(spec, 1.0)

    # Empty env disables user dir lookup while bundled profiles still resolve
    monkeypatch.setenv("ASTROSTACK_SENSOR_PROFILES", "")
    with pytest.raises(FileNotFoundError):
        synphot.load_sensor_profile("my_cam")
    bundled_sensor, _ = synphot.load_sensor_profile("generic_osc_uvir")
    assert set(bundled_sensor) == {"RED", "GREEN", "BLUE"}
