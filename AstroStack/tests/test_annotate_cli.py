"""annotate subcommand: catalog overlay entries report (no GUI).

The vault lists annotation as GUI-only (a 'red feature'); this wires a
loud CLI/report path — requires a celestial WCS, never guesses, 0
annotations without one.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from astropy.io import fits

from astrostack.cli import main


def _write_fits(path, header=None, data=None):
    data = np.full((48, 64), 500.0, dtype=np.float32) if data is None else data
    hdu = fits.PrimaryHDU(data=data)
    if header is not None:
        hdu.header.update(header)
    hdu.writeto(path, overwrite=True)


def test_annotate_without_wcs_reports_zero_loudly(tmp_path, capsys):
    src = tmp_path / "img.fits"
    _write_fits(src)
    rc = main(["annotate", str(src)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["has_wcs"] is False
    assert payload["count"] == 0
    assert payload["entries"] == []


def test_annotate_no_such_file_loud(tmp_path, capsys):
    rc = main(["annotate", str(tmp_path / "missing.fits")])
    assert rc != 0
    err = capsys.readouterr().err
    assert "does not exist" in err


def test_annotate_wcs_writes_json_report(tmp_path, monkeypatch):
    """WCS present -> catalog entries resolved (via the real helper).

    The catalog data dir is monkeypatched to a tiny synthetic CSV so the
    report does not depend on vendored Siril catalogs being present.
    """
    from astropy.wcs import WCS

    from astrostack import annotation as ann

    cat_dir = tmp_path / "catalog"
    cat_dir.mkdir()
    (cat_dir / "stars.csv").write_text(
        "ra,dec,magnitude,name\n200.0,30.0,8.0,STAR1\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ann, "_data_dir", lambda: cat_dir)

    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crpix = [32.0, 24.0]
    wcs.wcs.cdelt = [-9.0 / 3600.0 / 2, 9.0 / 3600.0 / 2]
    wcs.wcs.crval = [200.0, 30.0]
    wcs.wcs.cunit = ["deg", "deg"]
    src = tmp_path / "solved.fits"
    _write_fits(src, header=wcs.to_header())

    out_path = tmp_path / "report.json"
    rc = main(["annotate", str(src), "--output", str(out_path)])
    assert rc == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["has_wcs"] is True
    assert payload["count"] >= 1
    entry = payload["entries"][0]
    assert {"x", "y", "radius_px", "label", "kind"} <= set(entry.keys())
