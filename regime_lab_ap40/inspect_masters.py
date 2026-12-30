"""Read-only FITS inventory inspector for AP-40 regime lab."""
from pathlib import Path
from astropy.io import fits
import numpy as np

ROOTS = [
    Path(r"D:\tapcode\datasets\astro_masters"),
    Path(r"D:\tapcode\datasets\astro_masters\_gate_refs"),
    Path(r"D:\tapcode\datasets\astro_masters_cloud"),
    Path(r"D:\tapcode\datasets\data_sources"),
    Path(r"D:\tmp\alcyone_lab_v10\b_cache"),
    Path(r"D:\tmp\alcyone_lab_v10\pairs\train"),
    Path(r"D:\tmp\alcyone_lab_v10\pairs\holdout"),
    Path(r"D:\tmp\alcyone_lab_v10\pairs\stress_eval"),
    Path(r"D:\tmp\audit_5objects\after_fix"),
    Path(r"D:\tmp\e2e_smoke"),
    Path(r"D:\tmp\e2e_825f"),
]

def inspect_dir(d: Path) -> None:
    if not d.is_dir():
        return
    print(f"=== {d} ===")
    files = sorted(list(d.glob("*.fit")) + list(d.glob("*.fits")))
    for p in files:
        if "_finish" in p.name or "_sl" in p.name or "_ap" in p.name:
            continue
        try:
            with fits.open(p, memmap=False) as hdul:
                h = hdul[0].header
                data = np.asarray(hdul[0].data, dtype=np.float32)
                fin = data[np.isfinite(data)]
                med = float(np.median(fin)) if fin.size else float("nan")
                p999 = float(np.percentile(fin, 99.9)) if fin.size else float("nan")
                mx = float(np.max(fin)) if fin.size else float("nan")
                ncomb = h.get("NCOMBINE", h.get("NSTACK", h.get("STACKCNT", None)))
                print(
                    f"  {p.name:48s} shape={str(data.shape):16s} bp={str(h.get('BITPIX')):>3s} "
                    f"OBJ={str(h.get('OBJECT', '?')):14s} FILT={str(h.get('FILTER', '?')):10s} "
                    f"N={str(ncomb):>5s} med={med:8.2f} p999={p999:9.2f} max={mx:9.1f}"
                )
        except Exception as e:
            print(f"  {p.name:48s} ERR: {e}")

if __name__ == "__main__":
    for d in ROOTS:
        inspect_dir(d)
