import os, sys, time, json
from pathlib import Path
sys.path.insert(0, r"D:\tapcode\AstroStack\src")
from astrostack.fits_stack import _bayer_pattern, _estimate_registrations
FR = Path(r"D:\tapcode\AstroStack\reports\acceptance_825\frames50")
paths = sorted(FR.glob("*.fit"))[:10]
cfa = {p: _bayer_pattern(p, None) for p in paths}
t0 = time.perf_counter()
est = _estimate_registrations(paths, (2160,3840), model="translation",
    saturation_limits={}, cfa_patterns=cfa, warm_fraction=0.0,
    workers=8, use_gpu=False, min_quality=0.25)
wall = time.perf_counter()-t0
print(json.dumps({"env": os.environ.get("OPENBLAS_NUM_THREADS","<unset>"),
    "wall_s": round(wall,3), "per_frame_s": round(wall/9,4)}))
