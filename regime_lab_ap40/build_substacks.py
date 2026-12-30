"""Build multi-depth disjoint sub-stacks (N=15 and N=35) in D:/tapcode/regime_lab_ap40/substacks
from raw Seestar sub-frames for objects that lack shallow/medium real stacks."""
from __future__ import annotations

from pathlib import Path
from astrostack.fits_stack import stack_fits

OUT_DIR = Path(r"D:\tapcode\regime_lab_ap40\substacks")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SOURCES = [
    ("M42", Path(r"D:\Users\LENOVO\Downloads\M 42_sub-20261108T151243Z-1-003\M 42_sub")),
    ("M45", Path(r"D:\Users\LENOVO\Downloads\M 45_sub-20261024T190531Z-1-002\M 45_sub")),
    ("M87", Path(r"D:\Users\LENOVO\Downloads\M87-20261108T151508Z-1-005\M87")),
    ("C34", Path(r"D:\Users\LENOVO\Downloads\C34_sub")),
    ("MilkyWay", Path(r"D:\Users\LENOVO\Downloads\Milky Way-20261028T202228Z-1-001\Milky Way")),
    ("NGC7293", Path(r"D:\Users\LENOVO\Downloads\NGC 7293_sub-20261029T203715Z-1-007\NGC 7293_sub")),
]

def _raw_lights(root: Path) -> list[Path]:
    files = sorted(
        p for p in root.rglob("*.fit")
        if not p.name.startswith("Stacked_")
    )
    if not files:
        files = sorted(p for p in root.rglob("*.fits") if not p.name.startswith("Stacked_"))
    return files

for obj, src_dir in SOURCES:
    files = _raw_lights(src_dir)
    if obj == "C34":
        lp_files = [p for p in files if "_LP_" in p.name]
        if len(lp_files) >= 50:
            files = lp_files
    print(f"[{obj}] found {len(files)} raw lights in {src_dir}")
    # Take two disjoint slices: N=15 (frames 0..15) and N=35 (frames 50..85)
    slices = [
        (f"{obj}_sub15.fits", files[:15]),
    ]
    if obj in ("M42", "M45"):
        slices.append((f"{obj}_sub35.fits", files[50:85]))
    for out_name, batch in slices:
        if len(batch) < 10:
            continue
        out_p = OUT_DIR / out_name
        if out_p.is_file():
            print(f"  exists: {out_name}")
            continue
        print(f"  stacking {out_name} ({len(batch)}f, CPU, star, sigma_clip)...")
        stack_fits(
            [str(x) for x in batch],
            str(out_p),
            combine="sigma-clip",
            register_grbg=True,
            registration_model="star",
            device="cpu",
            equalize_cfa=True,
            normalize="addscale",
            overwrite=True,
        )
        print(f"  done: {out_p}")
