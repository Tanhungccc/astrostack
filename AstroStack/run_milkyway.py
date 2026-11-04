import sys
sys.path.insert(0, "src")
from pathlib import Path
from astrostack.integration.pipeline import IntegratedPipeline, ProcessingConfig, RegistrationMethod, StackingMethod

src = Path(r"D:\Users\LENOVO\Downloads\Milky Way-20261028T202228Z-1-001\Milky Way")
files = sorted(src.glob("*.fit"))
print("num files", len(files), flush=True)
cfg = ProcessingConfig(
    registration_method=RegistrationMethod.STAR_BASED,
    stacking_method=StackingMethod.SIGMA_CLIP,
    use_cuda=True,
    export_format="none",
    cfa_pattern_override="RGGB",
)
res = IntegratedPipeline(cfg).process(files, output_path=Path("milkyway_out.fits"))
print("processed", res.processed_count, "rejected", res.rejected_count, flush=True)
# done