"""Train the 5k-iteration N2V sibling for the 10k-vs-5k A/B.

Same stack, same seed (0) as the deployed 10k model in ~/.astrostack/models —
the first 5000 iterations draw identical batches, so this is a clean
early-stopping comparison, not a different experiment.
"""
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from astrostack.ai.n2v import train_n2v  # noqa: E402

STACK = Path(__file__).resolve().parents[1] / "chain_all_v3" / "stack.fits"
OUT = Path(__file__).resolve().parent / "n2v_5k.onnx"

print(train_n2v(STACK, out_path=OUT, iterations=5000, seed=0))
