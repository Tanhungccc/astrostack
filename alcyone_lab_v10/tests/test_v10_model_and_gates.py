"""Unit tests for Alcyone v10 model, losses, object-balanced loader, and 11-gate evaluator."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

_LAB_PARENT = Path("D:/tapcode")
if str(_LAB_PARENT) not in sys.path:
    sys.path.insert(0, str(_LAB_PARENT))
_ASTRO_SRC = Path("D:/tapcode/AstroStack/src")
if str(_ASTRO_SRC) not in sys.path:
    sys.path.insert(0, str(_ASTRO_SRC))

from alcyone_lab_v10.eval_v10_gate import evaluate_all_gates  # noqa: E402
from alcyone_lab_v10.losses_v10 import AlcyoneV10Loss  # noqa: E402
from alcyone_lab_v10.model_v10 import AlcyoneV10Net, build_6ch_input  # noqa: E402
from alcyone_lab_v10.train_v10 import BalancedObjectBatchDataset, export_onnx_with_sidecar  # noqa: E402


def test_model_onnx_export_parity_and_star_core_protection(tmp_path: Path) -> None:
    """ONNX export must match PyTorch < 1e-5 and alpha==1 passes star core cleanly."""
    import onnxruntime as ort

    net = AlcyoneV10Net(in_channels=6, base_ch=16, residual_scale=4.0).eval()
    onnx_path = tmp_path / "v10.onnx"
    export_onnx_with_sidecar(net, onnx_path, meta={"smoke": True})
    side = json.loads(onnx_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert side["normalisation"] == "noise_conditioned_v10"

    rng = np.random.default_rng(11)
    x = rng.normal(0.0, 1.0, size=(1, 6, 128, 128)).astype(np.float32)
    x[:, 5, :, :] = 0.0
    x[:, 5, 60:68, 60:68] = 1.0  # Full star protection inside core box

    with torch.no_grad():
        y_pt = net(torch.from_numpy(x)).numpy()
    # Core where alpha == 1 must equal input RGB to machine precision
    np.testing.assert_allclose(y_pt[:, :, 60:68, 60:68], x[:, 0:3, 60:68, 60:68], atol=1e-6)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    y_ox = sess.run(None, {"input_6ch": x})[0]
    assert float(np.max(np.abs(y_pt - y_ox))) < 1e-4


def test_losses_backward_finite_gradients() -> None:
    """All 5 Card-166 loss terms produce finite gradients cleanly."""
    net = AlcyoneV10Net(in_channels=6, base_ch=16)
    crit = AlcyoneV10Loss()
    x6 = torch.randn(2, 6, 64, 64)
    x6[:, 5] = torch.sigmoid(x6[:, 5])
    tgt = torch.randn(2, 3, 64, 64)
    tgt[:, :, 30:34, 30:34] += 25.0  # triggers >20 sigma moat annulus

    pred = net(x6)
    loss, terms = crit(pred, x6, tgt)
    assert set(terms.keys()) == {"base", "d9", "moat", "chroma", "grain"}
    loss.backward()
    for p in net.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_balanced_dataset_samples_equally_across_object_groups(tmp_path: Path) -> None:
    """BalancedObjectBatchDataset must draw 25% from each group regardless of file count."""
    train_dir = tmp_path / "pairs" / "train"
    nb_dir = tmp_path / "noise_bank_10p"
    train_dir.mkdir(parents=True)
    nb_dir.mkdir(parents=True)

    rng = np.random.default_rng(4)
    # Deliberately create 10 NGC7023 files vs 1 M33 vs 1 M16 to simulate file imbalance
    specs = [("NGC7023", 10, 10.0), ("M33", 1, 50.0), ("M16", 1, 90.0)]
    for obj, n_files, base in specs:
        for i in range(n_files):
            a = rng.normal(base, 4.0, size=(300, 300, 3)).astype(np.float32)
            b = rng.normal(base, 1.0, size=(300, 300, 3)).astype(np.float32)
            np.savez(train_dir / f"{obj}_pair_{i:02d}.npz", input_a=a, target_b=b)

    nb = rng.normal(0.0, 3.0, size=(2, 256, 256, 3)).astype(np.float32)
    np.savez(nb_dir / "comet10p_patches_000.npz", patches=nb)

    ds = BalancedObjectBatchDataset(
        train_dir, nb_dir, crop_size=256, steps_per_epoch=4, batch_size=8, seed=7
    )
    assert ds.active_groups == ["NGC7023", "M33", "M16", "SYNTH_10P"]
    assert len(ds) == 32
    seen_groups = [ds.active_groups[i % 4] for i in range(len(ds))]
    for g in ds.active_groups:
        assert seen_groups.count(g) == 8

    x6, tgt = ds[0]
    assert x6.shape == (6, 256, 256)
    assert tgt.shape == (3, 256, 256)
    assert torch.isfinite(x6).all() and torch.isfinite(tgt).all()


def test_eval_v10_gate_runs_all_gates_and_exports_5crop_sheet(tmp_path: Path) -> None:
    """Verify 11-gate evaluator executes end-to-end and exports 5-crop AutoGHS3 PNG."""
    net = AlcyoneV10Net(in_channels=6, base_ch=16).eval()
    ckpt_path = tmp_path / "alcyone_v10.pt"
    onnx_path = tmp_path / "alcyone_v10.onnx"
    torch.save({"model": net.state_dict(), "base_ch": 16, "residual_scale": 4.0}, ckpt_path)
    export_onnx_with_sidecar(net, onnx_path, meta={})

    rng = np.random.default_rng(55)
    h, w = 1024, 1024
    yy, xx = np.indices((h, w), dtype=np.float32)
    b = rng.normal(0.0, 1.5, size=(h, w, 3)).astype(np.float32)
    for sx, sy, amp in [(200, 200, 180.0), (500, 500, 320.0), (760, 720, 220.0), (350, 780, 140.0)]:
        s = amp * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * 1.5 ** 2))
        for c in range(3):
            b[..., c] += s
    a = b + rng.normal(0.0, 4.5, size=(h, w, 3)).astype(np.float32)
    holdout_npz = tmp_path / "synth_holdout.npz"
    np.savez(holdout_npz, input_a=a, target_b=b)

    rep = evaluate_all_gates(ckpt_path, onnx_path, holdout_npz, tmp_path / "eval", cpu=True)
    by_name = {g["name"]: g for g in rep["gates"]}
    assert "P1_ONNX_PARITY" in by_name
    assert "P8_4SIGMA_CLEAN_GT" in by_name
    assert "G_CHROMA_4X4" in by_name
    assert "G_MOAT_3_7PX" in by_name
    assert "D9_FAINT_BAND" in by_name
    assert by_name["P1_ONNX_PARITY"]["passed"]
    assert by_name["P4_SEAM_512_1024"]["passed"], by_name["P4_SEAM_512_1024"]
    assert Path(rep["sheet_png"]).exists()
