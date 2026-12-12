"""Smoke test: the model builds and runs with no weights and no dataset.

Run from the repository root:

    python -m pytest tests/ -v
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.hybrid_model import build_model_variant  # noqa: E402

IMG_SIZE = 320
NUM_CLASSES = 10

# P3 (stride 8), P4 (stride 16), P5 (stride 32) grid sizes at IMG_SIZE.
EXPECTED_CELLS = (
    (IMG_SIZE // 8) ** 2 + (IMG_SIZE // 16) ** 2 + (IMG_SIZE // 32) ** 2
)


def test_forward_pass_random_tensor():
    """Build the smallest variant, run one forward pass, check output shapes."""
    model = build_model_variant("hybrid_n", num_classes=NUM_CLASSES)
    model.eval()

    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        out = model(x)

    assert out["boxes"].shape == (1, EXPECTED_CELLS, 4)
    assert out["cls_logits"].shape == (1, EXPECTED_CELLS, NUM_CLASSES)
    assert out["anchors"].shape == (1, EXPECTED_CELLS, 2)
    assert out["strides"].shape == (1, EXPECTED_CELLS, 1)
    assert torch.isfinite(out["boxes"]).all()


def test_auxiliary_heads_shapes():
    """Optional drivable-area and weather heads must match the input size."""
    model = build_model_variant("hybrid_n", num_classes=NUM_CLASSES)
    model.eval()

    with torch.no_grad():
        out = model(torch.randn(1, 3, IMG_SIZE, IMG_SIZE))

    assert out["drivable_logits"].shape == (1, 3, IMG_SIZE, IMG_SIZE)
    assert out["weather_logits"].shape == (1, 4)
    assert out["timeofday_logits"].shape == (1, 3)


def test_data_loaders_import():
    """The three dataset loaders must import without a dataset on disk."""
    import data.bdd_dataset  # noqa: F401
    import data.phase1_dataset  # noqa: F401
    import data.unified_dataset  # noqa: F401

    assert hasattr(data.phase1_dataset, "Phase1Dataset")
    assert hasattr(data.bdd_dataset, "BDD100KDataset")
    assert hasattr(data.unified_dataset, "UnifiedYoloDataset")
