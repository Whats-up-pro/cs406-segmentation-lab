import numpy as np
import pytest

from backend.metrics import boundary_f1


def test_valid_convolution_geometry_and_binary_head():
    torch = pytest.importorskip("torch")
    from backend.comparison_models import OriginalUNet

    with torch.device("meta"):
        model = OriginalUNet()
        assert sum(p.numel() for p in model.parameters()) == 31_031_745
        for tile, output in ((572, 388), (224, 36)):
            assert model.forward_tile(torch.empty(1, 3, tile, tile)).shape == (1, 1, output, output)
        assert model(torch.empty(1, 3, 128, 224)).shape == (1, 1, 128, 224)


def test_ege_gates_emit_five_auxiliary_masks_and_one_binary_prediction():
    torch = pytest.importorskip("torch")
    from backend.comparison_models import EGEUNet

    with torch.device("meta"):
        model = EGEUNet()
        assert sum(p.numel() for p in model.parameters()) == 53_374
        logits, auxiliary = model(torch.empty(2, 3, 128, 128), auxiliary=True)
        assert logits.shape == (2, 1, 128, 128)
        assert len(auxiliary) == 5
        assert all(mask.shape == logits.shape for mask in auxiliary)


def test_symmetric_euclidean_boundary_matching():
    a = np.zeros((10, 10), dtype=bool)
    b = a.copy()
    assert boundary_f1(a, b) == 1
    a[2, 2] = True
    assert boundary_f1(a, b) == 0
    b[3, 3] = True
    b[7, 7] = True
    assert boundary_f1(a, b, tolerance=1) == 0
    assert boundary_f1(a, b, tolerance=2) == pytest.approx(2 / 3)
    assert boundary_f1(b, a, tolerance=2) == boundary_f1(a, b, tolerance=2)
