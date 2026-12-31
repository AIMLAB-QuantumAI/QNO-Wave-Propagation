import numpy as np
import pytest
import torch

from qno.folders import RESULTS, read_json
from qno.models.catalog import (LINK_MODELS, PATH_MODELS, TrainedModel, build_link_model, build_path_model, run_names,
                                settings_of)
from qno.models.deeponet import OrthogonalLayer, OrthogonalNet, tomography
from qno.models.spectral import PHQFNO, rotate_modes, rotations


def parameters(name):
    return read_json(RESULTS / "terrain" / "runs" / f"{run_names(name)[0]}.json")["parameters"]


def test_rotations():
    generators = torch.randn(7, 8, 8).double()
    matrices = rotations(generators)
    assert torch.allclose(matrices @ matrices.transpose(1, 2), torch.eye(8).double().expand(7, 8, 8), atol=1e-7)
    assert torch.allclose(matrices, torch.linalg.matrix_exp(generators - generators.transpose(1, 2)), atol=1e-6)


def test_qfn_keeps_the_norm():
    h, matrices = torch.randn(2, 8, 64).double(), rotations(torch.randn(16, 8, 8).double())
    out = rotate_modes(h, matrices, keep_high_modes=True)
    assert torch.allclose(out.square().sum((1, 2)), h.square().sum((1, 2)))


def test_finer_grid():
    t, amplitudes = torch.arange(128).double() / 128, torch.randn(8, 5).double()
    fine = sum(amplitudes[:, k:k + 1] * torch.cos(2 * torch.pi * k * t + k) for k in range(5))[None]
    matrices = rotations(torch.randn(16, 8, 8).double())
    coarse_output = rotate_modes(fine[:, :, ::2], matrices, keep_high_modes=False)
    assert torch.allclose(rotate_modes(fine, matrices, keep_high_modes=False)[:, :, ::2], coarse_output)


def test_phqfno_probabilities():
    net = PHQFNO(modes=8, width=8, layers=1, quantum=8, reading="probn")
    out = net.circuits(torch.randn(3, 8, 32), rotations(net.generators)[0])
    assert (out >= 0).all()
    assert torch.allclose(out.reshape(3, 2, -1).mean(2), torch.ones(3, 2), atol=1e-5)


def test_orthogonal_layer():
    for inputs, outputs in ((6, 9), (9, 6), (7, 7)):
        layer = OrthogonalLayer(inputs, outputs)
        matrix = layer.rotate(torch.eye(inputs))
        small = min(inputs, outputs)
        product = matrix @ matrix.T if outputs >= inputs else matrix.T @ matrix
        assert torch.allclose(product, torch.eye(small), atol=1e-5)
    loaded = OrthogonalNet.load(torch.rand(4, 10) * 2 - 1)
    assert torch.allclose(loaded.norm(dim=1), torch.ones(4))


def test_tomography():
    g = torch.nn.functional.normalize(torch.randn(3, 6, generator=torch.Generator().manual_seed(0)), dim=1)
    estimate = tomography(g, 4_000_000, np.random.default_rng(0))
    assert torch.allclose(estimate, g, atol=5e-3)


@pytest.mark.parametrize("name", list(PATH_MODELS))
def test_path_models(name):
    assert build_path_model(settings_of(name)).count() == parameters(name)


@pytest.mark.parametrize("name", list(LINK_MODELS))
def test_link_models(name):
    assert build_link_model(settings_of(name)).count() == parameters(name)
    for run in run_names(name):
        power = TrainedModel(run).power(np.random.default_rng(0).normal(size=(50, 20)).astype(np.float32))
        assert power.shape == (50,) and np.isfinite(power).all() and power.min() >= -50
