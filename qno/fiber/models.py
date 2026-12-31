"""Models of the fiber example.  A run is called NAME_FIBER_lr<rate>_s<seed>, FIBER is dispersion or kerr.

Inputs (batch, 1024, 3): real part, imaginary part, launch power.  Outputs (batch, 1024, 2): real and imaginary part.
"""
import torch
import torch.nn as nn

from qno.folders import WEIGHTS
from qno.models.deeponet import OrthogonalNet, ResidualNet, position_features
from qno.models.spectral import FNO1d, OrthogonalSpectralNet, make_projection
from qno.models.unet import UNet

SAMPLES = 1024
SEEDS = (0, 1, 2)
MODELS = {
    "qfn": dict(label="QFN", kind="qfn", modes=256, width=32, rates=dict(dispersion="1e-2", kerr="3e-4")),
    "qfn128": dict(label="QFN, 128 modes", kind="qfn", modes=128, width=32, rates=dict(dispersion="1e-2", kerr="3e-4")),
    "cvq": dict(label="CV-QFNO", kind="cvq", modes=256, width=32, rates=dict(dispersion="1e-2", kerr="1e-3")),
    "qdon": dict(label="quantum DeepONet", kind="qdon", modes=256, width=512,
                 rates=dict(dispersion="1e-3", kerr="1e-3")),
    "fno": dict(label="FNO", kind="fno", modes=256, width=32, rates=dict(dispersion="1e-3", kerr="3e-3")),
    "fno128": dict(label="small FNO, 128 modes", kind="fno", modes=128, width=22,
                   rates=dict(dispersion="1e-3", kerr="1e-3")),
    "fno80": dict(label="small FNO, 80 modes", kind="fno", modes=80, width=28, rates=dict(kerr="1e-3")),
    "fno256": dict(label="small FNO, 256 modes", kind="fno", modes=256, width=16, rates=dict(kerr="3e-3")),
    "don": dict(label="DeepONet", kind="don", modes=256, width=512, rates=dict(dispersion="3e-4", kerr="1e-3")),
    "unet": dict(label="U-Net", kind="unet", modes=0, width=48, rates=dict(kerr="1e-3")),
}


class WindowDeepONet(nn.Module):
    """The branch reads window and power (2049 values), the trunk the position with its cosines and sines."""

    def __init__(self, quantum, modes, width, largest=1.0):  # largest input value, only for quantum DeepONet
        super().__init__()
        net = OrthogonalNet if quantum else ResidualNet
        self.register_buffer("features", position_features(SAMPLES, modes), persistent=False)
        self.register_buffer("largest", torch.tensor(float(largest) if quantum else 1.0))
        self.branch = net(2 * SAMPLES + 1, width, 2 * width)
        self.trunk = net(2 * modes - 1, width, width)
        self.bias = nn.Parameter(torch.zeros(2))

    def forward(self, x):
        window = torch.cat([x[..., 0], x[..., 1], x[:, :1, 2]], dim=1)
        coefficients = self.branch(window / self.largest)
        functions = self.trunk(self.features).T
        real, imaginary = coefficients.chunk(2, dim=1)
        return torch.stack([real @ functions + self.bias[0], imaginary @ functions + self.bias[1]], dim=-1)

    def count(self):
        return self.branch.count() + self.trunk.count() + 2


def build(name, seed=0, largest=1.0):
    """The start values are drawn in the same order as for the stored runs."""
    kind, modes, width = (MODELS[name][key] for key in ("kind", "modes", "width"))
    size = dict(modes=modes, width=width, inputs=3, outputs=2)
    torch.manual_seed(seed)
    if kind == "fno":
        return FNO1d(**size)
    if kind == "cvq":
        return OrthogonalSpectralNet("cvq", **size)
    if kind == "qfn":
        lift = nn.Linear(3, width)
        generators = torch.stack([0.01 * torch.randn(modes, width, width) for _ in range(4)])
        projection = make_projection(width, 2)
        net = OrthogonalSpectralNet("qfn", **size)
        net.lift, net.generators, net.projection = lift, nn.Parameter(generators), projection
        return net
    if kind == "unet":  # periodic windows
        net = UNet(3, width)
        net.out = nn.Conv1d(net.out.in_channels, 2, 1)
        for part in net.modules():
            if isinstance(part, nn.Conv1d) and part.kernel_size[0] > 1:
                part.padding_mode = "circular"
                part._reversed_padding_repeated_twice = [part.padding[0], part.padding[0]]
        return net
    return WindowDeepONet(kind == "qdon", modes, width, largest)


def run_names(name, fiber):
    return [f"{name}_{fiber}_lr{MODELS[name]['rates'][fiber]}_s{seed}" for seed in SEEDS]


def load(run, device="cpu"):
    net = build(run.split("_")[0])
    net.load_state_dict(torch.load(WEIGHTS / "fiber" / f"{run}.pt", map_location="cpu", weights_only=True))
    return net.to(device).eval()
