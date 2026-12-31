"""Names and settings of the trained terrain models.

A run is called NAME_lr<rate>_s<seed>, with the peak learning rate that the validation data chose (see README.md).
"""
import numpy as np
import torch

from qno.folders import WEIGHTS
from qno.models.deeponet import DenseNet, LinkDeepONet, LinkQuantumDeepONet, PathQuantumDeepONet
from qno.models.quanonet import QuanONet
from qno.models.spectral import FNO1d, ModifiedQFN, OrthogonalSpectralNet, PHQFNO
from qno.models.unet import UNet
from qno.terrain.inputs import SECTIONS
from qno.terrain.setting import POWER_FLOOR

SEEDS = (0, 1, 2)

# whole paths
PATH_MODELS = {
    "qfn": dict(label="QFN", rate="3e-3", kind="qfn"),
    "ph16probn": dict(label="PH-QFNO", rate="3e-3", kind="ph", quantum=16, reading="probn"),
    "cvq": dict(label="CV-QFNO", rate="3e-3", kind="cvq"),
    "fno32": dict(label="FNO", rate="3e-3", kind="fno"),
    "fno16": dict(label="small FNO", rate="1e-2", kind="fno", width=16),
    "unet34": dict(label="U-Net", rate="1e-3", kind="unet", width=34),
    "unet17": dict(label="small U-Net", rate="3e-3", kind="unet", width=17),
    "pqdon96": dict(label="quantum DeepONet with all ground heights", rate="3e-3", kind="qdon", width=96),
    # no circuits, all channels in circuits
    "ph16none": dict(label="PH-QFNO without circuits", rate="3e-3", kind="ph", quantum=16, reading="none"),
    "ph32probn": dict(label="PH-QFNO with all channels in circuits", rate="1e-2", kind="ph", quantum=32,
                      reading="probn"),
    "cvqnone": dict(label="CV-QFNO without circuits", rate="1e-2", kind="cvqnone"),
    # other readings
    "ph16amp": dict(label="PH-QFNO, signed amplitudes", rate="3e-3", kind="ph", quantum=16, reading="amp"),
    "ph16prob": dict(label="PH-QFNO, squared amplitudes", rate="1e-3", kind="ph", quantum=16, reading="prob"),
    # with and without pointwise path
    "cvq0": dict(label="CV-QFNO without its pointwise path", rate="3e-3", kind="cvq0"),
    "qfnpw": dict(label="QFN with a pointwise path", rate="3e-3", kind="qfnpw"),
    "qfnorth": dict(label="QFN with an orthogonal pointwise path", rate="3e-3", kind="qfnorth"),
    "qfngain": dict(label="QFN with a trained gain per mode", rate="3e-3", kind="qfngain"),
    "qfnpad": dict(label="QFN with zero padding", rate="3e-3", kind="qfnpad", modes=160),
    "qfnbias": dict(label="QFN with a trained offset", rate="3e-3", kind="qfnbias"),
    # fewer paths, same number of steps
    "cvqhalf200": dict(label="CV-QFNO, half of the paths", rate="3e-3", kind="cvq", training_paths=3980, epochs=200),
    "cvqquarter400": dict(label="CV-QFNO, a quarter of the paths", rate="3e-3", kind="cvq", training_paths=1990,
                          epochs=400),
    # one seed each
    "fno22k68": dict(label="small FNO, 68 modes, width 22", rate="1e-2", kind="fno", modes=68, width=22),
    "fno32k32": dict(label="small FNO, 32 modes, width 32", rate="1e-2", kind="fno", modes=32, width=32),
}
PATH_DEFAULTS = dict(modes=128, width=32, epochs=100, batch=32, training_paths=7960)

# single links
LINK_MODELS = {
    "qdon24": dict(label="quantum DeepONet", rate="1e-2", kind="qdon", width=24),
    "qon600": dict(label="QuanONet", rate="1e-2", kind="qon", branch_layers=40, trunk_layers=20, scale=0.3),
    "tfq600": dict(label="TF-QuanONet", rate="1e-2", kind="tfq", branch_layers=40, trunk_layers=20, scale=1.0),
    "tfq240": dict(label="small TF-QuanONet", rate="1e-2", kind="tfq", branch_layers=16, trunk_layers=8, scale=1.0),
    "tfq120": dict(label="smallest TF-QuanONet", rate="1e-2", kind="tfq", branch_layers=8, trunk_layers=4, scale=1.0),
    "don20": dict(label="DeepONet", rate="3e-2", kind="don", width=20),
    "mlp36": dict(label="fully connected network", rate="3e-2", kind="mlp", width=36),
    "mlp22": dict(label="small fully connected network", rate="3e-2", kind="mlp", width=22),
}
LINK_DEFAULTS = dict(steps=15000, batch=2048)


def run_names(name, seeds=SEEDS):
    rate = (PATH_MODELS.get(name) or LINK_MODELS[name])["rate"]
    return [f"{name}_lr{rate}_s{seed}" for seed in seeds]


def settings_of(name):
    defaults, own = (PATH_DEFAULTS, PATH_MODELS) if name in PATH_MODELS else (LINK_DEFAULTS, LINK_MODELS)
    return {**defaults, **{key: value for key, value in own[name].items() if key not in ("label", "rate")}}


def build_path_model(settings):
    kind = settings["kind"]
    size = dict(modes=settings["modes"], width=settings["width"])
    if kind == "fno":
        return FNO1d(**size)
    if kind == "unet":
        return UNet(width=settings["width"])
    if kind == "ph":
        return PHQFNO(**size, quantum=settings["quantum"], reading=settings["reading"])
    if kind == "qdon":
        return PathQuantumDeepONet(**size)
    if kind in ("qfnbias", "qfnorth", "qfnpad", "qfngain"):
        return ModifiedQFN(kind, **size)
    return OrthogonalSpectralNet(kind, **size)


def build_link_model(settings, seeds=(0,)):  # seeds: only for the circuits, which train in one batch
    kind = settings["kind"]
    if kind == "mlp":
        return DenseNet(SECTIONS + 4, settings["width"], 1)
    if kind == "don":
        return LinkDeepONet(SECTIONS, 4, settings["width"])
    if kind == "qdon":
        return LinkQuantumDeepONet(SECTIONS, 4, settings["width"])
    return QuanONet(SECTIONS, 4, settings["branch_layers"], settings["trunk_layers"], seeds=seeds,
                    scale=settings["scale"], trained_scales=kind == "tfq")


def link_output(net, inputs):
    if isinstance(net, DenseNet):
        return net(inputs)[:, 0]
    x, y = inputs[:, :SECTIONS], inputs[:, SECTIONS:]
    if isinstance(net, QuanONet):
        return net(x[None], y[None])[0]
    return net(x, y)


class TrainedModel:
    def __init__(self, run, device="cpu"):
        self.run, self.device = run, device
        self.name = run.split("_lr")[0]
        stored = torch.load(WEIGHTS / "terrain" / f"{run}.pt", map_location="cpu", weights_only=True)
        self.settings, self.mean, self.std = stored["settings"], stored["mean"], stored["std"]
        self.for_paths = "epochs" in self.settings
        if self.for_paths:
            self.net = build_path_model(self.settings)
            self.net.load_state_dict(stored["state"])
        else:
            self.net = build_link_model(self.settings)
            if isinstance(self.net, QuanONet):
                self.net.set_circuits([stored["state"]])
            else:
                self.net.load_state_dict(stored["state"])
        self.net = self.net.to(device).eval()

    def to_power(self, output):
        return np.maximum(output * self.std + self.mean, POWER_FLOOR)

    @torch.no_grad()
    def power(self, inputs, batch=None, read=None):
        inputs = torch.as_tensor(inputs)  # (paths, receivers, 4) or (links, 20)
        outputs = []
        for x in inputs.split(batch or (100 if self.for_paths else 8000)):
            x = x.to(self.device)
            if not self.for_paths:
                y = link_output(self.net, x)
            else:
                y = (self.net(x) if read is None else self.net(x, read))[..., 0]
            outputs.append(y.cpu())
        return self.to_power(torch.cat(outputs).numpy())


def save_run(run, settings, state, mean, std):
    folder = WEIGHTS / "terrain"
    folder.mkdir(parents=True, exist_ok=True)
    state = {name: value.detach().cpu() for name, value in state.items()}
    torch.save(dict(settings=settings, state=state, mean=mean, std=std), folder / f"{run}.pt")
