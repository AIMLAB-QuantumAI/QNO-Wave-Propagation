"""Train TF-QuanONet or QuanONet for single links, three seeds in one batch.

python -m qno.training.train_circuit tfq240
python -m qno.training.train_circuit qon600 --scales 0.1,0.25,0.5,1,2     (seed 0, one circuit per scale)
"""
import argparse
import time

import numpy as np
import torch

from qno.folders import RESULTS, choose_device, write_json
from qno.models.catalog import LINK_MODELS, SEEDS, build_link_model, save_run, settings_of
from qno.terrain.data import load_links
from qno.terrain.inputs import SECTIONS
from qno.terrain.setting import POWER_FLOOR


def train(name, learning_rate, scales=None, steps=None):
    settings = settings_of(name)
    steps, batch = steps or settings["steps"], settings["batch"]
    if scales:
        seeds, each = [0] * len(scales), [{**settings, "scale": scale} for scale in scales]
        runs = [f"{name}scale{scale:g}_lr{learning_rate}_s0" for scale in scales]
    else:
        seeds, each = list(SEEDS), [settings] * len(SEEDS)
        runs = [f"{name}_lr{learning_rate}_s{seed}" for seed in seeds]
    circuits, device = len(runs), choose_device()
    data = {split: load_links(split)[:2] for split in ("train", "val", "test")}
    x, y = (torch.as_tensor(values, device=device) for values in data["train"])
    mean, std = float(y.mean()), float(y.std())
    y = (y - mean) / std

    net = build_link_model({**settings, "scale": scales or settings["scale"]}, seeds).to(device)
    torch.manual_seed(100)
    optimizer = torch.optim.Adam(net.parameters(), lr=float(learning_rate))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)

    @torch.no_grad()
    def errors(split):
        inputs, power = data[split]
        output = []
        for u in torch.as_tensor(inputs, device=device).split(4000):
            u = u[None].expand(circuits, -1, -1)
            output.append(net(u[..., :SECTIONS], u[..., SECTIONS:]))
        return np.maximum(torch.cat(output, 1).cpu().numpy() * std + mean, POWER_FLOOR) - power

    best, states, start = [np.inf] * circuits, [None] * circuits, time.time()
    for step in range(1, steps + 1):
        i = torch.randint(0, len(x), (circuits, batch), device=device)
        u = x[i]
        loss = ((net(u[..., :SECTIONS], u[..., SECTIONS:]) - y[i]) ** 2).mean(1).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % (steps // 10) == 0:
            validation = np.sqrt(np.mean(errors("val") ** 2, -1))
            for r in range(circuits):
                if validation[r] < best[r]:
                    best[r], states[r] = float(validation[r]), net.circuit(r)
            print(f"{name}, step {step}: validation {np.round(validation, 3)} dB, "
                  f"{(time.time() - start) / 60:.1f} min", flush=True)

    net.set_circuits(states)
    error, minutes = errors("test"), (time.time() - start) / 60
    for r, run in enumerate(runs):
        save_run(run, each[r], states[r], mean, std)
        write_json(RESULTS / "terrain" / "runs" / f"{run}.json",
                   dict(run=run, learning_rate=float(learning_rate), seed=seeds[r], settings=each[r],
                        parameters=net.count(), minutes=round(minutes, 2), runs_in_batch=circuits,
                        validation_rmse=best[r], test_rmse=float(np.sqrt(np.mean(error[r] ** 2))),
                        test_median_error=float(np.median(np.abs(error[r])))))
        print(f"{run}: {net.count()} parameters, validation {best[r]:.3f} dB, "
              f"test {np.sqrt(np.mean(error[r] ** 2)):.3f} dB", flush=True)
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=[name for name, model in LINK_MODELS.items() if "scale" in model])
    parser.add_argument("--learning-rate", default="1e-2")
    parser.add_argument("--scales", default="", help="QuanONet: comma-separated scales of the encoding gates")
    args = parser.parse_args()
    train(args.name, args.learning_rate, [float(s) for s in args.scales.split(",") if s])
