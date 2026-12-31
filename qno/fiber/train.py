"""Train a model of the fiber example.

python -m qno.fiber.train qfn kerr --learning-rate 3e-4 --seed 0
"""
import argparse
import math
import time

import numpy as np
import torch

from qno.fiber.data import error_per_power, load_windows, to_field
from qno.fiber.link import error_db
from qno.fiber.models import MODELS, build
from qno.folders import RESULTS, WEIGHTS, choose_device, write_json


def train(name, fiber, learning_rate, seed, epochs=200, batch=32):
    torch.backends.cudnn.allow_tf32 = False  # too coarse at -50 dB
    run, device, start = f"{name}_{fiber}_lr{learning_rate}_s{seed}", choose_device(), time.time()
    data = {split: load_windows(split, fiber) for split in ("train", "val", "test")}
    x, y = (torch.as_tensor(values, device=device) for values in data["train"][:2])
    net = build(name, seed, largest=float(np.abs(data["train"][0][..., :2]).max())).to(device)
    # no weight decay for the matrices behind the orthogonal layers
    free = [p for key, p in net.named_parameters() if key.endswith(".free")]
    rest = [p for key, p in net.named_parameters() if not key.endswith(".free")]
    groups = [dict(params=rest, weight_decay=1e-4)] + ([dict(params=free, weight_decay=0.0)] if free else [])
    optimizer = torch.optim.Adam(groups, lr=float(learning_rate))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    order_of_windows = torch.Generator(device).manual_seed(seed)

    @torch.no_grad()
    def predict(split):
        net.eval()
        inputs = torch.as_tensor(data[split][0], device=device)
        return to_field(torch.cat([net(part) for part in inputs.split(200)]).cpu().numpy())

    best, state, curve = math.inf, None, []
    for epoch in range(1, epochs + 1):
        net.train()
        for j in torch.randperm(len(x), device=device, generator=order_of_windows).split(batch):
            loss = ((net(x[j]) - y[j]) ** 2).sum(-1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        if epoch % 5 == 0 or epoch == epochs:
            validation = error_db(predict("val"), to_field(data["val"][1]))
            curve.append([epoch, round(validation, 4)])
            if validation < best:
                best, state = validation, {key: value.detach().clone() for key, value in net.state_dict().items()}
            print(f"{run}, epoch {epoch}: validation {validation:.2f} dB", flush=True)

    net.load_state_dict(state)
    prediction, truth = predict("test"), to_field(data["test"][1])
    (WEIGHTS / "fiber").mkdir(parents=True, exist_ok=True)
    torch.save({key: value.cpu() for key, value in state.items()}, WEIGHTS / "fiber" / f"{run}.pt")
    write_json(RESULTS / "fiber" / "runs" / f"{run}.json",
               dict(run=run, fiber=fiber, learning_rate=float(learning_rate), seed=seed, parameters=net.count(),
                    epochs=epochs, minutes=round((time.time() - start) / 60, 2), validation_db=best,
                    test_db=error_db(prediction, truth),
                    test_db_per_power=error_per_power(prediction, truth, data["test"][2]), curve=curve))
    print(f"{run}: {net.count()} parameters, validation {best:.2f} dB, test {error_db(prediction, truth):.2f} dB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=MODELS)
    parser.add_argument("fiber", choices=("dispersion", "kerr"))
    parser.add_argument("--learning-rate", help="for example 1e-3, default: the chosen one")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=200)
    args = parser.parse_args()
    rate = args.learning_rate or MODELS[args.name]["rates"].get(args.fiber)
    if rate is None:
        parser.error("no learning rate was chosen for this fiber, name one with --learning-rate")
    train(args.name, args.fiber, rate, args.seed, args.epochs)
