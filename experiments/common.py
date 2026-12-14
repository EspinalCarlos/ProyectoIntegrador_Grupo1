import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def options(default_epochs):
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--epochs", type=int, default=default_epochs)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1:
        parser.error("Epochs and batch size must be positive.")
    return args


def seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def loader(dataset, batch, shuffle=False):
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(SEED),
                      pin_memory=DEVICE.type == "cuda")


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def fit(model, loaders, epochs, optimizer, evaluate, save_best, report, select,
        schedule=None):
    report.mkdir(parents=True, exist_ok=True)
    history = []
    best = float("inf")
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        if schedule:
            schedule(epoch)
        model.train()
        losses = []
        sizes = []
        for features, targets in loaders["train"]:
            features, targets = features.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = evaluate.loss(model, features, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}.")
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            sizes.append(len(features))
        validation = evaluate(model, loaders["val"])
        score = select(validation)
        if not np.isfinite(score):
            raise FloatingPointError("Non-finite validation score.")
        if score < best:
            best = score
            save_best()
        row = {"epoch": epoch, "train_loss": float(np.average(losses, weights=sizes)),
               **{f"val_{key}": value for key, value in validation.items()}}
        history.append(row)
        print(row, flush=True)

    frame = pd.DataFrame(history)
    frame.to_csv(report / "history.csv", index=False)
    figure, axis = plt.subplots()
    for key in ("train_loss", "val_loss"):
        axis.plot(frame["epoch"], frame[key], label=key)
    axis.set(xlabel="Epoch", ylabel="Loss")
    axis.legend()
    figure.savefig(report / "curves.png", dpi=160, bbox_inches="tight")
    plt.close(figure)
    return time.perf_counter() - start


def parameter_counts(model):
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return {"total_parameters": total, "trainable_parameters": trainable,
            "trainable_pct": 100 * trainable / total}

