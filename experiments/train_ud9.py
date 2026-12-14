import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from backend.services.ud9_sequences import RULRegressor, load_windows
from experiments.common import DEVICE, SEED, fit, loader, options, parameter_counts, save_json, seed

WINDOW = 15
HIDDEN_SIZE = 48


class Regression:
    def loss(self, model, features, targets):
        return F.mse_loss(model(features), targets)

    @torch.inference_mode()
    def predict(self, model, batches):
        model.eval()
        actual, predicted = [], []
        for features, targets in batches:
            actual.extend(targets.tolist())
            predicted.extend(model(features.to(DEVICE)).clamp(0, 125).tolist())
        return np.asarray(actual), np.asarray(predicted)

    def __call__(self, model, batches):
        actual, predicted = self.predict(model, batches)
        error = predicted - actual
        mse = float(np.mean(error ** 2))
        return {"loss": mse, "rmse": mse ** 0.5, "mae": float(np.mean(abs(error)))}


def main():
    args = options(25)
    data = args.root / "data" / "cmapss"
    features = json.loads((data / "scaler_cmapss.json").read_text(encoding="utf-8"))["columnas_x"]
    datasets = {split: load_windows(data / f"{split}.csv", features, WINDOW)
                for split in ("train", "val", "test")}
    evaluation = Regression()
    for architecture in ("rnn", "lstm", "gru"):
        seed()
        batches = {split: loader(pack[0], args.batch, split == "train") for split, pack in datasets.items()}
        model = RULRegressor(len(features), architecture, HIDDEN_SIZE).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        report = args.root / "experiments" / "results" / f"ud9_{architecture}"
        path = args.root / "models" / "checkpoints" / f"ud9_{architecture}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        elapsed = fit(model, batches, args.epochs, optimizer, evaluation,
                      lambda: torch.save({"state": model.state_dict(), "window": WINDOW,
                                          "features": features, "hidden_size": HIDDEN_SIZE,
                                          "architecture": architecture}, path),
                      report, lambda metrics: metrics["rmse"])
        model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True)["state"])
        actual, predicted = evaluation.predict(model, batches["test"])
        _, engines, cycles = datasets["test"]
        output = pd.DataFrame({"engine": engines, "cycle": cycles,
                               "actual_rul": actual, "predicted_rul": predicted})
        output.to_csv(report / "predictions.csv", index=False)
        save_json(report / "metrics.json", {"seed": SEED, "training_seconds": elapsed,
                  "window": WINDOW, **parameter_counts(model),
                  "windows": {split: len(pack[0]) for split, pack in datasets.items()},
                  "test": evaluation(model, batches["test"])})
        fig, axis = plt.subplots()
        example = output[output["engine"] == engines[0]]
        axis.plot(example["cycle"], example["actual_rul"], label="Actual")
        axis.plot(example["cycle"], example["predicted_rul"], label="Predicted")
        axis.set(title=f"{architecture.upper()} - engine {engines[0]}", xlabel="Cycle", ylabel="RUL (cycles)")
        axis.legend()
        fig.savefig(report / "rul.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()

