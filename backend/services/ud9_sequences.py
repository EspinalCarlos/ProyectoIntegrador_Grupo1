import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset


def load_windows(path, features, length):
    frame = pd.read_csv(path).sort_values(["unidad", "ciclo"])
    windows, targets, engines, cycles = [], [], [], []
    for engine, rows in frame.groupby("unidad"):
        cycle = rows["ciclo"].to_numpy()
        if (np.diff(cycle) != 1).any() or len(cycle) < length:
            raise ValueError(f"Invalid or insufficient cycles in {path.name}, engine {engine}.")
        values = rows[features].to_numpy(dtype=np.float32)
        rul = rows["RUL"].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all() or not np.isfinite(rul).all():
            raise ValueError(f"Non-finite values in {path.name}, engine {engine}.")
        for end in range(length - 1, len(rows)):
            windows.append(values[end - length + 1:end + 1])
            targets.append(rul[end])
            engines.append(engine)
            cycles.append(cycle[end])
    return TensorDataset(torch.from_numpy(np.stack(windows)), torch.tensor(targets)), engines, cycles


class RULRegressor(nn.Module):
    def __init__(self, feature_count, architecture, hidden_size=48):
        super().__init__()
        recurrent = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[architecture]
        self.sequence = recurrent(feature_count, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, features):
        steps, _ = self.sequence(features)
        return self.output(steps[:, -1]).squeeze(-1)

