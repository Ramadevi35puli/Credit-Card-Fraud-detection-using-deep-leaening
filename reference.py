"""Independent reference implementation: exact definitions from the supplied Milestone 2 notebook, cells 12, 19 and 21."""
import numpy as np
import pandas as pd
import torch
from torch import nn

RAW_V = [f"V{i}" for i in range(1, 29)]
FEATURES = RAW_V + ["log_amount", "hour_sin", "hour_cos"]


def engineer(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame[RAW_V].copy()
    out["log_amount"] = np.log1p(frame["Amount"].clip(lower=0))
    hour = (frame["Time"] / 3600.0) % 24
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return out[FEATURES]

def transform(frame: pd.DataFrame, prep: dict) -> np.ndarray:
    X = engineer(frame)[prep["features"]].to_numpy(dtype=np.float64)
    return ((X - np.array(prep["mean"])) / np.array(prep["std"])).astype(np.float32)

class MLP(nn.Module):
    def __init__(self, in_dim, hidden=(64, 32), dropout=0.2):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)
    def forward(self, x):                       # returns logits
        return self.net(x).squeeze(-1)

@torch.no_grad()
def predict_proba(model, X, bs=8192):
    model.eval()
    return torch.cat([torch.sigmoid(model(X[i:i + bs])) for i in range(0, len(X), bs)]).cpu().numpy()
