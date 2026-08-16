from __future__ import annotations
import torch
from torch import nn

class TabularCNN(nn.Module):
    def __init__(self, n_features, hidden_channels=32, dropout=0.2):
        super().__init__()
        c = hidden_channels
        self.net = nn.Sequential(
            nn.Conv1d(1, c, kernel_size=3, padding=1),
            nn.BatchNorm1d(c),
            nn.ReLU(),
            nn.Conv1d(c, c, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c, 1),
        )
    def forward(self, x):
        return self.net(x.unsqueeze(1)).squeeze(-1)

class MLP(nn.Module):
    def __init__(self, n_features, hidden=128, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden//2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden//2, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

def build_model(cfg, n_features):
    arch = cfg.get("architecture", "tabular_cnn")
    if arch == "mlp":
        return MLP(n_features, cfg.get("hidden", 128), cfg.get("dropout", 0.2))
    if arch == "tabular_cnn":
        return TabularCNN(n_features, cfg.get("hidden_channels", 32), cfg.get("dropout", 0.2))
    raise ValueError(f"Unsupported architecture: {arch}")
