"""
Temporal Transformer with multi-head self-attention.
Self-attention learns which past time steps matter most — better at capturing
non-local dependencies than LSTM's fixed memory window.
"""

import math
import numpy as np
import pandas as pd
import pickle
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.ml.features import build_sequence_features

MODELS_DIR  = Path("models_saved")
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEQUENCE_LEN = 60
D_MODEL      = 128
NHEAD        = 4        # d_model / nhead = 32 per head
NUM_LAYERS   = 4
DIM_FF       = 512
DROPOUT      = 0.1
EPOCHS       = 80
BATCH_SIZE   = 64
LR           = 5e-4


class _PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float, max_len: int = 512):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, :x.size(1)])


class TransformerModel(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.proj    = nn.Linear(input_size, D_MODEL)
        self.pos_enc = _PositionalEncoding(D_MODEL, DROPOUT)
        enc_layer    = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=NHEAD, dim_feedforward=DIM_FF,
            dropout=DROPOUT, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=NUM_LAYERS)
        self.norm    = nn.LayerNorm(D_MODEL)
        self.head    = nn.Sequential(
            nn.Linear(D_MODEL, D_MODEL // 2),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(D_MODEL // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pos_enc(self.proj(x))    # (B, T, D_MODEL)
        x = self.encoder(x)               # (B, T, D_MODEL)
        x = self.norm(x[:, -1])           # last timestep  (B, D_MODEL)
        return self.head(x).squeeze(-1)


def _sequences(data: np.ndarray, seq_len: int, horizon: int):
    X, y = [], []
    for i in range(len(data) - seq_len - horizon + 1):
        X.append(data[i: i + seq_len])
        y.append(data[i + seq_len + horizon - 1, 0])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def train(df: pd.DataFrame, horizon_days: int, symbol: str) -> dict:
    raw    = build_sequence_features(df)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(raw)

    X, y  = _sequences(scaled, SEQUENCE_LEN, horizon_days)
    split = int(len(X) * 0.8)

    X_tr, y_tr = torch.tensor(X[:split]).to(DEVICE), torch.tensor(y[:split]).to(DEVICE)
    X_te, y_te = torch.tensor(X[split:]).to(DEVICE),  y[split:]

    model     = TransformerModel(X.shape[2]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.HuberLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_tr, y_tr),
        batch_size=BATCH_SIZE, shuffle=True,
    )

    model.train()
    for _ in range(EPOCHS):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        pred_sc = model(X_te).cpu().numpy()

    def _inv(v):
        d = np.zeros((len(v), raw.shape[1]))
        d[:, 0] = v
        return scaler.inverse_transform(d)[:, 0]

    y_pred, y_test = _inv(pred_sc), _inv(y_te)

    denom = np.abs(y_test) + 1e-8
    metrics = {
        "mae":  float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "r2":   float(r2_score(y_test, y_pred)),
        "mape": float(np.mean(np.abs((y_test - y_pred) / denom)) * 100),
    }

    model_path  = MODELS_DIR / f"{symbol}_transformer_{horizon_days}d.pt"
    scaler_path = MODELS_DIR / f"{symbol}_transformer_{horizon_days}d_scaler.pkl"
    MODELS_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), model_path)
    with open(scaler_path, "wb") as f:
        pickle.dump({"scaler": scaler, "input_size": X.shape[2]}, f)

    return {"metrics": metrics, "model_path": str(model_path), "device": str(DEVICE)}


def predict(df: pd.DataFrame, horizon_days: int, symbol: str) -> dict:
    model_path  = MODELS_DIR / f"{symbol}_transformer_{horizon_days}d.pt"
    scaler_path = MODELS_DIR / f"{symbol}_transformer_{horizon_days}d_scaler.pkl"

    if not model_path.exists():
        raise FileNotFoundError(f"No trained Transformer for {symbol} {horizon_days}d")

    with open(scaler_path, "rb") as f:
        meta = pickle.load(f)

    scaler: MinMaxScaler = meta["scaler"]
    input_size: int      = meta["input_size"]

    model = TransformerModel(input_size).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.eval()

    raw = build_sequence_features(df)
    if len(raw) < SEQUENCE_LEN:
        raise ValueError(f"Need at least {SEQUENCE_LEN} data rows")

    # Handle feature count mismatch (model trained before enrichment was added)
    if raw.shape[1] != input_size:
        raw = raw[:, :input_size]

    scaled = scaler.transform(raw)
    seq    = torch.tensor(scaled[-SEQUENCE_LEN:][np.newaxis], dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        pred_sc = model(seq).cpu().item()

    dummy      = np.zeros((1, raw.shape[1]))
    dummy[0, 0] = pred_sc
    predicted  = float(scaler.inverse_transform(dummy)[0, 0])
    current    = float(df["close"].iloc[-1])
    unc        = current * 0.02

    return {
        "predicted_price": round(predicted, 4),
        "lower_bound":     round(predicted - 1.96 * unc, 4),
        "upper_bound":     round(predicted + 1.96 * unc, 4),
        "confidence":      round(max(0.0, min(1.0, 1 - unc / max(current, 1e-8))), 4),
        "device":          str(DEVICE),
    }
