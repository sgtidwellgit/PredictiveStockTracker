"""
CNN-LSTM hybrid model.
1D convolutional layers extract local chart patterns (breakouts, consolidations),
then LSTM layers capture the temporal sequence memory across those patterns.
"""

import numpy as np
import pandas as pd
import pickle
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.ml.features import build_sequence_features

MODELS_DIR   = Path("models_saved")
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEQUENCE_LEN = 60
CNN_CHANNELS = 64
LSTM_HIDDEN  = 128
LSTM_LAYERS  = 2
DROPOUT      = 0.2
EPOCHS       = 100
BATCH_SIZE   = 32
LR           = 1e-3


class CNNLSTMModel(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(input_size, CNN_CHANNELS, kernel_size=5, padding=2),
            nn.BatchNorm1d(CNN_CHANNELS),
            nn.ReLU(),
            nn.Conv1d(CNN_CHANNELS, CNN_CHANNELS, kernel_size=3, padding=1),
            nn.BatchNorm1d(CNN_CHANNELS),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
        )
        self.lstm = nn.LSTM(
            CNN_CHANNELS, LSTM_HIDDEN, LSTM_LAYERS,
            batch_first=True,
            dropout=DROPOUT if LSTM_LAYERS > 1 else 0.0,
        )
        self.drop = nn.Dropout(DROPOUT)
        self.fc   = nn.Linear(LSTM_HIDDEN, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)          # (B, T, F) → (B, F, T)
        x = self.cnn(x)                  # (B, CNN_CHANNELS, T)
        x = x.permute(0, 2, 1)          # (B, T, CNN_CHANNELS)
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1])).squeeze(-1)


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

    model     = CNNLSTMModel(X.shape[2]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_tr, y_tr),
        batch_size=BATCH_SIZE, shuffle=True,
    )

    model.train()
    for _ in range(EPOCHS):
        epoch_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step(epoch_loss)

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

    model_path  = MODELS_DIR / f"{symbol}_cnnlstm_{horizon_days}d.pt"
    scaler_path = MODELS_DIR / f"{symbol}_cnnlstm_{horizon_days}d_scaler.pkl"
    MODELS_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), model_path)
    with open(scaler_path, "wb") as f:
        pickle.dump({"scaler": scaler, "input_size": X.shape[2]}, f)

    return {"metrics": metrics, "model_path": str(model_path), "device": str(DEVICE)}


def predict(df: pd.DataFrame, horizon_days: int, symbol: str) -> dict:
    model_path  = MODELS_DIR / f"{symbol}_cnnlstm_{horizon_days}d.pt"
    scaler_path = MODELS_DIR / f"{symbol}_cnnlstm_{horizon_days}d_scaler.pkl"

    if not model_path.exists():
        raise FileNotFoundError(f"No trained CNN-LSTM for {symbol} {horizon_days}d")

    with open(scaler_path, "rb") as f:
        meta = pickle.load(f)

    scaler: MinMaxScaler = meta["scaler"]
    input_size: int      = meta["input_size"]

    model = CNNLSTMModel(input_size).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.eval()

    raw = build_sequence_features(df)
    if len(raw) < SEQUENCE_LEN:
        raise ValueError(f"Need at least {SEQUENCE_LEN} rows of data")

    if raw.shape[1] != input_size:
        raw = raw[:, :input_size]

    scaled = scaler.transform(raw)
    seq    = torch.tensor(scaled[-SEQUENCE_LEN:][np.newaxis], dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        pred_sc = model(seq).cpu().item()

    dummy       = np.zeros((1, raw.shape[1]))
    dummy[0, 0] = pred_sc
    predicted   = float(scaler.inverse_transform(dummy)[0, 0])
    current     = float(df["close"].iloc[-1])
    unc         = current * 0.02

    return {
        "predicted_price": round(predicted, 4),
        "lower_bound":     round(predicted - 1.96 * unc, 4),
        "upper_bound":     round(predicted + 1.96 * unc, 4),
        "confidence":      round(max(0.0, min(1.0, 1 - unc / max(current, 1e-8))), 4),
        "device":          str(DEVICE),
    }
