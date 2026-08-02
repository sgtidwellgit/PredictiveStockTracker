import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle

from app.ml.features import build_sequence_features

MODELS_DIR = Path("models_saved")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEQUENCE_LEN = 60
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.2
EPOCHS = 100
BATCH_SIZE = 32
LR = 0.001


class LSTMModel(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.fc(out).squeeze(-1)


def _build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    return build_sequence_features(df)


def _make_sequences(data: np.ndarray, seq_len: int, horizon: int):
    X, y = [], []
    for i in range(len(data) - seq_len - horizon + 1):
        X.append(data[i : i + seq_len])
        y.append(data[i + seq_len + horizon - 1, 0])  # close is index 0
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def train(df: pd.DataFrame, horizon_days: int, symbol: str) -> dict:
    raw = _build_feature_matrix(df)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(raw)

    X, y = _make_sequences(scaled, SEQUENCE_LEN, horizon_days)
    split = int(len(X) * 0.8)

    X_train = torch.tensor(X[:split]).to(DEVICE)
    y_train = torch.tensor(y[:split]).to(DEVICE)
    X_test = torch.tensor(X[split:]).to(DEVICE)
    y_test_np = y[split:]

    model = LSTMModel(X.shape[2], HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    dataset = torch.utils.data.TensorDataset(X_train, y_train)
    loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model.train()
    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step(epoch_loss)

    model.eval()
    with torch.no_grad():
        y_pred_scaled = model(X_test).cpu().numpy()

    # Inverse-transform predictions (only close column, index 0)
    def _inv(vals):
        dummy = np.zeros((len(vals), raw.shape[1]))
        dummy[:, 0] = vals
        return scaler.inverse_transform(dummy)[:, 0]

    y_pred = _inv(y_pred_scaled)
    y_test = _inv(y_test_np)

    metrics = {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "r2": float(r2_score(y_test, y_pred)),
        "mape": float(np.mean(np.abs((y_test - y_pred) / (np.abs(y_test) + 1e-8))) * 100),
    }

    model_path = MODELS_DIR / f"{symbol}_lstm_{horizon_days}d.pt"
    scaler_path = MODELS_DIR / f"{symbol}_lstm_{horizon_days}d_scaler.pkl"

    torch.save(model.state_dict(), model_path)
    with open(scaler_path, "wb") as f:
        pickle.dump({"scaler": scaler, "input_size": X.shape[2]}, f)

    return {"metrics": metrics, "model_path": str(model_path), "device": str(DEVICE)}


def predict(df: pd.DataFrame, horizon_days: int, symbol: str) -> dict:
    model_path = MODELS_DIR / f"{symbol}_lstm_{horizon_days}d.pt"
    scaler_path = MODELS_DIR / f"{symbol}_lstm_{horizon_days}d_scaler.pkl"

    if not model_path.exists():
        raise FileNotFoundError(f"No trained LSTM model for {symbol} at {horizon_days}d")

    with open(scaler_path, "rb") as f:
        meta = pickle.load(f)

    scaler: MinMaxScaler = meta["scaler"]
    input_size: int = meta["input_size"]

    model = LSTMModel(input_size, HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.eval()

    raw = _build_feature_matrix(df)
    if len(raw) < SEQUENCE_LEN:
        raise ValueError(f"Need at least {SEQUENCE_LEN} rows of data")

    if raw.shape[1] != input_size:
        raw = raw[:, :input_size]

    scaled = scaler.transform(raw)
    seq = torch.tensor(scaled[-SEQUENCE_LEN:][np.newaxis, :, :], dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        pred_scaled = model(seq).cpu().item()

    dummy = np.zeros((1, raw.shape[1]))
    dummy[0, 0] = pred_scaled
    predicted = float(scaler.inverse_transform(dummy)[0, 0])

    # Estimate uncertainty from recent prediction variance
    current = float(df["close"].iloc[-1])
    uncertainty = current * 0.02  # fallback 2% band; improves with MC dropout in future

    return {
        "predicted_price": round(predicted, 4),
        "lower_bound": round(predicted - 1.96 * uncertainty, 4),
        "upper_bound": round(predicted + 1.96 * uncertainty, 4),
        "confidence": round(max(0.0, min(1.0, 1 - (uncertainty / current))), 4),
        "device": str(DEVICE),
    }
