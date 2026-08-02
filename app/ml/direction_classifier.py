"""
Direction classifier: predicts UP / DOWN / FLAT for a given horizon.

Labels (per horizon):
  UP   — return >  FLAT_BAND
  DOWN — return < -FLAT_BAND
  FLAT — |return| <= FLAT_BAND

Uses XGBoost multiclass + Platt scaling (CalibratedClassifierCV) so that
when the model says "70% UP" it should be correct roughly 70% of the time.
Raw softmax outputs are typically overconfident — calibration corrects this.

Returns for predict():
  {up_prob, down_prob, flat_prob, direction, direction_confidence,
   is_calibrated, n_train_samples}
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import LabelEncoder

from app.ml.features import build_tabular_features

MODELS_DIR = Path("models_saved")

# Flat band by horizon: |return| <= band → FLAT label
_FLAT_BAND = {
    1:   0.005,   # 0.5%  — 1-day noise threshold
    5:   0.010,   # 1.0%  — 5-day noise threshold
    21:  0.025,   # 2.5%  — 21-day
    126: 0.050,   # 5.0%  — 126-day
}
_DEFAULT_FLAT_BAND = 0.010

CLASSES = ["DOWN", "FLAT", "UP"]
MIN_SAMPLES_PER_CLASS = 10


def _flat_band(horizon_days: int) -> float:
    for h, band in sorted(_FLAT_BAND.items()):
        if horizon_days <= h:
            return band
    return _DEFAULT_FLAT_BAND


def _make_labels(closes: pd.Series, horizon_days: int) -> pd.Series:
    future_return = closes.shift(-horizon_days) / closes - 1
    band = _flat_band(horizon_days)
    labels = pd.Series("FLAT", index=future_return.index)
    labels[future_return >  band] = "UP"
    labels[future_return < -band] = "DOWN"
    return labels


def train(df: pd.DataFrame, horizon_days: int, symbol: str) -> dict:
    feat = build_tabular_features(df, horizon_days=horizon_days).copy()
    labels = _make_labels(df["close"], horizon_days).reindex(feat.index)

    combined = feat.copy()
    combined["_label"] = labels
    combined = combined.dropna()

    feature_cols = [c for c in combined.columns if c != "_label"]
    X = combined[feature_cols].values
    y_str = combined["_label"].values

    # Need at least MIN_SAMPLES_PER_CLASS in each class to train
    classes_present, counts = np.unique(y_str, return_counts=True)
    if len(classes_present) < 3 or counts.min() < MIN_SAMPLES_PER_CLASS:
        return {
            "error": f"Insufficient class balance for direction classifier (classes: {dict(zip(classes_present, counts))})",
            "n_samples": len(X),
        }

    le = LabelEncoder()
    le.fit(CLASSES)
    y = le.transform(y_str)

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    base_clf = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softmax",
        num_class=3,
        use_label_encoder=False,
        eval_metric="mlogloss",
        device="cuda",
        verbosity=0,
    )

    # Platt scaling calibration: requires at least 5 samples in CV folds
    n_cv = min(5, int(len(X_train) / 20))
    n_cv = max(2, n_cv)
    try:
        clf = CalibratedClassifierCV(base_clf, method="sigmoid", cv=n_cv)
        clf.fit(X_train, y_train)
        is_calibrated = True
    except Exception:
        base_clf.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        clf = base_clf
        is_calibrated = False

    # Accuracy on test set
    if hasattr(clf, "predict_proba"):
        y_pred = np.argmax(clf.predict_proba(X_test), axis=1)
    else:
        y_pred = clf.predict(X_test)
    accuracy = float(np.mean(y_pred == y_test))

    path = MODELS_DIR / f"{symbol}_direction_{horizon_days}d.pkl"
    MODELS_DIR.mkdir(exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({
            "clf": clf,
            "le": le,
            "feature_cols": feature_cols,
            "is_calibrated": is_calibrated,
            "flat_band": _flat_band(horizon_days),
        }, f)

    return {
        "accuracy":      round(accuracy, 4),
        "is_calibrated": is_calibrated,
        "n_train":       int(len(X_train)),
        "class_counts":  dict(zip(classes_present, counts.tolist())),
        "model_path":    str(path),
    }


def predict(df: pd.DataFrame, horizon_days: int, symbol: str) -> dict:
    path = MODELS_DIR / f"{symbol}_direction_{horizon_days}d.pkl"
    if not path.exists():
        raise FileNotFoundError(f"No direction classifier for {symbol} at {horizon_days}d")

    with open(path, "rb") as f:
        saved = pickle.load(f)

    clf          = saved["clf"]
    le: LabelEncoder = saved["le"]
    feature_cols = saved["feature_cols"]
    is_calibrated = saved.get("is_calibrated", False)

    feat = build_tabular_features(df, horizon_days=horizon_days)
    if feat.empty:
        raise ValueError("Not enough data")

    for c in feature_cols:
        if c not in feat.columns:
            feat[c] = 0.0

    last = feat[feature_cols].iloc[[-1]].values

    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(last)[0]
    else:
        pred_idx = int(clf.predict(last)[0])
        probs = np.eye(3)[pred_idx]

    # Map probabilities to class labels
    # le.classes_ is sorted: DOWN=0, FLAT=1, UP=2
    class_to_idx = {c: i for i, c in enumerate(le.classes_)}
    up_prob   = float(probs[class_to_idx.get("UP",   2)])
    flat_prob = float(probs[class_to_idx.get("FLAT", 1)])
    down_prob = float(probs[class_to_idx.get("DOWN", 0)])

    direction = CLASSES[int(np.argmax(probs))]
    # 1 - entropy / max_entropy gives a 0-1 confidence score
    entropy    = -np.sum(probs * np.log(probs + 1e-9))
    max_entropy = np.log(3)
    direction_confidence = float(round(1 - entropy / max_entropy, 4))

    return {
        "up_prob":              round(up_prob, 4),
        "flat_prob":            round(flat_prob, 4),
        "down_prob":            round(down_prob, 4),
        "direction":            direction,
        "direction_confidence": direction_confidence,
        "is_calibrated":        is_calibrated,
    }
