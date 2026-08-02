"""
FinBERT sentiment — financial-domain BERT model, far more accurate than VADER
for stock news and social media. Model downloads ~440MB on first use.
Runs on CUDA if available (4090 makes inference near-instant).
"""

import os

import torch
from transformers import pipeline as hf_pipeline

_pipe = None
_unavailable = False  # set once a load attempt fails, so we don't retry the network per-text


def _load_pipeline(device: int):
    return hf_pipeline(
        "text-classification",
        model="ProsusAI/finbert",
        # ProsusAI/finbert only ships pytorch_model.bin on main, which transformers
        # refuses to load via torch.load below torch 2.6 (CVE-2025-32434). This PR
        # ref has a safetensors conversion of the same weights, sidestepping that.
        revision="refs/pr/29",
        device=device,
        truncation=True,
        max_length=512,
    )


def _get_pipeline():
    global _pipe, _unavailable
    if _unavailable:
        raise RuntimeError("finbert previously failed to load; not retrying this session")
    if _pipe is None:
        device = 0 if torch.cuda.is_available() else -1

        # Prefer the local cache so a dead/unreachable huggingface.co never blocks scoring
        # when the model has already been downloaded once. HF_HUB_OFFLINE is the only
        # offline switch that doesn't leak into per-call tokenizer/model kwargs.
        prev_offline = os.environ.get("HF_HUB_OFFLINE")
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            _pipe = _load_pipeline(device)
        except Exception:
            _pipe = None
        finally:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline

        if _pipe is None:
            try:
                _pipe = _load_pipeline(device)
            except Exception:
                _unavailable = True
                raise
    return _pipe


def score(text: str) -> tuple[float, float]:
    """
    Returns (compound_score, confidence).
    compound_score: -1.0 (bearish) to +1.0 (bullish)
    confidence: 0.0 to 1.0
    Falls back to (0.0, 0.0) on any error.
    """
    if not text or not text.strip():
        return 0.0, 0.0
    try:
        pipe = _get_pipeline()
        result = pipe(text[:2000])[0]
        label = result["label"]      # positive / negative / neutral
        conf = float(result["score"])
        if label == "positive":
            return round(conf, 4), round(conf, 4)
        elif label == "negative":
            return round(-conf, 4), round(conf, 4)
        else:
            return 0.0, round(conf, 4)
    except Exception:
        return 0.0, 0.0


def is_available() -> bool:
    try:
        _get_pipeline()
        return True
    except Exception:
        return False
