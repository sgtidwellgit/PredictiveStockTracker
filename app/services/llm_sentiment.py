"""
Local LLM sentiment scoring using HuggingFace transformers.

Loads the model once on first call and keeps it in GPU memory.
Call unload() after bulk scoring to free VRAM before ML training begins.

Default model: Qwen2.5-7B-Instruct (instruction-tuned, excellent at JSON output).
Override via LLM_MODEL_PATH in .env.
"""
from __future__ import annotations
import json
import logging
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.config import settings

logger = logging.getLogger(__name__)

_model     = None
_tokenizer = None
_loaded_path: str | None = None

_PROMPT_TEMPLATE = """You are a financial analyst. Analyze the following news headlines and posts about {symbol} and rate the overall market sentiment.

{texts}

Respond with JSON only, no other text:
{{"score": <float from -1.0 (very bearish) to 1.0 (very bullish)>, "reason": "<one concise sentence explaining your rating>"}}"""


def _model_path() -> str:
    return getattr(settings, "llm_model_path",
                   r"D:\languagemodels\base_models\QwenQwen2.5-7B-Instruct")


def is_available() -> bool:
    from pathlib import Path
    return Path(_model_path()).exists()


def load() -> bool:
    global _model, _tokenizer, _loaded_path
    if _model is not None:
        return True
    path = _model_path()
    from pathlib import Path
    if not Path(path).exists():
        logger.warning("LLM model path not found: %s", path)
        return False
    try:
        logger.info("Loading LLM from %s ...", path)
        _tokenizer = AutoTokenizer.from_pretrained(path)
        _model = AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.bfloat16,
            device_map="auto",
        )
        _model.eval()
        _loaded_path = path
        logger.info("LLM loaded on %s", next(_model.parameters()).device)
        return True
    except Exception as e:
        logger.warning("Failed to load LLM: %s", e)
        return False


def unload() -> None:
    """Free GPU memory — call this after bulk scoring, before ML model training."""
    global _model, _tokenizer, _loaded_path
    if _model is None:
        return
    del _model
    del _tokenizer
    _model = None
    _tokenizer = None
    _loaded_path = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("LLM unloaded, VRAM freed")


def score_batch(texts: list[str], symbol: str) -> tuple[float, float, str]:
    """
    Score a batch of financial texts about `symbol` in a single LLM call.
    Returns (sentiment_score -1..1, magnitude 0..1, reason str).
    Falls back to (0.0, 0.0, "") if LLM unavailable or call fails.
    """
    if not load():
        return 0.0, 0.0, ""
    if not texts:
        return 0.0, 0.0, ""

    # Trim and number each text so the model can reference them
    formatted = "\n".join(
        f"{i+1}. {t[:400]}" for i, t in enumerate(texts[:15])
    )
    prompt = _PROMPT_TEMPLATE.format(symbol=symbol, texts=formatted)

    messages = [{"role": "user", "content": prompt}]
    try:
        text_input = _tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = _tokenizer([text_input], return_tensors="pt").to(_model.device)

        with torch.no_grad():
            generated = _model.generate(
                **inputs,
                max_new_tokens=200,
                temperature=0.1,
                do_sample=True,
                pad_token_id=_tokenizer.eos_token_id,
            )

        output_ids = generated[0][len(inputs.input_ids[0]):]
        response = _tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        logger.info("LLM raw response for %s: %s", symbol, response[:300])

        json_match = re.search(r'\{.*?\}', response, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())
            raw_score = float(data.get("score", 0.0))
            score_val = round(max(-1.0, min(1.0, raw_score)), 4)
            reason    = str(data.get("reason", ""))[:500]
            return score_val, round(abs(score_val), 4), reason

        logger.warning("LLM response had no parseable JSON for %s: %s", symbol, response[:200])
    except Exception as e:
        logger.warning("LLM scoring failed for %s: %s", symbol, e)

    return 0.0, 0.0, ""
