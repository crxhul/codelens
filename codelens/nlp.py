"""Hinglish-aware frustration scoring for commit messages.

Pipeline: (1) VADER negativity, with its lexicon EXTENDED by Hinglish words
          (falls back to a tiny built-in scorer if vaderSentiment is not installed)
          (2) frustration-lexicon hit rate (English + Hinglish)
          (3) optional transformer model (set env CODELENS_HF_MODEL to a Hugging Face
              sentiment model id that you have verified supports Hinglish).
Output: frustration score in [0, 1].
"""
import os
import re

# valence on VADER's -4..+4 scale (romanised Hinglish)
HINGLISH_LEXICON = {
    "bakwas": -2.5, "faltu": -2.0, "bekaar": -2.0, "bekar": -2.0, "pagal": -1.8,
    "pareshan": -2.2, "pareshaan": -2.2, "thak": -1.8, "thakaan": -2.0, "tang": -1.8,
    "kharab": -2.0, "barbaad": -2.3, "kachra": -2.2, "jhol": -1.5, "locha": -1.5,
    "dikkat": -1.8, "mushkil": -1.5, "galat": -1.5, "nahi": -0.6, "nai": -0.6,
    "yaar": -0.3, "uff": -1.5, "arre": -0.8, "hadd": -1.5, "bura": -1.8,
    "chalega": 0.5, "badhiya": 2.0, "mast": 1.8, "sahi": 1.2, "accha": 1.0, "theek": 0.8,
}
HINGLISH_PHRASES = ["nahi chal", "nahi ho raha", "kuch nahi", "dimag kharab", "thak gaya",
                    "thak gya", "samajh nahi", "sab kharab", "phir se", "fir se", "kab tak",
                    "mar gaya", "bhai please", "kya hai ye", "ho gaya yaar"]
EN_FRUSTRATION = {
    "wtf", "ugh", "argh", "damn", "stupid", "hate", "broken", "annoying", "why", "finally",
    "again", "stuck", "hell", "terrible", "awful", "ridiculous", "useless", "crap", "shit",
    "idiot", "nonsense", "tired", "exhausted", "sigh", "agh", "hopeless", "pain", "mess",
    "garbage", "worst", "fml",
}
EN_PHRASES = ["give up", "kill me", "cant believe", "can't believe"]

_vader = None
try:  # optional dependency
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _vader = SentimentIntensityAnalyzer()
    _vader.lexicon.update(HINGLISH_LEXICON)
except Exception:  # pragma: no cover
    _vader = None

_FALLBACK_NEG = set(EN_FRUSTRATION) | set(k for k, v in HINGLISH_LEXICON.items() if v < -1)
_hf_pipe = None


def _norm(text: str) -> str:
    t = str(text).lower()
    return re.sub(r"(.)\1{2,}", r"\1\1", t)  # "yaarrrr" -> "yaarr"


def _negativity(text: str) -> float:
    if _vader is not None:
        return max(0.0, -_vader.polarity_scores(text)["compound"])
    toks = re.findall(r"[a-z']+", text)
    hits = sum(t in _FALLBACK_NEG for t in toks)
    return min(1.0, 0.5 * hits)


def _hf_negativity(text: str):
    """Optional transformer score. Returns None if no model configured/available."""
    global _hf_pipe
    name = os.environ.get("CODELENS_HF_MODEL")
    if not name:
        return None
    try:
        if _hf_pipe is None:
            from transformers import pipeline
            _hf_pipe = pipeline("text-classification", model=name, top_k=None, truncation=True)
        out = _hf_pipe(text)[0]
        for d in out:
            if "neg" in d["label"].lower():
                return float(d["score"])
    except Exception:
        return None
    return None


def frustration_score(message: str) -> float:
    """Frustration in [0,1] for one commit message (English / Hinglish / mixed)."""
    t = _norm(message)
    toks = re.findall(r"[a-z']+", t)
    hits = sum(tok in EN_FRUSTRATION for tok in toks)
    hits += sum(tok in HINGLISH_LEXICON and HINGLISH_LEXICON[tok] <= -1.5 for tok in toks)
    hits += sum(p in t for p in HINGLISH_PHRASES) + sum(p in t for p in EN_PHRASES)
    neg = _negativity(t)
    hf = _hf_negativity(t)
    if hf is not None:
        neg = 0.5 * neg + 0.5 * hf
    shout = 1.0 if ("!!" in message or re.search(r"\b[A-Z]{4,}\b", message)) else 0.0
    return float(min(1.0, 0.6 * neg + 0.4 * min(1.0, hits / 2.0) + 0.15 * shout))
