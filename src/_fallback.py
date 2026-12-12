"""TEMPORARY stand-ins for member B's modules, so A's scripts run before B's code is merged.

Interface agreed with B (B's real versions replace these automatically once present):
  - src/metric.py       : rouge_l(pred, ref) -> float, corpus_rouge_l(preds, refs) -> float
  - src/postprocess.py  : clean_title(text) -> str

Scripts import via `get_metric()` / `get_clean_title()`, which prefer B's modules.
Delete this file once B's modules are merged and verified.
"""
from __future__ import annotations

import re
import unicodedata


def _normalize(text: str) -> list[str]:
    # full-width -> half-width, drop whitespace and punctuation, split into characters
    text = unicodedata.normalize("NFKC", text or "")
    return [ch for ch in text if not ch.isspace() and not unicodedata.category(ch).startswith("P")]


def _lcs(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l(pred: str, ref: str) -> float:
    p, r = _normalize(pred), _normalize(ref)
    lcs = _lcs(p, r)
    if lcs == 0:
        return 0.0
    prec, rec = lcs / len(p), lcs / len(r)
    return 2 * prec * rec / (prec + rec)


def corpus_rouge_l(preds: list[str], refs: list[str]) -> float:
    assert len(preds) == len(refs)
    return sum(rouge_l(p, r) for p, r in zip(preds, refs)) / max(len(refs), 1)


_PREFIX = re.compile(r"^\s*(论文)?(标题|题目)\s*[:：]\s*")


def clean_title(text: str) -> str:
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    text = _PREFIX.sub("", lines[0] if lines else "")
    text = text.strip().strip("\"'“”‘’《》「」").strip()
    return text[:60]


def get_metric():
    try:
        from metric import corpus_rouge_l as c, rouge_l as r  # B's module
        return r, c, "metric.py"
    except ImportError:
        return rouge_l, corpus_rouge_l, "_fallback.py (temporary)"


def get_clean_title():
    try:
        from postprocess import clean_title as f  # B's module
        return f, "postprocess.py"
    except ImportError:
        return clean_title, "_fallback.py (temporary)"


def extractive_fallback(abstract: str, max_chars: int = 30) -> str:
    """Used when the model outputs an empty title (empty = 0 points): first clause of the abstract."""
    first = re.split(r"[。；;！？!?]", abstract or "", maxsplit=1)[0]
    first = re.sub(r"^(本文|该文|文章|论文|本研究)", "", first).strip("，, ")
    return first[:max_chars] or (abstract or "无标题")[:max_chars]
