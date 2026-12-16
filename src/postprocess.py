import re

_PREFIX = re.compile(r"^(?:论文)?(?:标题|题目)\s*[:：]\s*")
_PAIRS = {'"': '"', "'": "'", "“": "”", "‘": "’", "《": "》", "「": "」", "『": "』"}


def _unwrap(text: str) -> str:
    """Remove quotes / book-title marks only when one matching pair encloses the whole text."""
    text = text.strip()
    while len(text) >= 2 and _PAIRS.get(text[0]) == text[-1]:
        left, right, inner = text[0], text[-1], text[1:-1]
        if left == right:
            if left in inner:  # "A"与"B"
                break
        else:
            depth = 0
            for c in inner:
                depth += (c == left) - (c == right)
                if depth < 0:  # the first mark closes early: 《A》与《B》
                    break
            if depth != 0:
                break
        text = inner.strip()
    return text


def clean_title(text: str) -> str:
    line = next((s.strip() for s in (text or "").splitlines() if s.strip()), "")
    return _unwrap(_PREFIX.sub("", _unwrap(line)))


def extractive_fallback(abstract: str, max_chars: int = 30) -> str:
    text = " ".join((abstract or "").split())
    first = re.split(r"[。；;！？!?]", text, maxsplit=1)[0]
    first = re.sub(r"^(本文|该文|文章|论文|本研究)", "", first).strip("，, ")
    return (first or text or "无标题")[:max_chars]
