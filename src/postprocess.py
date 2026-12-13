import re

_PREFIX = re.compile(r"^(?:论文)?(?:标题|题目)\s*[:：]\s*")
_QUOTES = """ "'“”‘’《》「」『』"""


def clean_title(text: str) -> str:
    line = next((s.strip() for s in (text or "").splitlines() if s.strip()), "")
    return _PREFIX.sub("", line.strip(_QUOTES)).strip(_QUOTES).strip()


def extractive_fallback(abstract: str, max_chars: int = 30) -> str:
    text = " ".join((abstract or "").split())
    first = re.split(r"[。；;！？!?]", text, maxsplit=1)[0]
    first = re.sub(r"^(本文|该文|文章|论文|本研究)", "", first).strip("，, ")
    return (first or text or "无标题")[:max_chars]
