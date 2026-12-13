"""Character ROUGE-L F1, macro-averaged over papers."""
import unicodedata


def normalize(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text or "")
                   if not c.isspace() and not unicodedata.category(c).startswith("P"))


def rouge_l(pred: str, ref: str) -> float:
    p, r = normalize(pred), normalize(ref)
    if not p or not r:
        return 0.0
    # Bit j marks an increase in LCS length at column j of the DP row.
    masks = {}
    for j, c in enumerate(r):
        masks[c] = masks.get(c, 0) | (1 << j)
    row = 0
    for c in p:
        matches = row | masks.get(c, 0)
        row = matches & ~(matches - ((row << 1) | 1))
    return 2 * row.bit_count() / (len(p) + len(r))


def corpus_rouge_l(preds: list[str], refs: list[str]) -> float:
    if len(preds) != len(refs):
        raise ValueError("prediction and reference counts differ")
    return sum(rouge_l(p, r) for p, r in zip(preds, refs)) / max(1, len(refs))
