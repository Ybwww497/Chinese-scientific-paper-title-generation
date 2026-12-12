"""Prompt template shared by LoRA training, DPO training and inference.

Training and inference MUST build prompts the same way, so every script imports from here.
Changing the template means retraining the LoRA / DPO adapters.
"""
from __future__ import annotations

SYSTEM_PROMPT = "你是一名科技论文写作助手，擅长为中文科技论文拟定简洁、准确的标题。"

USER_TEMPLATE = (
    "请根据下面的中文科技论文摘要，为论文拟一个标题。"
    "标题应概括研究对象、方法或主要结论，长度一般为 8 到 40 个汉字，只输出标题本身。\n\n"
    "摘要：{abstract}"
)


def truncate_abstract(abstract: str, tokenizer, max_tokens: int) -> str:
    """Cut the abstract to at most `max_tokens` tokens (keeps the beginning)."""
    ids = tokenizer(abstract, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_tokens:
        return abstract
    return tokenizer.decode(ids[:max_tokens], skip_special_tokens=True)


def build_messages(abstract: str, few_shots: list[dict] | None = None) -> list[dict]:
    """Chat messages for one sample. `few_shots` is a list of {"abstract", "title"} examples."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in few_shots or []:
        messages.append({"role": "user", "content": USER_TEMPLATE.format(abstract=ex["abstract"])})
        messages.append({"role": "assistant", "content": ex["title"]})
    messages.append({"role": "user", "content": USER_TEMPLATE.format(abstract=abstract)})
    return messages


def prompt_text(tokenizer, abstract: str, few_shots: list[dict] | None = None) -> str:
    """Prompt string ending with the assistant turn header, ready for generation."""
    return tokenizer.apply_chat_template(
        build_messages(abstract, few_shots), tokenize=False, add_generation_prompt=True
    )
