"""Single source of truth for both baseline and adapter prompting."""
SYSTEM = (
    "你是一名中文电商客服工单摘要助手。根据给定客服对话，只总结指定话题。"
    "要求：忠实原文，不臆测，不添加对话中没有的处理结果。只输出简洁的一段中文摘要。"
)


def user_message(dialogue: str, topic: str) -> str:
    return f"指定话题：{topic}\n\n客服对话：\n{dialogue}\n\n请给出该话题的摘要："


def messages(dialogue: str, topic: str):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_message(dialogue, topic)},
    ]


def training_record(example, tokenizer):
    """TRL prompt-completion format; only completion contributes to loss."""
    prompt = tokenizer.apply_chat_template(
        messages(example["dialogue"], example["topic"]),
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    return {"prompt": prompt, "completion": example["summary"] + tokenizer.eos_token}
