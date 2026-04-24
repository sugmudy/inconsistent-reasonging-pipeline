import re
import time
from typing import Any

import torch


def _get_model_device(model) -> torch.device:
    try:
        return model.device
    except Exception:
        return next(model.parameters()).device


def _strip_thinking_text(text: str) -> str:
    """
    Qwen3 有时可能输出 <think>...</think>。
    judge 任务只需要最终 JSON，因此这里做一次清理。
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return text.strip()


def build_qwen3_generation_kwargs(model_config: dict, tokenizer) -> dict:
    gen_cfg = model_config.get("generate", {})

    kwargs = {
        "max_new_tokens": gen_cfg.get("max_new_tokens", 256),
        "do_sample": gen_cfg.get("do_sample", False),
    }

    if gen_cfg.get("temperature", None) is not None:
        kwargs["temperature"] = gen_cfg["temperature"]
    if gen_cfg.get("top_p", None) is not None:
        kwargs["top_p"] = gen_cfg["top_p"]
    if gen_cfg.get("top_k", None) is not None:
        kwargs["top_k"] = gen_cfg["top_k"]

    pad_token_id = tokenizer.pad_token_id
    eos_token_id = tokenizer.eos_token_id

    if pad_token_id is None:
        pad_token_id = eos_token_id

    if pad_token_id is not None:
        kwargs["pad_token_id"] = pad_token_id
    if eos_token_id is not None:
        kwargs["eos_token_id"] = eos_token_id

    return kwargs


def run_qwen3_judge_generation(
    prompt: str,
    model_bundle,
    generation_kwargs: dict,
) -> dict[str, Any]:
    model = model_bundle.model
    tokenizer = model_bundle.tokenizer

    messages = [
        {
            "role": "user",
            "content": prompt,
        }
    ]

    try:
        chat_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        chat_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    inputs = tokenizer(
        [chat_text],
        return_tensors="pt",
        padding=True,
    )

    device = _get_model_device(model)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    start_time = time.time()

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            **generation_kwargs,
        )

    elapsed = time.time() - start_time

    input_len = inputs["input_ids"].shape[1]
    output_ids = generated_ids[:, input_len:]

    raw_text = tokenizer.batch_decode(
        output_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()

    raw_text = _strip_thinking_text(raw_text)

    return {
        "judge_prompt": prompt,
        "raw_judge_output": raw_text,
        "judge_seconds": round(elapsed, 4),
    }