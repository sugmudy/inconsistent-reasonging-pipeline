from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class Qwen3Bundle:
    model: Any
    tokenizer: Any
    model_path: str
    torch_dtype: str
    device_map: str | dict | None


def _resolve_torch_dtype(dtype_name: str | None):
    if dtype_name is None:
        return "auto"

    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "auto": "auto",
    }
    if dtype_name not in mapping:
        raise ValueError(f"不支持的 torch_dtype: {dtype_name}")
    return mapping[dtype_name]


def load_qwen3_from_config(config: dict) -> Qwen3Bundle:
    model_path = str(config["model_path"])
    load_cfg = config.get("load", {})

    torch_dtype_name = load_cfg.get("torch_dtype", "auto")
    device_map = load_cfg.get("device_map", "auto")
    trust_remote_code = load_cfg.get("trust_remote_code", True)

    torch_dtype = _resolve_torch_dtype(torch_dtype_name)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
    )
    model.eval()

    return Qwen3Bundle(
        model=model,
        tokenizer=tokenizer,
        model_path=model_path,
        torch_dtype=str(torch_dtype_name),
        device_map=device_map,
    )