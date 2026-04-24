from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


@dataclass
class Qwen25VLBundle:
    model: Any
    processor: Any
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


def load_qwen25vl_from_config(config: dict) -> Qwen25VLBundle:
    model_path = str(config["model_path"])
    load_cfg = config.get("load", {})

    torch_dtype_name = load_cfg.get("torch_dtype", "auto")
    device_map = load_cfg.get("device_map", "auto")
    attn_implementation = load_cfg.get("attn_implementation", None)

    torch_dtype = _resolve_torch_dtype(torch_dtype_name)

    model_kwargs = {
        "torch_dtype": torch_dtype,
        "device_map": device_map,
    }
    if attn_implementation is not None:
        model_kwargs["attn_implementation"] = attn_implementation

    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            **model_kwargs,
        )
    except TypeError:
        # 某些 transformers 版本可能不接受 attn_implementation
        model_kwargs.pop("attn_implementation", None)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            **model_kwargs,
        )

    processor = AutoProcessor.from_pretrained(model_path, use_fast=True)
    model.eval()

    return Qwen25VLBundle(
        model=model,
        processor=processor,
        model_path=model_path,
        torch_dtype=str(torch_dtype_name),
        device_map=device_map,
    )