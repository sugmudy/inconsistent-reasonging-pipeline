import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image


def _load_image(image_path: str) -> Image.Image:
    path = image_path
    if path.startswith("file://"):
        path = path[7:]
    image = Image.open(path).convert("RGB")
    return image


def _get_model_device(model) -> torch.device:
    try:
        return model.device
    except Exception:
        return next(model.parameters()).device


def _move_inputs_to_device(inputs: dict, device: torch.device) -> dict:
    moved = {}
    for k, v in inputs.items():
        if hasattr(v, "to"):
            moved[k] = v.to(device)
        else:
            moved[k] = v
    return moved


def run_single_vlm_inference(
    sample: dict[str, Any],
    model_bundle,
    prompt_text: str,
    generation_kwargs: dict,
) -> dict[str, Any]:
    model = model_bundle.model
    processor = model_bundle.processor

    image_path = str(sample["image_path"])
    image = _load_image(image_path)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]

    chat_text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = processor(
        text=[chat_text],
        images=[image],
        padding=True,
        return_tensors="pt",
    )

    device = _get_model_device(model)
    inputs = _move_inputs_to_device(inputs, device)

    start_time = time.time()

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            **generation_kwargs,
        )

    elapsed = time.time() - start_time

    input_token_len = inputs["input_ids"].shape[1]
    generated_trimmed = generated_ids[:, input_token_len:]

    decoded_text = processor.batch_decode(
        generated_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()

    return {
        "chat_text": chat_text,
        "raw_output": decoded_text,
        "generation_seconds": round(elapsed, 4),
    }