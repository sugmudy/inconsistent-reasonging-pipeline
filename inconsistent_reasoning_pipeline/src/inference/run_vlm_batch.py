import traceback
from pathlib import Path
from typing import Any

from src.common.json_utils import load_jsonl, save_json, save_jsonl
from src.common.logger import get_logger
from src.common.paths import ensure_dir
from src.inference.generation_controller import build_generation_kwargs
from src.inference.load_qwen25vl import load_qwen25vl_from_config
from src.inference.prompt_builder import build_prompt_text, load_prompt_template
from src.inference.run_vlm_single import run_single_vlm_inference
from src.parsing.parse_vlm_output import parse_vlm_output


def run_vlm_batch_experiment(
    experiment_name: str,
    dataset_jsonl_path: str,
    model_config: dict,
    prompt_config: dict,
    generation_config: dict,
    output_dir: str | Path,
    log_file: str | Path,
    limit_items: int | None = None,
    save_every: int = 10,
) -> dict[str, Any]:
    logger = get_logger(f"run_vlm_batch.{experiment_name}", log_file=log_file)
    output_dir = ensure_dir(output_dir)

    logger.info("Loading dataset from %s", dataset_jsonl_path)
    records = load_jsonl(dataset_jsonl_path)
    if limit_items is not None:
        records = records[:limit_items]
    logger.info("Dataset loaded. item_count=%d", len(records))

    logger.info("Loading model...")
    model_bundle = load_qwen25vl_from_config(model_config)
    logger.info("Model loaded from %s", model_bundle.model_path)

    logger.info("Loading prompt template...")
    prompt_template, output_tags = load_prompt_template(prompt_config)

    generation_kwargs = build_generation_kwargs(generation_config, processor=model_bundle.processor)
    logger.info("Generation kwargs: %s", generation_kwargs)

    raw_outputs = []
    parsed_outputs = []
    failed_samples = []

    raw_output_path = output_dir / "raw_outputs.jsonl"
    parsed_output_path = output_dir / "parsed_outputs.jsonl"
    failed_output_path = output_dir / "failed_samples.jsonl"
    metadata_path = output_dir / "metadata.json"

    for idx, sample in enumerate(records):
        item_id = sample.get("item_id")
        try:
            prompt_text = build_prompt_text(prompt_template, sample["question"])
            infer_result = run_single_vlm_inference(
                sample=sample,
                model_bundle=model_bundle,
                prompt_text=prompt_text,
                generation_kwargs=generation_kwargs,
            )
            parsed = parse_vlm_output(
                raw_output=infer_result["raw_output"],
                output_tags=output_tags,
            )

            raw_record = {
                "item_id": sample["item_id"],
                "pair_id": sample["pair_id"],
                "side": sample["side"],
                "question": sample["question"],
                "image_path": sample["image_path"],
                "gold_answer": sample["gold_answer"],
                "prompt_text": prompt_text,
                "chat_text": infer_result["chat_text"],
                "raw_output": infer_result["raw_output"],
                "generation_seconds": infer_result["generation_seconds"],
            }

            parsed_record = {
                "item_id": sample["item_id"],
                "pair_id": sample["pair_id"],
                "side": sample["side"],
                "question": sample["question"],
                "image_path": sample["image_path"],
                "gold_answer": sample["gold_answer"],
                "raw_output": infer_result["raw_output"],
                "reasoning_text": parsed["reasoning_text"],
                "final_answer_text": parsed["final_answer_text"],
                "parse_status": parsed["parse_status"],
                "generation_seconds": infer_result["generation_seconds"],
            }

            raw_outputs.append(raw_record)
            parsed_outputs.append(parsed_record)

            logger.info(
                "[%d/%d] item_id=%s done | side=%s | parse_status=%s | time=%.4fs",
                idx + 1,
                len(records),
                item_id,
                sample["side"],
                parsed["parse_status"],
                infer_result["generation_seconds"],
            )

        except Exception as e:
            failed_record = {
                "item_id": sample.get("item_id"),
                "pair_id": sample.get("pair_id"),
                "side": sample.get("side"),
                "image_path": sample.get("image_path"),
                "question": sample.get("question"),
                "error": str(e),
                "traceback": traceback.format_exc(),
            }
            failed_samples.append(failed_record)
            logger.error(
                "[%d/%d] item_id=%s failed | error=%s",
                idx + 1,
                len(records),
                item_id,
                str(e),
            )

        if (idx + 1) % save_every == 0 or (idx + 1) == len(records):
            save_jsonl(raw_outputs, raw_output_path)
            save_jsonl(parsed_outputs, parsed_output_path)
            save_jsonl(failed_samples, failed_output_path)
            logger.info("Intermediate save finished at step %d", idx + 1)

    metadata = {
        "experiment_name": experiment_name,
        "dataset_jsonl_path": str(dataset_jsonl_path),
        "model_path": model_bundle.model_path,
        "prompt_name": prompt_config.get("name"),
        "generation_name": generation_config.get("name"),
        "generation_kwargs": generation_kwargs,
        "total_items": len(records),
        "success_items": len(parsed_outputs),
        "failed_items": len(failed_samples),
        "output_files": {
            "raw_outputs": str(raw_output_path),
            "parsed_outputs": str(parsed_output_path),
            "failed_samples": str(failed_output_path),
        },
    }
    save_json(metadata, metadata_path)

    return metadata