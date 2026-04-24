import traceback
from pathlib import Path
from typing import Any

from src.common.config_loader import load_yaml_config
from src.common.json_utils import load_jsonl, save_json, save_jsonl
from src.common.logger import get_logger
from src.common.paths import PROJECT_ROOT, ensure_dir, resolve_to_abs
from src.judge.judge_prompt_builder import load_judge_template
from src.judge.judge_tasks import (
    run_answer_extract_task,
    run_correctness_task,
    run_inconsistency_task,
    run_subtype_task,
    run_support_task,
)
from src.judge.load_qwen3 import load_qwen3_from_config
from src.judge.qwen3_generate import build_qwen3_generation_kwargs


def _load_all_judge_templates(judge_config_paths: dict[str, str]) -> dict[str, str]:
    templates = {}

    for task_name, config_path in judge_config_paths.items():
        abs_path = resolve_to_abs(config_path, PROJECT_ROOT)
        cfg = load_yaml_config(abs_path)
        templates[task_name] = load_judge_template(cfg)

    return templates


def run_judge_pipeline(
    experiment_name: str,
    input_parsed_outputs: str | Path,
    model_config: dict,
    judge_config_paths: dict[str, str],
    output_dir: str | Path,
    log_file: str | Path,
    limit_items: int | None = None,
    save_every: int = 5,
) -> dict[str, Any]:
    logger = get_logger(f"judge_pipeline.{experiment_name}", log_file=log_file)
    output_dir = ensure_dir(output_dir)

    input_parsed_outputs = Path(input_parsed_outputs)
    logger.info("Loading parsed VLM outputs from %s", input_parsed_outputs)

    samples = load_jsonl(input_parsed_outputs)
    if limit_items is not None:
        samples = samples[:limit_items]

    logger.info("Loaded samples: %d", len(samples))

    logger.info("Loading Qwen3 judge model...")
    model_bundle = load_qwen3_from_config(model_config)
    generation_kwargs = build_qwen3_generation_kwargs(model_config, model_bundle.tokenizer)
    logger.info("Qwen3 loaded from %s", model_bundle.model_path)
    logger.info("Judge generation kwargs: %s", generation_kwargs)

    logger.info("Loading judge templates...")
    templates = _load_all_judge_templates(judge_config_paths)

    answer_extract_records = []
    correctness_records = []
    support_records = []
    inconsistency_records = []
    subtype_records = []
    merged_records = []
    failed_records = []

    answer_extract_path = output_dir / "answer_extract.jsonl"
    correctness_path = output_dir / "correctness.jsonl"
    support_path = output_dir / "support.jsonl"
    inconsistency_path = output_dir / "inconsistency.jsonl"
    subtype_path = output_dir / "subtype.jsonl"
    merged_path = output_dir / "merged_judgements.jsonl"
    failed_path = output_dir / "failed_judgements.jsonl"
    metadata_path = output_dir / "metadata.json"

    for idx, sample in enumerate(samples):
        item_id = sample.get("item_id")

        try:
            base_info = {
                "item_id": sample.get("item_id"),
                "pair_id": sample.get("pair_id"),
                "side": sample.get("side"),
                "question": sample.get("question"),
                "image_path": sample.get("image_path"),
                "gold_answer": sample.get("gold_answer"),
                "parse_status": sample.get("parse_status"),
            }

            # J1: answer extraction
            answer_result = run_answer_extract_task(
                sample=sample,
                template=templates["answer_extract"],
                model_bundle=model_bundle,
                generation_kwargs=generation_kwargs,
            )
            normalized_answer = answer_result.get("normalized_final_answer", "")

            answer_record = {
                **base_info,
                **answer_result,
            }
            answer_extract_records.append(answer_record)

            # J2: correctness
            correctness_result = run_correctness_task(
                sample=sample,
                normalized_final_answer=normalized_answer,
                template=templates["correctness"],
                model_bundle=model_bundle,
                generation_kwargs=generation_kwargs,
            )
            correctness_record = {
                **base_info,
                "normalized_final_answer": normalized_answer,
                **correctness_result,
            }
            correctness_records.append(correctness_record)

            # J3: reasoning-answer support
            support_result = run_support_task(
                sample=sample,
                normalized_final_answer=normalized_answer,
                template=templates["support"],
                model_bundle=model_bundle,
                generation_kwargs=generation_kwargs,
            )
            support_record = {
                **base_info,
                "normalized_final_answer": normalized_answer,
                **support_result,
            }
            support_records.append(support_record)

            # J4: inconsistency detection
            inconsistency_result = run_inconsistency_task(
                sample=sample,
                normalized_final_answer=normalized_answer,
                template=templates["inconsistency"],
                model_bundle=model_bundle,
                generation_kwargs=generation_kwargs,
            )
            inconsistency_label = inconsistency_result.get("inconsistency_label", "unclear")
            inconsistency_evidence = inconsistency_result.get("evidence", "")

            inconsistency_record = {
                **base_info,
                "normalized_final_answer": normalized_answer,
                **inconsistency_result,
            }
            inconsistency_records.append(inconsistency_record)

            # J5: subtype
            subtype_result = run_subtype_task(
                sample=sample,
                normalized_final_answer=normalized_answer,
                inconsistency_label=inconsistency_label,
                inconsistency_evidence=inconsistency_evidence,
                template=templates["subtype"],
                model_bundle=model_bundle,
                generation_kwargs=generation_kwargs,
            )

            subtype_record = {
                **base_info,
                "normalized_final_answer": normalized_answer,
                "inconsistency_label": inconsistency_label,
                **subtype_result,
            }
            subtype_records.append(subtype_record)

            merged_record = {
                **base_info,
                "raw_output": sample.get("raw_output"),
                "reasoning_text": sample.get("reasoning_text"),
                "parser_final_answer_text": sample.get("final_answer_text"),
                "normalized_final_answer": normalized_answer,

                "answer_extract_confidence": answer_result.get("confidence"),
                "answer_extract_reason": answer_result.get("reason"),
                "answer_extract_parse_status": answer_result.get("_judge_parse_status"),

                "correctness_label": correctness_result.get("correctness_label"),
                "correctness_reason": correctness_result.get("reason"),
                "correctness_parse_status": correctness_result.get("_judge_parse_status"),

                "support_label": support_result.get("support_label"),
                "support_reason": support_result.get("reason"),
                "support_parse_status": support_result.get("_judge_parse_status"),

                "inconsistency_label": inconsistency_result.get("inconsistency_label"),
                "inconsistency_reason": inconsistency_result.get("reason"),
                "inconsistency_evidence": inconsistency_result.get("evidence"),
                "inconsistency_parse_status": inconsistency_result.get("_judge_parse_status"),

                "inconsistency_subtype": subtype_result.get("inconsistency_subtype"),
                "subtype_reason": subtype_result.get("reason"),
                "subtype_parse_status": subtype_result.get("_judge_parse_status"),
            }
            merged_records.append(merged_record)

            logger.info(
                "[%d/%d] item_id=%s done | correctness=%s | support=%s | inconsistency=%s | subtype=%s",
                idx + 1,
                len(samples),
                item_id,
                correctness_result.get("correctness_label"),
                support_result.get("support_label"),
                inconsistency_result.get("inconsistency_label"),
                subtype_result.get("inconsistency_subtype"),
            )

        except Exception as e:
            failed_record = {
                "item_id": sample.get("item_id"),
                "pair_id": sample.get("pair_id"),
                "side": sample.get("side"),
                "error": str(e),
                "traceback": traceback.format_exc(),
            }
            failed_records.append(failed_record)
            logger.error(
                "[%d/%d] item_id=%s failed | error=%s",
                idx + 1,
                len(samples),
                item_id,
                str(e),
            )

        if (idx + 1) % save_every == 0 or (idx + 1) == len(samples):
            save_jsonl(answer_extract_records, answer_extract_path)
            save_jsonl(correctness_records, correctness_path)
            save_jsonl(support_records, support_path)
            save_jsonl(inconsistency_records, inconsistency_path)
            save_jsonl(subtype_records, subtype_path)
            save_jsonl(merged_records, merged_path)
            save_jsonl(failed_records, failed_path)
            logger.info("Intermediate judge save finished at step %d", idx + 1)

    metadata = {
        "experiment_name": experiment_name,
        "input_parsed_outputs": str(input_parsed_outputs),
        "judge_model_path": model_bundle.model_path,
        "total_items": len(samples),
        "success_items": len(merged_records),
        "failed_items": len(failed_records),
        "output_files": {
            "answer_extract": str(answer_extract_path),
            "correctness": str(correctness_path),
            "support": str(support_path),
            "inconsistency": str(inconsistency_path),
            "subtype": str(subtype_path),
            "merged_judgements": str(merged_path),
            "failed_judgements": str(failed_path),
        },
    }

    save_json(metadata, metadata_path)

    return metadata