from typing import Any

from src.judge.judge_defaults import (
    default_answer_extract_result,
    default_correctness_result,
    default_inconsistency_result,
    default_subtype_result,
    default_support_result,
)
from src.judge.judge_prompt_builder import safe_format_template
from src.judge.parse_judge_output import parse_judge_json_output
from src.judge.qwen3_generate import run_qwen3_judge_generation


def run_answer_extract_task(
    sample: dict[str, Any],
    template: str,
    model_bundle,
    generation_kwargs: dict,
) -> dict[str, Any]:
    fields = {
        "question": sample.get("question", ""),
        "raw_output": sample.get("raw_output", ""),
        "final_answer_text": sample.get("final_answer_text", ""),
    }
    prompt = safe_format_template(template, fields)
    gen_result = run_qwen3_judge_generation(prompt, model_bundle, generation_kwargs)
    parsed = parse_judge_json_output(
        gen_result["raw_judge_output"],
        default_answer_extract_result(),
    )
    parsed["_judge_seconds"] = gen_result["judge_seconds"]
    return parsed


def run_correctness_task(
    sample: dict[str, Any],
    normalized_final_answer: str,
    template: str,
    model_bundle,
    generation_kwargs: dict,
) -> dict[str, Any]:
    fields = {
        "question": sample.get("question", ""),
        "gold_answer": sample.get("gold_answer", ""),
        "normalized_final_answer": normalized_final_answer,
    }
    prompt = safe_format_template(template, fields)
    gen_result = run_qwen3_judge_generation(prompt, model_bundle, generation_kwargs)
    parsed = parse_judge_json_output(
        gen_result["raw_judge_output"],
        default_correctness_result(),
    )
    parsed["_judge_seconds"] = gen_result["judge_seconds"]
    return parsed


def run_support_task(
    sample: dict[str, Any],
    normalized_final_answer: str,
    template: str,
    model_bundle,
    generation_kwargs: dict,
) -> dict[str, Any]:
    fields = {
        "question": sample.get("question", ""),
        "reasoning_text": sample.get("reasoning_text", ""),
        "normalized_final_answer": normalized_final_answer,
    }
    prompt = safe_format_template(template, fields)
    gen_result = run_qwen3_judge_generation(prompt, model_bundle, generation_kwargs)
    parsed = parse_judge_json_output(
        gen_result["raw_judge_output"],
        default_support_result(),
    )
    parsed["_judge_seconds"] = gen_result["judge_seconds"]
    return parsed


def run_inconsistency_task(
    sample: dict[str, Any],
    normalized_final_answer: str,
    template: str,
    model_bundle,
    generation_kwargs: dict,
) -> dict[str, Any]:
    fields = {
        "question": sample.get("question", ""),
        "reasoning_text": sample.get("reasoning_text", ""),
        "normalized_final_answer": normalized_final_answer,
    }
    prompt = safe_format_template(template, fields)
    gen_result = run_qwen3_judge_generation(prompt, model_bundle, generation_kwargs)
    parsed = parse_judge_json_output(
        gen_result["raw_judge_output"],
        default_inconsistency_result(),
    )
    parsed["_judge_seconds"] = gen_result["judge_seconds"]
    return parsed


def run_subtype_task(
    sample: dict[str, Any],
    normalized_final_answer: str,
    inconsistency_label: str,
    inconsistency_evidence: str,
    template: str,
    model_bundle,
    generation_kwargs: dict,
) -> dict[str, Any]:
    fields = {
        "question": sample.get("question", ""),
        "reasoning_text": sample.get("reasoning_text", ""),
        "normalized_final_answer": normalized_final_answer,
        "inconsistency_label": inconsistency_label,
        "inconsistency_evidence": inconsistency_evidence,
    }
    prompt = safe_format_template(template, fields)
    gen_result = run_qwen3_judge_generation(prompt, model_bundle, generation_kwargs)
    parsed = parse_judge_json_output(
        gen_result["raw_judge_output"],
        default_subtype_result(),
    )
    parsed["_judge_seconds"] = gen_result["judge_seconds"]
    return parsed