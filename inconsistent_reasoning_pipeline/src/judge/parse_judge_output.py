import json
import re
from typing import Any


def _remove_markdown_fence(text: str) -> str:
    text = text.strip()

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text.strip(), flags=re.IGNORECASE).strip()
        text = re.sub(r"```$", "", text.strip()).strip()

    return text


def _extract_first_json_object(text: str) -> str | None:
    """
    从模型输出中尽量提取第一个 JSON object。
    这里不用复杂 parser，先做一个大括号范围提取。
    """
    text = _remove_markdown_fence(text)

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end <= start:
        return None

    return text[start:end + 1]


def parse_judge_json_output(raw_output: str, default_result: dict[str, Any]) -> dict[str, Any]:
    json_text = _extract_first_json_object(raw_output)

    if json_text is None:
        result = dict(default_result)
        result["_judge_parse_status"] = "failed_no_json_object"
        result["_raw_judge_output"] = raw_output
        return result

    try:
        parsed = json.loads(json_text)
        if not isinstance(parsed, dict):
            result = dict(default_result)
            result["_judge_parse_status"] = "failed_json_not_dict"
            result["_raw_judge_output"] = raw_output
            return result

        result = dict(default_result)
        result.update(parsed)
        result["_judge_parse_status"] = "ok"
        result["_raw_judge_output"] = raw_output
        return result

    except Exception as e:
        result = dict(default_result)
        result["_judge_parse_status"] = f"failed_json_decode: {str(e)}"
        result["_raw_judge_output"] = raw_output
        return result