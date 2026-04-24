from pathlib import Path
from typing import Any
import re

from src.common.paths import PROJECT_ROOT, resolve_to_abs


def load_judge_template(judge_config: dict) -> str:
    template_path = judge_config["template_path"]
    template_path = resolve_to_abs(template_path, PROJECT_ROOT)

    with Path(template_path).open("r", encoding="utf-8") as f:
        return f.read()


def safe_format_template(template: str, fields: dict[str, Any]) -> str:
    """
    安全替换 prompt 模板中的占位符。

    不使用 Python str.format()，因为 judge prompt 中包含 JSON 示例：
    {
      "key": "value"
    }

    如果直接使用 template.format(**fields)，JSON 的大括号会被误认为是 format 占位符，
    从而导致 KeyError，例如 KeyError: '\\n  "normalized_final_answer"'。

    这里采用显式替换，只替换 fields 中出现的 {key}。
    """

    formatted = template

    for key, value in fields.items():
        if value is None:
            value = ""
        else:
            value = str(value)

        placeholder = "{" + key + "}"
        formatted = formatted.replace(placeholder, value)

    return formatted


def find_unreplaced_placeholders(text: str) -> list[str]:
    """
    可选检查函数：找出仍然残留的简单占位符。
    注意：这个函数只用于 debug，不用于主流程。
    """
    pattern = r"\{[a-zA-Z_][a-zA-Z0-9_]*\}"
    return re.findall(pattern, text)