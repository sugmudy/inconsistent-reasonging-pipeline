from pathlib import Path

from src.common.paths import PROJECT_ROOT, resolve_to_abs


def load_prompt_template(prompt_config: dict) -> tuple[str, dict]:
    template_path = prompt_config["template_path"]
    template_path = resolve_to_abs(template_path, PROJECT_ROOT)

    with Path(template_path).open("r", encoding="utf-8") as f:
        template = f.read()

    output_tags = prompt_config.get("output_tags", {})
    return template, output_tags


def build_prompt_text(template: str, question: str) -> str:
    question = str(question).strip()
    return template.format(question=question)