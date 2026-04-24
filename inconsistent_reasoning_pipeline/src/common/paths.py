"""
作用：统一项目根目录、数据目录、输出目录。
你后面所有路径都不要再手写硬编码，统一从这里拿。
"""
from pathlib import Path
from typing import Union

PathLike = Union[str, Path]

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIGS_DIR = PROJECT_ROOT / "configs"
PROMPTS_DIR = PROJECT_ROOT / "prompts"

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLED_DATA_DIR = DATA_DIR / "sampled"
CACHE_DATA_DIR = DATA_DIR / "cache"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PREPARED_OUTPUTS_DIR = OUTPUTS_DIR / "prepared"
INFERENCE_OUTPUTS_DIR = OUTPUTS_DIR / "inference"
JUDGE_OUTPUTS_DIR = OUTPUTS_DIR / "judge"

LOGS_DIR = PROJECT_ROOT / "logs"
PREPARE_LOGS_DIR = LOGS_DIR / "prepare_data"
INFERENCE_LOGS_DIR = LOGS_DIR / "inference"
JUDGE_LOGS_DIR = LOGS_DIR / "judge"


def ensure_dir(path: PathLike) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_standard_dirs() -> None:
    for p in [
        CONFIGS_DIR,
        PROMPTS_DIR,
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        SAMPLED_DATA_DIR,
        CACHE_DATA_DIR,
        OUTPUTS_DIR,
        PREPARED_OUTPUTS_DIR,
        INFERENCE_OUTPUTS_DIR,
        JUDGE_OUTPUTS_DIR,
        LOGS_DIR,
        PREPARE_LOGS_DIR,
        INFERENCE_LOGS_DIR,
        JUDGE_LOGS_DIR,
    ]:
        ensure_dir(p)


def resolve_to_abs(path_value: PathLike, base_dir: PathLike | None = None) -> Path:
    """
    把路径统一转成绝对路径。
    如果 path_value 本身已经是绝对路径，就直接返回。
    如果是相对路径，则相对于 base_dir 解析。
    """
    p = Path(path_value)
    if p.is_absolute():
        return p.resolve()

    if base_dir is None:
        return p.resolve()

    return (Path(base_dir) / p).resolve()