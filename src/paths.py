"""Repository paths shared by transcript processing, retrieval and evaluation."""

from pathlib import Path
from src.config.config import params_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_PATH = PROJECT_ROOT / "saved-embeddings"
GOLDEN_PATH = DATA_DIR / "golden" / f"{params_config.golden_dataset.golden_dataset_filename}.json"
DATASET_PATH = DATA_DIR / "evaluation" / "eval_dataset" / f"{params_config.evaluation_dataset.evaluation_dataset_filename}.json"
REPORTS_DIR = PROJECT_ROOT / "reports"
if params_config.evaluation.mode == "development":
    DATASET_PATH = DATASET_PATH.parent / "development" / DATASET_PATH.name
    REPORTS_DIR = REPORTS_DIR / "development"


def golden_input_path() -> Path:
    """Use the existing dataset until the first new generation succeeds."""
    for path in (GOLDEN_PATH, GOLDEN_PATH.with_name("golden.json")):
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"No goldens in {GOLDEN_PATH.parent}. Run uv run python -m src.data.generate_golden"
    )
