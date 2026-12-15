"""Repository paths shared by transcript processing, retrieval and evaluation."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_PATH = PROJECT_ROOT / "saved-embeddings"
GOLDEN_PATH = DATA_DIR / "golden" / "golden_dataset_final.json"
DATASET_PATH = DATA_DIR / "eval_datasets" / "evaluation_dataset.json"
REPORTS_DIR = PROJECT_ROOT / "reports"


def golden_input_path() -> Path:
    """Use the existing dataset until the first new generation succeeds."""
    for path in (GOLDEN_PATH, GOLDEN_PATH.with_name("golden.json")):
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"No goldens in {GOLDEN_PATH.parent}. Run uv run python -m src.data.generate_golden"
    )
