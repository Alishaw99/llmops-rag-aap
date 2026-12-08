"""Generate a RAG evaluation dataset from the cleaned session transcripts.

Run `uv run python generate_golden.py` from the repository root after
configuring model credentials in the environment or the repository's `.env`.
The script reads `.txt` files from `clean-transcripts/` and writes
`datasets/golden/golden.json` as a JSON array of evaluation examples.
"""

from pathlib import Path
from deepeval.synthesizer.config import (
    ContextConstructionConfig,
    EvolutionConfig,
    FiltrationConfig,
)
from deepeval.synthesizer.synthesizer import Synthesizer
from deepeval.synthesizer.types import Evolution
from dotenv import load_dotenv


ROOT_PATH = Path(__file__).resolve().parent
DOCS_PATH = ROOT_PATH / "clean-transcripts"
GOLDEN_DIR = ROOT_PATH / "datasets" / "golden"


def get_doc_path(directory_path: Path | str) -> list[str]:
    """Return sorted string paths for top-level `.txt` transcript files.

    Raise NotADirectoryError if the path is missing or is not a directory,
    and FileNotFoundError if the directory contains no matching files.
    """
    directory = Path(directory_path)
    if not directory.is_dir():
        raise NotADirectoryError(f"Transcript directory does not exist or is not a directory: {directory}")

    document_paths = sorted(str(path) for path in directory.glob("*.txt") if path.is_file())
    if not document_paths:
        raise FileNotFoundError(f"No .txt transcripts found in {directory}")
    return document_paths


def main() -> None:
    """Generate and save transcript-grounded evaluation examples with DeepEval."""
    load_dotenv(ROOT_PATH / ".env")
    document_paths = get_doc_path(DOCS_PATH)

    # Score synthetic questions and retry when they fall below the quality threshold.
    filtration_config = FiltrationConfig(
        synthetic_input_quality_threshold=0.6,
        max_quality_retries=2,
        critic_model="gpt-5-mini",
    )
    # Apply two question rewrites, sampling the rewrite types by these weights.
    evolution_config = EvolutionConfig(
        num_evolutions=2,
        evolutions={
            Evolution.MULTICONTEXT: 0.1,
            Evolution.CONCRETIZING: 0.3,
            Evolution.CONSTRAINED: 0.4,
            Evolution.COMPARATIVE: 0.2,
        },
    )
    # Select up to two source contexts per transcript and screen them for quality.
    context_config = ContextConstructionConfig(
        encoding="utf-8",
        critic_model="gpt-5-mini",
        max_contexts_per_document=3,
        context_quality_threshold=0.7,
        max_retries=2,
    )

    synthesizer = Synthesizer(
        model="gpt-5.4-mini",
        filtration_config=filtration_config,
        evolution_config=evolution_config,
    )
    # Generate up to three evaluation examples from each selected context.
    synthesizer.generate_goldens_from_docs(
        document_paths=document_paths,
        max_goldens_per_context=2,
        context_construction_config=context_config,
    )
    synthesizer.save_as(
        file_type="json",
        directory=str(GOLDEN_DIR),
        file_name="golden",
    )


if __name__ == "__main__":
    main()
