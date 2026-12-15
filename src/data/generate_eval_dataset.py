"""Build DeepEval test cases with uv run python -m src.data.generate_eval_dataset."""

import logging
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from deepeval.dataset import EvaluationDataset
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.paths import DATASET_PATH, PROJECT_ROOT, golden_input_path

logger = logging.getLogger(__name__)


def generate_eval_dataset() -> None:
    """Run the RAG graph once per golden and save the completed dataset."""
    load_dotenv(PROJECT_ROOT / ".env")
    from src.app.rag_workflow import graph

    source = golden_input_path()
    golden_dataset = EvaluationDataset()
    golden_dataset.add_goldens_from_json_file(file_path=str(source))
    goldens = golden_dataset.goldens
    if not goldens:
        raise ValueError(f"No goldens found in {source}")

    # Validate every row before making any model calls.
    for row, golden in enumerate(goldens, 1):
        if not (golden.input or "").strip() or not (golden.expected_output or "").strip():
            raise ValueError(f"Missing input or expected output in {source}, row {row}")

    dataset = EvaluationDataset()
    for row, golden in enumerate(goldens, 1):
        state = graph.invoke({"query": golden.input})
        if not (state.get("response") or "").strip() or state.get("retrieved_docs") is None:
            raise ValueError(f"Incomplete RAG result for golden {row}")

        # Keep the reference evidence separate from the app's retrieved passages.
        dataset.add_test_case(
            LLMTestCase(
                input=golden.input,
                actual_output=state["response"],
                expected_output=golden.expected_output,
                context=golden.context,
                retrieval_context=[doc.page_content for doc in state["retrieved_docs"]],
            )
        )
        logger.info("Added test case %d of %d", row, len(goldens))

    # Replace the previous dataset only after DeepEval finishes writing.
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DATASET_PATH.parent) as directory:
        dataset.save_as(
            file_type="json",
            directory=directory,
            file_name=DATASET_PATH.stem,
            include_test_cases=True,
        )
        (Path(directory) / DATASET_PATH.name).replace(DATASET_PATH)
    logger.info("Saved %d test cases to %s", len(goldens), DATASET_PATH)


# Keep the longer function name available to existing callers.
generate_evaluation_dataset = generate_eval_dataset

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    generate_eval_dataset()
