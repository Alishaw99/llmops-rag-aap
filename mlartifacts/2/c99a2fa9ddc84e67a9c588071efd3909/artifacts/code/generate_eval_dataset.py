"""Generate DeepEval cases from the configured golden questions."""
import logging
from tempfile import TemporaryDirectory
from pathlib import Path

from deepeval.dataset import EvaluationDataset
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv

from src.paths import DATASET_PATH, PROJECT_ROOT, golden_input_path

logger = logging.getLogger(__name__)


def generate_eval_dataset():
    load_dotenv(PROJECT_ROOT / ".env")
    source = golden_input_path()
    dataset = EvaluationDataset()
    dataset.add_goldens_from_json_file(file_path=str(source))
    if not dataset.goldens:
        raise ValueError(f"No golden questions in {source}")
    for row, golden in enumerate(dataset.goldens, 1):
        if not (golden.input or "").strip() or not (golden.expected_output or "").strip():
            raise ValueError(f"Missing question or expected answer in {source}, row {row}")

    # Import only after validation because the workflow connects to Langfuse.
    from src.app.rag_workflow import graph

    output = EvaluationDataset()
    for row, golden in enumerate(dataset.goldens, 1):
        state = graph.invoke({"query": golden.input})
        if not (state.get("response") or "").strip() or state.get("retrieved_docs") is None:
            raise ValueError(f"Incomplete RAG result for question {row}")
        output.add_test_case(
            LLMTestCase(
                input=golden.input,
                actual_output=state["response"],
                expected_output=golden.expected_output,
                context=golden.context,
                retrieval_context=[doc.page_content for doc in state["retrieved_docs"]],
            )
        )
        logger.info("Added test case %d of %d", row, len(dataset.goldens))

    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DATASET_PATH.parent) as directory:
        output.save_as(
            file_type="json",
            directory=directory,
            file_name=DATASET_PATH.stem,
            include_test_cases=True,
        )
        (Path(directory) / DATASET_PATH.name).replace(DATASET_PATH)
    logger.info("Saved evaluation dataset to %s", DATASET_PATH)


generate_evaluation_dataset = generate_eval_dataset

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(message)s")
    generate_eval_dataset()
