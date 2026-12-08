from time import sleep

from deepeval.dataset.dataset import EvaluationDataset
from deepeval.test_case.llm_test_case import LLMTestCase
from dotenv import load_dotenv
from pathlib import Path
from rag_workflow import graph


# load the api keys
load_dotenv()

# create paths

ROOT_DIR = Path(__file__).resolve().parent
DATASETS_DIR = ROOT_DIR / "datasets"

GOLDENS_PATH = DATASETS_DIR / "golden" / "golden.json"
EVALUATION_DATA_DIR = DATASETS_DIR / "eval_datasets"
# create dir

EVALUATION_DATA_DIR.mkdir(parents=True, exist_ok=True)

dataset = EvaluationDataset()
# add goldens to dataset
dataset.add_goldens_from_json_file(
    file_path=str(GOLDENS_PATH)
)

# Run the RAG workflow for each golden.
for golden in dataset.goldens:
    final_state = graph.invoke({"query": golden.input})
    sleep(3)
    test_case = LLMTestCase(
        input=golden.input,
        actual_output=final_state["response"],
        expected_output=golden.expected_output,
        retrieval_context=[doc.page_content for doc in final_state.get("retrieved_docs", [])],
    )
    dataset.add_test_case(test_case)

# Save the goldens and completed test cases together.
dataset.save_as(
    file_type="json",
    directory=str(EVALUATION_DATA_DIR),
    file_name="evaluation_dataset",
    include_test_cases=True,
)
