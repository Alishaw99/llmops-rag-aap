from deepeval.dataset.dataset import EvaluationDataset
from deepeval.test_case.llm_test_case import LLMTestCase
from dotenv import load_dotenv
from logging import getLogger, StreamHandler, Formatter, INFO
from random import Random
from src.config.config import params_config
from src.paths import DATASET_PATH, GOLDEN_PATH

# load the api keys
load_dotenv()

def select_goldens(goldens, settings):
    """Take one question per source per round, with reproducible ordering."""
    if len(goldens) <= settings.sample_size:
        return goldens
    rng = Random(settings.random_seed)
    groups = {}
    for golden in goldens:
        groups.setdefault(golden.source_file, []).append(golden)
    for group in groups.values():
        rng.shuffle(group)
    selected = []
    while len(selected) < settings.sample_size:
        remaining = [group for group in groups.values() if group]
        rng.shuffle(remaining)
        for group in remaining[:settings.sample_size - len(selected)]:
            selected.append(group.pop())
    return selected


def generate_evaluation_dataset():

    # create the logger
    logger = getLogger(name="Dataset Logger")
    # add stream handler
    handler = StreamHandler()
    logger.addHandler(handler)
    logger.setLevel(INFO)
    # add formatter
    formatter = Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    handler.setFormatter(fmt=formatter)

    if not GOLDEN_PATH.is_file():
        raise FileNotFoundError(f"Missing {GOLDEN_PATH}. Run uv run python -m src.data.generate_golden")
    EVALUATION_DATA_DIR = DATASET_PATH.parent

    # create dir
    EVALUATION_DATA_DIR.mkdir(exist_ok=True, parents=True)

    # dataset to read goldens from
    golden_dataset = EvaluationDataset()
    golden_dataset.add_goldens_from_json_file(file_path=str(GOLDEN_PATH))
    if not golden_dataset.goldens or any(
        not (g.input or "").strip() or not (g.expected_output or "").strip()
        for g in golden_dataset.goldens
    ):
        raise ValueError(f"Empty or incomplete goldens in {GOLDEN_PATH}")

    # dataset to hold produced test cases
    eval_dataset = EvaluationDataset()

    selected = select_goldens(golden_dataset.goldens, params_config.evaluation)
    logger.info("Generating answers for %d of %d questions", len(selected), len(golden_dataset.goldens))
    from src.app.rag_workflow import graph

    for count, golden in enumerate(selected, 1):
        final_state = graph.invoke({"query": golden.input})
        test_case = LLMTestCase(
            input=golden.input,
            actual_output=final_state.get("response"),
            expected_output=golden.expected_output,
            retrieval_context=[doc.page_content for doc in final_state.get("retrieved_docs")]
        )
        eval_dataset.add_test_case(test_case=test_case)
        logger.log(level=INFO, msg=f"Added test case no. {count}")

    eval_dataset.save_as(
        file_type="json",
        directory=EVALUATION_DATA_DIR,
        file_name=DATASET_PATH.stem,
        include_test_cases=True
    )


if __name__ == "__main__":
    generate_evaluation_dataset()
