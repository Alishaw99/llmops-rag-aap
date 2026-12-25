import sys
import os
import hashlib
from argparse import ArgumentParser
from pathlib import Path

# Direct script execution puts src/experiments on the import path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.generate_evaluation_dataset import generate_evaluation_dataset
from src.evals.application_evals.evaluate_rag_app import evaluate_app
from src.config.parameter_config import params_config
from dotenv import load_dotenv
from langfuse import get_client
from typing import Literal
import json
import mlflow
import logging
from logging import INFO
import dagshub
from src.paths import DATASET_PATH, GOLDEN_PATH, REPORTS_DIR
from src.utils.mlflow_utils import log_run_info, demote_stale_challengers

# load the api keys
load_dotenv()

ROOT_DIR = Path(__file__).parent.parent.parent


def flatten_params(params_dict: dict) -> dict:
    config_dict = {}
    
    for key, value in params_dict.items():
        if isinstance(value, dict):
            config_dict.update(flatten_params(value))
        else:
            if key in config_dict:
                raise ValueError(f"Duplicate key found: {key}")
            config_dict[key] = value
    
    return config_dict


def get_latest_results(dir_path: Path | str, pattern: str):
    if isinstance(dir_path, str):
        dir_path = Path(dir_path)
    
    if not dir_path.is_dir():
        raise ValueError("Provided path is not a directory")

    filenames = []
    
    files = dir_path.glob(pattern)
    for file in files:
        filenames.append(file.stem)
        
    return max(filenames)


def get_metrics_from_results(results_json_path: Path | str) -> dict:
    metrics = {}
    
    with open(results_json_path, "r") as file:
        metrics_results = json.load(file)["metricsScores"]
        
    for result in metrics_results:
        metric_name = result["metric"].removesuffix("[GEval]") if "[GEval]" in result["metric"] else result["metric"].strip()
        scores = result["scores"]
        avg_scores = round((sum(scores) / len(scores)), 2)
        
        metrics[metric_name] = avg_scores
    
    return metrics



def import_system_prompt(label: str="staging") -> str:
    langfuse = get_client()
    sys_prompt = langfuse.get_prompt(
        name="rag_app_system_prompt",
        type="text",
        label=label
    )
    
    return sys_prompt.prompt



def get_artifact_name(artifact_type: Literal["eval_dataset", "golden_dataset"], save_artifact_dir: str) -> tuple[str, str]:
    path = DATASET_PATH if artifact_type == "eval_dataset" else GOLDEN_PATH
    return path, save_artifact_dir


def return_code_files():
    CODE_PATHS = ROOT_DIR / "src"
    
    app_code_path = CODE_PATHS / "app" /"rag_workflow.py"
    clients_code_path = CODE_PATHS / "app" / "clients.py"
    vector_store_code_path = CODE_PATHS / "app" / "vector_store.py"
    eval_data_path = CODE_PATHS / "data" / "generate_evaluation_dataset.py"
    evaluation_path = CODE_PATHS / "evals" / "application_evals" / "evaluate_rag_app.py"
    golden_dataset_path = CODE_PATHS / "data" / "generate_golden.py"

    code_files = [app_code_path, clients_code_path, vector_store_code_path, eval_data_path, evaluation_path, golden_dataset_path]
    
    return [file.as_posix() for file in code_files]


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--baseline", action="store_true",
                        help="Repeat full evaluation without changing the challenger or champion")
    baseline = parser.parse_args().baseline
    if baseline and params_config.evaluation.mode != "full":
        parser.error("Baseline repeats require RAG_EVALUATION_MODE=full")
    # initialize dagshub and mlflow
    dagshub.init(repo_owner='tariqham', repo_name='llmops-rag-aap', mlflow=True)

    # set the tracking server
    mlflow.set_tracking_uri("https://dagshub.com/tariqham/llmops-rag-aap.mlflow")

    # set the experiment name
    mlflow.set_experiment("rag-app")
    
    # do the logging
    logger = logging.getLogger(name="MLflow logger")
    # add stream handler
    handler = logging.StreamHandler()
    logger.addHandler(handler)
    logger.setLevel(INFO)
    # add formatter
    formatter = logging.Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    handler.setFormatter(fmt=formatter)

    full_run = params_config.evaluation.mode == "full"
    with mlflow.start_run() as run:
    
        # get all the params
        all_params = params_config.model_dump()
        params_dict = flatten_params(all_params)
        
        # log params on mlflow
        mlflow.log_params(params_dict)
        logger.info("Parameters Logged")
        
        # generate evaluation data
        generate_evaluation_dataset()
        logger.info("evaluation dataset created")
        
        display = params_config.evaluation.display_config
        RESULT_DIR = REPORTS_DIR / display.results_dir
        REPORT_DIR = REPORTS_DIR / display.report_dir
        existing_results = set(RESULT_DIR.glob("*.json"))
        existing_reports = set(REPORT_DIR.glob("*.md"))
        evaluate_app()
        logger.info("evaluation complete")
        # Never promote a stale report from a previous run or checkout.
        new_results = set(RESULT_DIR.glob("*.json")) - existing_results
        new_reports = set(REPORT_DIR.glob("*.md")) - existing_reports
        if len(new_results) != 1 or len(new_reports) != 1:
            raise RuntimeError("Expected one new JSON result and one new Markdown report")
        results_file = new_results.pop().as_posix()
        report_file = new_reports.pop().as_posix()
        
        # log the evaluation results
        mlflow.log_artifact(results_file, "results")
        mlflow.log_artifact(report_file, "reports")
        logger.info("Results and Report logged")
        
        # log the metrics
        metrics = get_metrics_from_results(results_file)
        if full_run and len(metrics) != 7:
            raise RuntimeError("Full evaluation must produce all seven metrics")
        mlflow.log_metrics(metrics)
        logger.info("Metrics Logged")
        
        # log the system prompt
        system_prompt = import_system_prompt(params_config.rag_app.prompt_label)
        mlflow.log_text(system_prompt,
                        artifact_file="system_prompt.txt")
        logger.info("System prompt logged")
        
        
        # log the datasets
        eval_dataset_artifact = get_artifact_name(artifact_type="eval_dataset",
                                            save_artifact_dir="eval_dataset")
        golden_dataset_artifact = get_artifact_name(artifact_type="golden_dataset",
                                                save_artifact_dir="golden_dataset")
        mlflow.log_artifact(eval_dataset_artifact[0], eval_dataset_artifact[1])
        mlflow.log_artifact(golden_dataset_artifact[0], golden_dataset_artifact[1])
        logger.info("logged evaluation and golden datasets")
        
        # log the code files
        code_files = return_code_files()
        
        for code_file in code_files:
            mlflow.log_artifact(code_file, "code")
        logger.info("code files logged")
    
        if baseline:
            rows = json.loads(DATASET_PATH.read_bytes())
            pairs = [(row["input"], row["expected_output"]) for row in rows]
            digest = hashlib.sha256(json.dumps(pairs, ensure_ascii=False).encode()).hexdigest()
            mlflow.set_tags({"stage": "baseline", "phase": "noise_threshold",
                             "benchmark_sha256": digest})
        elif full_run:
            demote_stale_challengers(run.info.experiment_id)
            mlflow.set_tag("stage", "challenger")
        else:
            mlflow.set_tag("stage", "development")

    if full_run:
        log_run_info(run.info.run_id, run.info.run_name)
        if not baseline and os.getenv("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
                print(f"challenger={run.info.run_id}", file=output)
