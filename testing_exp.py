
from pathlib import Path
from src.config.parameter_config import params_config
from dotenv import load_dotenv
from langfuse import get_client
import json

# load the api keys
load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent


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
    if not dir_path.is_dir():
        raise ValueError("Provided path is not a directory")

    filenames = []

    files = dir_path.glob(pattern)

    for file in files:
        filenames.append(file.stem)

    return max(filenames)


def get_metrics_from_results(results_json) -> dict:
    metrics = {}

    with open(results_json, encoding="utf-8-sig") as file:
        metrics_results = json.load(file)["metricsScores"]

    for result in metrics_results:
        metric_name = (
            result["metric"].removesuffix("[GEval]").strip()
            if "[GEval]" in result["metric"]
            else result["metric"].strip()
        )

        scores = result["scores"]

        avg_scores = round((sum(scores) / len(scores)), 2)

        metrics[metric_name] = avg_scores

    return metrics


if __name__ == "__main__":
    label = params_config.rag_app.prompt_label
    prompt = get_client().get_prompt(
        name="rag_app_system_prompt", type="text", label=label
    )
    print(f"Langfuse rag_app_system_prompt ({label}, version {prompt.version})")
    print(prompt.prompt)

    result_dir = ROOT_DIR / "reports" / params_config.evaluation.display_config.results_dir
    filename = result_dir / f"{get_latest_results(result_dir, '*.json')}.json"
    print("\nSaved evaluation results:", filename)
    print(get_metrics_from_results(filename))
