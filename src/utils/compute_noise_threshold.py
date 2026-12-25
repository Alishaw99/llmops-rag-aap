"""Calculate sample standard deviations from explicitly selected baseline runs."""
import argparse
import json
import math
from pathlib import Path
from statistics import stdev

THRESH_PATH = Path(__file__).resolve().parents[2] / "thresholds.json"


def calculate_noise_threshold(metrics: list[dict[str, float]]) -> dict[str, float]:
    if len(metrics) < 2:
        raise ValueError("At least two independent measurements are required")
    keys = metrics[0].keys()
    if not keys or any(row.keys() != keys for row in metrics):
        raise ValueError("Metric names differ across baseline runs")
    if not all(math.isfinite(value) for row in metrics for value in row.values()):
        raise ValueError("Non-finite baseline score")
    return {key: stdev(row[key] for row in metrics) for key in keys}


def main():
    import dagshub
    import mlflow

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", nargs="+")
    parser.add_argument("--save", action="store_true", help="Update the repository noise thresholds")
    args = parser.parse_args()
    if len(set(args.run_ids)) != len(args.run_ids):
        parser.error("Use distinct baseline run IDs")
    dagshub.init(repo_owner="tariqham", repo_name="llmops-rag-aap", mlflow=True)
    mlflow.set_tracking_uri("https://dagshub.com/tariqham/llmops-rag-aap.mlflow")
    runs = [mlflow.get_run(rid) for rid in args.run_ids]
    first = runs[0]
    fingerprint = first.data.tags.get("benchmark_sha256")
    for run in runs:
        if (run.info.status != "FINISHED" or run.info.experiment_id != first.info.experiment_id
                or run.data.tags.get("stage") != "baseline"
                or not fingerprint or run.data.tags.get("benchmark_sha256") != fingerprint
                or run.data.params != first.data.params or run.data.params.get("mode") != "full"):
            raise ValueError(f"Incompatible baseline: {run.info.run_id}")
    noise = calculate_noise_threshold([run.data.metrics for run in runs])
    print(json.dumps(noise, indent=2))
    if args.save:
        data = json.loads(THRESH_PATH.read_bytes())
        if noise.keys() != data["noise_thresholds"].keys():
            raise ValueError("Metrics differ from the configured gates")
        data["noise_thresholds"] = noise
        temporary = THRESH_PATH.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(data, indent=4) + "\n", encoding="utf-8")
        temporary.replace(THRESH_PATH)


if __name__ == "__main__":
    main()
