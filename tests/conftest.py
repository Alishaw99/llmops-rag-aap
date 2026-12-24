import json
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def noise_thresholds():
    path = Path(__file__).resolve().parents[1] / "thresholds.json"
    return json.loads(path.read_text(encoding="utf-8"))["noise_thresholds"]


@pytest.fixture(scope="session")
def stage_metrics():
    import dagshub
    import mlflow
    from src.utils.mlflow_utils import CHALLENGER, CHAMPION, get_metrics_from_stage

    dagshub.init(repo_owner="tariqham", repo_name="llmops-rag-aap", mlflow=True)
    mlflow.set_tracking_uri("https://dagshub.com/tariqham/llmops-rag-aap.mlflow")
    experiment = mlflow.get_experiment_by_name("rag-app")
    if experiment is None:
        pytest.fail("MLflow experiment 'rag-app' was not found")
    return (
        get_metrics_from_stage(CHAMPION, experiment.experiment_id),
        get_metrics_from_stage(CHALLENGER, experiment.experiment_id),
    )
