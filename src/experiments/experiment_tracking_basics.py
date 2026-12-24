import mlflow
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent


# set the tracking server
mlflow.set_tracking_uri("http://127.0.0.1:5001/")

# set the experiment name
mlflow.set_experiment("shah_rag_app")

# start a run
with mlflow.start_run(run_name="test_run") as run:
    # params
    mlflow.log_param("chunk_size", 300)
    mlflow.log_param("chunk_overlap", 30)
    mlflow.log_param("output_dims", 1024)
    # Scores from one DeepEval test case
    scores = {
        "contextual_recall": 1.00,
        "contextual_precision": 1.00,
        "answer_relevancy": 1.00,
        "faithfulness": 1.00,
        "contextual_relevancy": 0.49,
    }
    threshold = 0.50
    mlflow.log_param("metric_threshold", threshold)
    mlflow.log_metrics(scores)
    for name, score in scores.items():
        mlflow.set_tag(f"{name}_status", "PASS" if score >= threshold else "FAIL")
    # log artifacts
    mlflow.log_artifact(local_path=(ROOT_DIR / "src" / "app" / "rag_workflow.py"),
                        artifact_path="code")
    # log dataset
    mlflow.log_artifact(local_path=(ROOT_DIR / "data" / "golden" / "golden_dataset_final.json"))
    
    
