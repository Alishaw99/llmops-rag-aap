import json
from pathlib import Path

import pytest

THRESHOLDS_PATH = Path(__file__).resolve().parents[1] / "thresholds.json"

MULTIPLIER = 2


def test_similar_metric_names(stage_metrics, noise_thresholds):
    champion, challenger = stage_metrics
    assert champion.keys() == challenger.keys()
    assert challenger.keys() <= noise_thresholds.keys(), "Missing noise thresholds"


@pytest.mark.parametrize("metric", json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))["noise_thresholds"])
def test_regression_on_metrics(metric: str, stage_metrics, noise_thresholds):
    champion_metrics, latest_metrics = stage_metrics
    if metric not in champion_metrics and metric not in latest_metrics:
        pytest.skip("Threshold belongs to a metric absent from both runs")
    noise_threshold = MULTIPLIER * noise_thresholds[metric]
    champion_value = champion_metrics[metric]
    latest_value = latest_metrics[metric]

    lower_bound = champion_value - noise_threshold
    assert latest_value >= lower_bound, (
        f"Metric {metric!r} regressed: challenger={latest_value:.4f} < "
        f"champion={champion_value:.4f} - {MULTIPLIER} * noise({noise_threshold:.4f}) = {lower_bound:.4f}"
    )
