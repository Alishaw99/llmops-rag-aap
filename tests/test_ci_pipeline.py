from io import StringIO
from types import SimpleNamespace

import pytest

from src.config.config import PARAMS_PATH, load_config
from src.experiments.gate_result import failed_gate
from src.utils import mlflow_utils


@pytest.mark.parametrize("mode", ["development", "full"])
def test_ci_mode(monkeypatch, mode):
    monkeypatch.setenv("RAG_EVALUATION_MODE", mode)
    assert load_config(PARAMS_PATH).evaluation.mode == mode


@pytest.mark.parametrize(("result", "reject"), [
    ('<failure message="AssertionError: regression"/>', True),
    ('<failure message="assert 1 == 2"/>', True),
    ('<failure message="Metric regressed&#10;assert 0.1 &gt; 0.2"/>', True),
    ('<failure message="ConnectionError"/>', False),
    ('<error message="setup failed"/>', False),
    ('<failure message="AssertionError"/><error/>', False),
    ("", False),
])
def test_gate_status(result, reject):
    assert failed_gate(StringIO(f"<testsuite>{result}</testsuite>")) is reject


def test_replaced_challenger_is_protected(monkeypatch):
    monkeypatch.setenv("EXPECTED_CHALLENGER_ID", "original")
    replacement = SimpleNamespace(info=SimpleNamespace(run_id="replacement"))
    monkeypatch.setattr(mlflow_utils, "find_runs_by_stage", lambda *args: [replacement])
    monkeypatch.setattr(mlflow_utils, "clear_stage", lambda *_: pytest.fail("wrong run"))
    with pytest.raises(RuntimeError, match="Challenger changed"):
        mlflow_utils.reject_challenger("0")
