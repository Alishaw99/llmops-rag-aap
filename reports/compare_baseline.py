import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
baseline = root / "baseline_20261216_115256.json"
latest = max((root / "results").glob("test_run_*.json"))
cases = json.loads(baseline.read_text(encoding="utf-8-sig"))["cases"]
run = json.loads(latest.read_text(encoding="utf-8-sig"))
tests = run["testCases"]
if sorted(c["question"] for c in cases) != sorted(t["input"] for t in tests):
    raise SystemExit("Questions differ from baseline.")


def average(rows, key, name):
    return mean(next(m["score"] for m in row[key] if m["name"] == name) for row in rows)


print(f"{latest.name}   Passed {sum(c['passed'] for c in cases)} -> {run['testPassed']} of {len(tests)}")
print(f"{'Metric':30} {'Baseline':>8} {'Latest':>8}")
for metric in cases[0]["metrics"]:
    name = metric["name"]
    before = average(cases, "metrics", name)
    after = average(tests, "metricsData", name)
    print(f"{name:30} {before:8.3f} {after:8.3f}")
