"""Check the evaluation index on a clean runner.

Run with uv run python -m src.experiments.ci_rebuild_vector_store.
The experiment pipeline already does this on first use. Never delete the
API's separate persisted collection or regenerate the evaluated corpus here.
"""


def main() -> None:
    from src.app.rag_workflow import VECTOR_STORE_DIR, vs

    if not vs.get(limit=1, include=[])["ids"]:
        raise RuntimeError(f"Empty evaluation index at {VECTOR_STORE_DIR}")
    print(f"Evaluation index ready at {VECTOR_STORE_DIR}")


if __name__ == "__main__":
    main()
