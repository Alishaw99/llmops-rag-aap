"""Run uv run python -m src.data.generate_golden from the repository root."""

import json
import sys
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile

from deepeval.dataset import Golden
from deepeval.synthesizer.chunking.context_generator import ContextGenerator
from deepeval.synthesizer.config import EvolutionConfig, FiltrationConfig
from deepeval.synthesizer.synthesizer import Synthesizer
from dotenv import load_dotenv

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.app.rag_workflow import load_vector_store
from src.data import golden_config as config
from src.paths import GOLDEN_PATH, PROCESSED_DIR, PROJECT_ROOT


def select_contexts() -> tuple[list[list[str]], list[str]]:
    """Select at most one quality-screened context per processed transcript."""
    paths = sorted(p for p in PROCESSED_DIR.glob("*.txt") if p.is_file())
    if not paths:
        raise FileNotFoundError(f"No .txt transcripts found in {PROCESSED_DIR}")

    # Keep filenames in metadata. DeepEval's document loader uses them as
    # collection names, which Chroma rejects for files containing spaces.
    store = load_vector_store()
    sources = [str(path) for path in paths]
    indexed = {m["source"] for m in store.get(include=["metadatas"])["metadatas"]}
    missing = set(sources) - indexed
    if missing:
        raise RuntimeError(
            f"{len(missing)} transcripts missing from the index. "
            "Run uv run python -m src.app.rag_workflow first."
        )

    critic = ContextGenerator(document_paths=sources, model=config.MODEL, embedder=None)
    rng = Random(config.SAMPLING_SEED)
    contexts, selected = [], []
    for source in sources:
        where = {"source": source}
        rows = store.get(where=where, include=["documents", "embeddings"])
        # Sort by stable chunk ID so sampling survives a different database order.
        candidates = sorted(
            (i for i, text in enumerate(rows["documents"]) if text.strip()),
            key=rows["ids"].__getitem__,
        )
        rng.shuffle(candidates)
        for i in candidates[:config.CONTEXT_ATTEMPTS]:
            seed = rows["documents"][i]
            if critic.evaluate_chunk(seed) < config.CONTEXT_QUALITY_THRESHOLD:
                continue
            neighbors = store.similarity_search_by_vector(
                rows["embeddings"][i].tolist(), k=config.CONTEXT_CHUNKS, filter=where
            )
            context = [seed]
            for doc in neighbors:
                if doc.page_content.strip() and doc.page_content not in context:
                    context.append(doc.page_content)
            contexts.append(context[:config.CONTEXT_CHUNKS])
            selected.append(source)
            break

    print(f"Selected {len(contexts)} contexts from {len(paths)} transcripts.")
    if not contexts:
        raise RuntimeError(
            f"No sampled chunks passed the {config.CONTEXT_QUALITY_THRESHOLD} "
            "quality threshold. Review the transcripts or increase CONTEXT_ATTEMPTS."
        )
    return contexts, selected


def save_goldens(goldens: list[Golden], target: Path) -> None:
    """Replace the previous file only after the entire new dataset is valid."""
    if not goldens:
        raise ValueError("DeepEval generated no examples. Existing dataset unchanged.")
    fields = ("input", "actual_output", "expected_output", "context", "source_file")
    records = []
    for number, golden in enumerate(goldens, start=1):
        if not (
            (golden.input or "").strip()
            and any(text.strip() for text in golden.context or [])
            and (golden.expected_output or "").strip()
        ):
            raise ValueError(f"Incomplete golden at row {number}. Existing dataset unchanged.")
        records.append({key: getattr(golden, key) for key in fields})

    target.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False)
    temporary = Path(temp.name)
    try:
        with temp:
            json.dump(records, temp, ensure_ascii=False, indent=2)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Saved {len(records)} goldens to {target}")


def generate_golden_dataset() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    contexts, sources = select_contexts()
    synthesizer = Synthesizer(
        model=config.MODEL,
        filtration_config=FiltrationConfig(
            synthetic_input_quality_threshold=config.QUESTION_QUALITY_THRESHOLD,
            max_quality_retries=config.QUESTION_RETRIES,
            critic_model=config.MODEL,
        ),
        evolution_config=EvolutionConfig(
            num_evolutions=config.NUM_EVOLUTIONS, evolutions=config.EVOLUTIONS.copy()
        ),
    )
    goldens = synthesizer.generate_goldens_from_contexts(
        contexts=contexts,
        source_files=sources,
        include_expected_output=True,
        max_goldens_per_context=config.MAX_GOLDENS_PER_CONTEXT,
    )
    save_goldens(goldens, GOLDEN_PATH)


if __name__ == "__main__":
    generate_golden_dataset()
