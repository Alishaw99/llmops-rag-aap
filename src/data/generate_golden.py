from deepeval.synthesizer.synthesizer import Synthesizer
from deepeval.synthesizer.config import EvolutionConfig, FiltrationConfig, ContextConstructionConfig
from deepeval.synthesizer.types import Evolution
from dotenv import load_dotenv
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from src.config.config import params_config
from src.paths import GOLDEN_PATH, PROCESSED_DIR, PROJECT_ROOT

# load golden dataset params
golden_params = params_config.golden_dataset


def get_docs_path(directory: Path) -> list[str]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing transcript directory: {directory}")
    paths = sorted(path.as_posix() for path in directory.glob("*.txt") if path.is_file())
    if not paths:
        raise ValueError(f"No transcript files in {directory}")
    return paths


def generate_golden_dataset():
    load_dotenv(PROJECT_ROOT / ".env")
    documents = get_docs_path(PROCESSED_DIR)

    # load the config parameters
    filtration_params = golden_params.filtration_config
    context_construction_params = golden_params.context_construction_config
    evolution_params = golden_params.evolution_config

    # create the configs
    filtration_config = FiltrationConfig(
        synthetic_input_quality_threshold=filtration_params.filtration_threshold,
        max_quality_retries=filtration_params.max_quality_retries,
        critic_model=filtration_params.filtration_critic_model,
    )

    evolution_config = EvolutionConfig(
        num_evolutions=evolution_params.num_evolutions,
        evolutions={
            Evolution.MULTICONTEXT: evolution_params.evolutions["multicontext"],
            Evolution.CONCRETIZING: evolution_params.evolutions["concretizing"],
            Evolution.CONSTRAINED: evolution_params.evolutions["constrained"],
            Evolution.COMPARATIVE: evolution_params.evolutions["comparative"]
        }
    )

    context_config = ContextConstructionConfig(
        encoding="utf-8-sig",
        critic_model=context_construction_params.context_critic_model,
        max_contexts_per_document=context_construction_params.max_contexts_per_document,
        context_quality_threshold=context_construction_params.context_threshold,
        max_retries=context_construction_params.max_context_retries,
        chunk_size=context_construction_params.context_chunk_size,
        chunk_overlap=context_construction_params.context_chunk_overlap
    )

    # create the synthesizer
    synthesizer = Synthesizer(
        model=golden_params.dataset_model,
        filtration_config=filtration_config,
        evolution_config=evolution_config
    )

    # DeepEval uses each file stem in a Chroma collection name.
    with TemporaryDirectory() as staging:
        sources = {}
        for index, original in enumerate(documents):
            alias = Path(staging) / f"transcript_{index:04d}.txt"
            copyfile(original, alias)
            sources[alias.name] = original

        goldens = synthesizer.generate_goldens_from_docs(
            document_paths=[str(Path(staging) / name) for name in sources],
            max_goldens_per_context=golden_params.max_goldens_per_context,
            context_construction_config=context_config,
        )

    if not goldens or any(
        not (g.input or "").strip() or not (g.expected_output or "").strip()
        for g in goldens
    ):
        raise ValueError("Generated goldens are empty or incomplete")

    # save_as serializes synthetic_goldens. Keep the real transcript provenance.
    covered = set()
    for golden in synthesizer.synthetic_goldens:
        name = Path(golden.source_file or "").name
        if name not in sources:
            raise ValueError(f"Unknown golden source: {golden.source_file!r}")
        golden.source_file = sources[name]
        covered.add(golden.source_file)
    print(f"Transcript coverage: {len(covered)}/{len(documents)}")
    for missing in sorted(set(documents) - covered):
        print(f"No goldens generated for {missing}")

    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=GOLDEN_PATH.parent) as directory:
        synthesizer.save_as(
            file_type="json", directory=directory, file_name=GOLDEN_PATH.stem
        )
        (Path(directory) / GOLDEN_PATH.name).replace(GOLDEN_PATH)
    print(f"Saved {len(goldens)} goldens to {GOLDEN_PATH}")


if __name__ == "__main__":
    generate_golden_dataset()
