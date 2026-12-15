"""Settings for generating evaluation examples from the saved transcript index."""

from deepeval.synthesizer.types import Evolution

MODEL = "gpt-5.4-mini"
CONTEXT_QUALITY_THRESHOLD = 0.7
CONTEXT_ATTEMPTS = 1
CONTEXT_CHUNKS = 3
SAMPLING_SEED = 42
MAX_GOLDENS_PER_CONTEXT = 1
QUESTION_QUALITY_THRESHOLD = 0.6
QUESTION_RETRIES = 2
NUM_EVOLUTIONS = 2
EVOLUTIONS = {
    Evolution.MULTICONTEXT: 0.1,
    Evolution.CONCRETIZING: 0.3,
    Evolution.CONSTRAINED: 0.4,
    Evolution.COMPARATIVE: 0.2,
}
