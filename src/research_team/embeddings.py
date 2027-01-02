"""Turns text into embeddings: lists of numbers that stand for the meaning of the text.

Texts with a similar meaning get similar numbers, so a search can find "lower demand" when asked
about "falling sales". The model is small and free, and runs on your own machine.
"""

from collections.abc import Iterable, Iterator
from functools import cache

from fastembed import TextEmbedding

from research_team.config import PROJECT_FOLDER

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_FOLDER = PROJECT_FOLDER / "data" / "models"  # Git ignores this folder.
TEXTS_AT_ONCE = 32


@cache
def get_model() -> TextEmbedding:
    """Load the model. The first use downloads it, about 90 MB."""
    return TextEmbedding(MODEL_NAME, cache_dir=str(MODEL_FOLDER))


def create_embeddings(texts: Iterable[str]) -> Iterator[str]:
    """Return one embedding for each text, written the way pgvector reads it: "[0.1,0.2]"."""
    for embedding in get_model().embed(texts, batch_size=TEXTS_AT_ONCE):
        yield str(embedding.tolist())
