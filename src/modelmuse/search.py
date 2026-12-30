from dataclasses import dataclass
from heapq import nlargest
from operator import attrgetter
from pathlib import Path
from typing import Iterator

from .chunk import TOKENIZER_MODEL
from .embed import QUERY_PREFIX, EmbeddingError, cosine_similarity, read_chunks, request_embeddings, validate_vector


@dataclass(frozen=True)
class Hit:
    score: float
    chunk_id: str
    page_number: int
    text: str


def embed_question(question: str, endpoint: str) -> list[float]:
    if not question.strip():
        raise EmbeddingError("Provide a nonempty question.")
    return request_embeddings([QUERY_PREFIX + question.strip()], endpoint)[0]


def read_embeddings(path: Path) -> Iterator[dict]:
    """Validate each stored vector against the model used for questions."""
    with path.open(encoding="utf-8") as source:
        for line, row in enumerate(read_chunks(source), start=1):
            if row.get("embedding_model") != TOKENIZER_MODEL:
                raise EmbeddingError(f"Expected embedding_model {TOKENIZER_MODEL} on line {line}.")
            try:
                validate_vector(row.get("embedding"))
            except (ValueError, OverflowError) as exc:
                raise EmbeddingError(f"Invalid embedding on line {line}: {exc}.") from exc
            yield row


def search_local(path: Path, query: list[float], top_k: int) -> list[Hit]:
    """Score every passage, keeping only the best k in file order for ties."""
    if top_k < 1:
        raise EmbeddingError("Top-k must be at least 1.")
    scores = (
        Hit(cosine_similarity(query, row["embedding"]), row["chunk_id"], row["page_number"], row["text"])
        for row in read_embeddings(path)
    )
    hits = nlargest(top_k, scores, key=attrgetter("score"))
    if not hits:
        raise EmbeddingError("No embeddings found in the input file.")
    return hits
