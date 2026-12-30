import json
from http.client import HTTPException
from itertools import batched
from math import fsum, hypot, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator, TextIO
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .chunk import MAX_TOKENS, TOKENIZER_MODEL


DEFAULT_ENDPOINT = "http://127.0.0.1:7997/embeddings"
DEFAULT_BATCH_SIZE = 16
DIMENSIONS = 384
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class EmbeddingError(Exception):
    """The text could not be embedded or the returned vectors were invalid."""


def validate_vector(vector: object) -> None:
    """Check vectors from both Infinity and saved embedding records."""
    if not isinstance(vector, list) or len(vector) != DIMENSIONS:
        raise ValueError(f"expected {DIMENSIONS} dimensions")
    if any(type(value) not in (int, float) or not isfinite(value) for value in vector):
        raise ValueError("invalid vector value")
    if not any(vector):
        raise ValueError("zero vector")


def request_embeddings(texts: list[str], endpoint: str) -> list[list[float]]:
    """Embed a batch with Infinity and return vectors in the same order as the input."""
    payload = {"model": TOKENIZER_MODEL, "input": texts, "encoding_format": "float"}
    try:
        request = Request(
            endpoint, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urlopen(request, timeout=60) as response:
            result = json.load(response)
    except HTTPError as exc:
        raise EmbeddingError(f"Infinity returned HTTP {exc.code}. Check that it serves {TOKENIZER_MODEL}.") from exc
    except (OSError, HTTPException) as exc:
        raise EmbeddingError("Could not reach Infinity. Check that the embedding server is running.") from exc
    except ValueError as exc:
        raise EmbeddingError("Check the Infinity URL and confirm it returns JSON.") from exc

    # The response index identifies the input that produced each vector.
    # Use it explicitly so a reordered response cannot attach a vector to the wrong page.
    try:
        ordered: dict[int, list[float]] = {}
        for row in result["data"]:
            index, vector = row["index"], row["embedding"]
            if type(index) is not int or index in ordered:
                raise ValueError("invalid or repeated index")
            validate_vector(vector)
            ordered[index] = vector
        if ordered.keys() != set(range(len(texts))):
            raise ValueError("missing or unexpected indices")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise EmbeddingError(f"Invalid Infinity response: expected {len(texts)} indexed {DIMENSIONS}-dimensional vectors.") from exc

    return [ordered[index] for index in range(len(texts))]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Measure alignment by dividing the dot product by the two vector lengths."""
    left_norm, right_norm = hypot(*left), hypot(*right)
    if not left_norm or not right_norm or len(left) != len(right):
        raise EmbeddingError("Cosine similarity needs two nonzero vectors of the same size.")
    return fsum((a / left_norm) * (b / right_norm) for a, b in zip(left, right))


def read_chunks(source: TextIO) -> Iterator[dict]:
    """Read and validate the records written by the chunk command."""
    for line_number, line in enumerate(source, start=1):
        try:
            record = json.loads(line)
            for key in ("chunk_id", "document_id", "text"):
                if not isinstance(record[key], str) or not record[key].strip():
                    raise ValueError(f"invalid {key}")
            if type(record["page_number"]) is not int or record["page_number"] < 1:
                raise ValueError("invalid page_number")
            if type(record["token_count"]) is not int or not 1 <= record["token_count"] <= MAX_TOKENS:
                raise ValueError("invalid token_count")
        except (KeyError, TypeError, ValueError) as exc:
            raise EmbeddingError(f"Invalid chunk record on line {line_number}.") from exc
        yield record


def embed_chunks(chunks: Path, endpoint: str, batch_size: int) -> tuple[Path, int]:
    """Write a vector for each chunk and publish the JSON Lines file after all batches succeed."""
    if batch_size < 1:
        raise EmbeddingError("Batch size must be at least 1.")
    output = chunks.with_name("embeddings.jsonl")
    if chunks.resolve() == output.resolve():
        raise EmbeddingError("Pass the input chunks.jsonl file to the embed command.")

    total = 0
    with TemporaryDirectory(dir=chunks.parent, prefix=".embeddings-") as temporary:
        staged = Path(temporary) / output.name
        with chunks.open(encoding="utf-8") as source, staged.open("w", encoding="utf-8", newline="\n") as target:
            for batch in batched(read_chunks(source), batch_size):
                vectors = request_embeddings([chunk["text"] for chunk in batch], endpoint)
                for chunk, vector in zip(batch, vectors, strict=True):
                    record = {**chunk, "embedding_model": TOKENIZER_MODEL, "embedding": vector}
                    target.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                total += len(batch)
        if not total:
            raise EmbeddingError("No chunks found in the input file.")
        staged.replace(output)
    return output, total


def check_similarity(
    chunks: Path, question: str, unrelated: str, endpoint: str, chunk_id: str | None = None
) -> tuple[dict, float, float]:
    """Compare a chosen passage with a relevant question and an unrelated one."""
    if not question.strip() or not unrelated.strip():
        raise EmbeddingError("Provide two nonempty questions for the comparison.")
    with chunks.open(encoding="utf-8") as source:
        chunk = next((row for row in read_chunks(source) if chunk_id is None or row["chunk_id"] == chunk_id), None)
    if chunk is None:
        raise EmbeddingError("No matching chunk found in the input file.")

    # BGE uses a retrieval instruction for short questions. Passage text goes in as-is.
    passage, relevant_query, unrelated_query = request_embeddings(
        [chunk["text"], QUERY_PREFIX + question.strip(), QUERY_PREFIX + unrelated.strip()], endpoint
    )
    return chunk, cosine_similarity(passage, relevant_query), cosine_similarity(passage, unrelated_query)
