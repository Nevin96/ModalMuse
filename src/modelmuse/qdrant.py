from itertools import batched
from pathlib import Path
from types import TracebackType
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException

from .embed import DIMENSIONS, EmbeddingError
from .search import Hit, read_embeddings


URL = "http://127.0.0.1:6333"
COLLECTION = "modelmuse_bge_small_en_v1_5"


class Connection:
    """Own one local Qdrant client for the duration of a CLI operation."""

    def __enter__(self) -> QdrantClient:
        self.client = QdrantClient(url=URL, timeout=10, check_compatibility=False)
        return self.client

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self.client.close()
        if isinstance(exc, ApiException):
            raise EmbeddingError(f"Qdrant request failed at {URL}. Check docker compose ps qdrant. {exc}") from exc


def connect() -> Connection:
    return Connection()


def check_collection(client: QdrantClient, *, create: bool = False) -> None:
    if not client.collection_exists(COLLECTION):
        if not create:
            raise EmbeddingError("Run modelmuse index before searching Qdrant.")
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(size=DIMENSIONS, distance=models.Distance.COSINE),
        )
    vectors = client.get_collection(COLLECTION).config.params.vectors
    if (not isinstance(vectors, models.VectorParams) or vectors.size != DIMENSIONS
            or vectors.distance != models.Distance.COSINE):
        raise EmbeddingError(f"Collection {COLLECTION} requires one unnamed {DIMENSIONS}-dimensional cosine vector.")


def index_embeddings(client: QdrantClient, path: Path) -> int:
    """Retrying the same bundle overwrites points with the same chunk identity."""
    total = 0
    for batch in batched(read_embeddings(path), 64):
        if total == 0:
            check_collection(client, create=True)
        points = [
            models.PointStruct(
                id=str(uuid5(NAMESPACE_URL, "modelmuse:" + row["chunk_id"])),
                vector=row["embedding"],
                payload={key: row[key] for key in ("chunk_id", "document_id", "page_number", "text", "embedding_model")},
            )
            for row in batch
        ]
        result = client.upsert(collection_name=COLLECTION, points=points, wait=True)
        if result.status != models.UpdateStatus.COMPLETED:
            raise EmbeddingError(f"Qdrant did not confirm the batch after {total} rows. Retry indexing.")
        total += len(points)
    if not total:
        raise EmbeddingError("No embeddings found in the input file.")
    return total


def search_qdrant(client: QdrantClient, query: list[float], top_k: int) -> list[Hit]:
    result = client.query_points(
        collection_name=COLLECTION, query=query, limit=top_k,
        search_params=models.SearchParams(exact=True), with_payload=True, with_vectors=False,
    )
    if not result.points:
        raise EmbeddingError("No passages found. Run modelmuse index.")
    hits = []
    for point in result.points:
        payload = point.payload or {}
        try:
            hits.append(Hit(point.score, payload["chunk_id"], payload["page_number"], payload["text"]))
        except KeyError as exc:
            raise EmbeddingError(f"Missing {exc} on Qdrant point {point.id}.") from exc
    return hits
