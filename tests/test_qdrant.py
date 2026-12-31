import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException

from modelmuse.chunk import TOKENIZER_MODEL
from modelmuse.embed import DIMENSIONS, EmbeddingError
from modelmuse.qdrant import COLLECTION, check_collection, connect, index_embeddings, search_qdrant


class QdrantTests(unittest.TestCase):
    def setUp(self):
        self.client = QdrantClient(":memory:")
        self.addCleanup(self.client.close)
        self.path = Path(self.enterContext(TemporaryDirectory())) / "embeddings.jsonl"
        self.vector = [1.0] + [0.0] * (DIMENSIONS - 1)
        self.row = dict(chunk_id="chunk", document_id="doc", page_number=3, text="passage",
                        token_count=4, embedding_model=TOKENIZER_MODEL, embedding=self.vector)

    def test_retry_preserves_identity_and_payload(self):
        self.path.write_text(json.dumps(self.row), encoding="utf-8")
        for _ in range(2):
            self.assertEqual(index_embeddings(self.client, self.path), 1)
        points, _ = self.client.scroll(COLLECTION)
        self.assertEqual(len(points), 1)
        self.assertEqual(points[0].payload, {k: v for k, v in self.row.items() if k not in ("embedding", "token_count")})
        hit, = search_qdrant(self.client, self.vector, 5)
        self.assertEqual((hit.chunk_id, hit.page_number, hit.text), ("chunk", 3, "passage"))
        self.assertAlmostEqual(hit.score, 1)

    def test_invalid_vector_prevents_upload(self):
        self.path.write_text(json.dumps({**self.row, "embedding": [0] * DIMENSIONS}), encoding="utf-8")
        with self.assertRaisesRegex(EmbeddingError, "line 1"):
            index_embeddings(self.client, self.path)
        self.assertFalse(self.client.collection_exists(COLLECTION))

    def test_missing_and_incompatible_collection(self):
        with self.assertRaisesRegex(EmbeddingError, "modelmuse index"):
            check_collection(self.client)
        self.client.create_collection(COLLECTION, vectors_config=models.VectorParams(
            size=DIMENSIONS, distance=models.Distance.DOT))
        with self.assertRaisesRegex(EmbeddingError, "cosine"):
            check_collection(self.client, create=True)

    def test_unavailable_server(self):
        with patch("modelmuse.qdrant.QdrantClient") as factory:
            factory.return_value.collection_exists.side_effect = ResponseHandlingException(OSError("offline"))
            with self.assertRaisesRegex(EmbeddingError, "Qdrant request failed"), connect() as client:
                check_collection(client)
            factory.return_value.close.assert_called_once()
