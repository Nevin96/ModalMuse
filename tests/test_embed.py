import json
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from modelmuse.embed import (
    DEFAULT_ENDPOINT,
    DIMENSIONS,
    QUERY_PREFIX,
    EmbeddingError,
    check_similarity,
    embed_chunks,
    request_embeddings,
)


def unit_vector(index):
    return [float(position == index) for position in range(DIMENSIONS)]


class InfinityResponseTests(unittest.TestCase):
    def test_reordered_response_keeps_vectors_matched_to_input(self):
        response = {"data": [
            {"index": 1, "embedding": unit_vector(1)},
            {"index": 0, "embedding": unit_vector(0)},
        ]}
        with patch("modelmuse.embed.urlopen", return_value=BytesIO(json.dumps(response).encode())) as request:
            vectors = request_embeddings(["first", "second"], DEFAULT_ENDPOINT)

        self.assertEqual(vectors, [unit_vector(0), unit_vector(1)])
        self.assertEqual(json.loads(request.call_args.args[0].data)["input"], ["first", "second"])

    def test_rejects_wrong_dimension(self):
        response = BytesIO(b'{"data": [{"index": 0, "embedding": [1.0]}]}')
        with patch("modelmuse.embed.urlopen", return_value=response):
            with self.assertRaisesRegex(EmbeddingError, "384-dimensional"):
                request_embeddings(["a passage"], DEFAULT_ENDPOINT)


class EmbedChunksTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.chunks = folder / "chunks.jsonl"
        rows = [
            {"chunk_id": f"chunk-{i}", "document_id": "source", "page_number": i + 1,
             "chunk_index": 0, "text": f"passage {i}", "token_count": 4}
            for i in range(3)
        ]
        self.chunks.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    def test_batches_chunks_and_preserves_metadata(self):
        with patch("modelmuse.embed.request_embeddings", side_effect=[
            [unit_vector(0), unit_vector(1)], [unit_vector(2)],
        ]) as request:
            output, count = embed_chunks(self.chunks, DEFAULT_ENDPOINT, 2)

        self.assertEqual(count, 3)
        self.assertEqual([call.args[0] for call in request.call_args_list], [
            ["passage 0", "passage 1"], ["passage 2"],
        ])
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(row["chunk_id"], row["page_number"]) for row in rows], [
            ("chunk-0", 1), ("chunk-1", 2), ("chunk-2", 3),
        ])
        self.assertEqual([row["embedding"] for row in rows], [unit_vector(i) for i in range(3)])

    def test_failed_later_batch_preserves_previous_output(self):
        output = self.chunks.with_name("embeddings.jsonl")
        output.write_bytes(b"previous output")
        with patch("modelmuse.embed.request_embeddings", side_effect=[
            [unit_vector(0), unit_vector(1)], EmbeddingError("server stopped"),
        ]):
            with self.assertRaisesRegex(EmbeddingError, "server stopped"):
                embed_chunks(self.chunks, DEFAULT_ENDPOINT, 2)

        self.assertEqual(output.read_bytes(), b"previous output")

    def test_comparison_uses_selected_chunk_and_query_prefix(self):
        with patch("modelmuse.embed.request_embeddings", return_value=[
            unit_vector(0), unit_vector(0), unit_vector(1),
        ]) as request:
            chunk, relevant, unrelated = check_similarity(
                self.chunks, "relevant", "unrelated", DEFAULT_ENDPOINT, "chunk-1"
            )

        self.assertEqual(chunk["page_number"], 2)
        self.assertEqual((relevant, unrelated), (1.0, 0.0))
        request.assert_called_once_with([
            "passage 1", QUERY_PREFIX + "relevant", QUERY_PREFIX + "unrelated",
        ], DEFAULT_ENDPOINT)
