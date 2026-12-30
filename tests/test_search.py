import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO, TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from modelmuse import main
from modelmuse.chunk import TOKENIZER_MODEL
from modelmuse.embed import DEFAULT_ENDPOINT, DIMENSIONS, QUERY_PREFIX, EmbeddingError
from modelmuse.search import embed_question, search_local


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "embeddings.jsonl"
        self.query = [1.0] + [0.0] * (DIMENSIONS - 1)
        self.rows = [
            {"chunk_id": f"id-{i}", "document_id": "doc", "page_number": i + 1,
             "text": f"passage {i}", "token_count": 5, "embedding_model": TOKENIZER_MODEL,
             "embedding": [x, y] + [0.0] * (DIMENSIONS - 2)}
            for i, (x, y) in enumerate([(-2, 0), (0, 1), (3, 0), (0, -1)])
        ]
        self.write_rows()

    def write_rows(self):
        self.path.write_text("\n".join(map(json.dumps, self.rows)), encoding="utf-8")

    def test_ranking_ties_and_large_k(self):
        hits = search_local(self.path, self.query, 10)
        self.assertEqual([hit.score for hit in hits], [1, 0, 0, -1])
        self.assertEqual([hit.page_number for hit in hits], [3, 2, 4, 1])
        self.assertEqual(search_local(self.path, self.query, 2), hits[:2])

    def test_invalid_inputs(self):
        with self.assertRaises(EmbeddingError):
            search_local(self.path, self.query, 0)
        with self.assertRaises(EmbeddingError):
            embed_question("  ", DEFAULT_ENDPOINT)
        self.path.write_text("", encoding="utf-8")
        with self.assertRaisesRegex(EmbeddingError, "No embeddings"):
            search_local(self.path, self.query, 1)

    def test_invalid_later_records_report_line(self):
        for field, value in [("embedding_model", "other"), ("embedding", [1]),
                             ("embedding", [0] * DIMENSIONS), ("embedding", [float("nan")] + self.query[1:]),
                             ("text", "")]:
            with self.subTest(field=field, value=str(value)[:12]):
                self.rows[-1] = {**self.rows[0], field: value}
                self.write_rows()
                with self.assertRaisesRegex(EmbeddingError, "line 4"):
                    search_local(self.path, self.query, 1)
        self.path.write_text(json.dumps(self.rows[0]) + "\n{", encoding="utf-8")
        with self.assertRaisesRegex(EmbeddingError, "line 2"):
            search_local(self.path, self.query, 1)

    def test_cli_embeds_once_and_resolves_paths(self):
        for options in [[], ["--embeddings", str(self.path)]]:
            chunks = self.path.with_name("chunks.jsonl") if not options else Path("wrong/chunks.jsonl")
            with self.subTest(options=options), patch.dict(os.environ, CHUNKS=str(chunks)), patch.object(
                sys, "argv", ["modelmuse", "search", " question ", "--top-k", "1", *options]
            ), patch("modelmuse.search.request_embeddings", return_value=[self.query]) as request:
                with redirect_stdout(StringIO()) as output:
                    self.assertEqual(main(), 0)
                request.assert_called_once_with([QUERY_PREFIX + "question"], DEFAULT_ENDPOINT)
                self.assertIn("Page 3 | Chunk id-2", output.getvalue())
                self.assertIn("passage 2", output.getvalue())
                self.assertNotIn("passage 1", output.getvalue())

    def test_redirected_windows_output_handles_unicode(self):
        self.rows[2]["text"] = "✓ Summary"
        self.write_rows()
        stream = self.enterContext(TextIOWrapper(BytesIO(), encoding="cp1252"))
        with patch.object(sys, "argv", ["modelmuse", "search", "question", "--embeddings", str(self.path)]), patch(
            "modelmuse.search.request_embeddings", return_value=[self.query]
        ), redirect_stdout(stream):
            self.assertEqual(main(), 0)
        stream.flush()
        self.assertIn(b"? Summary", stream.buffer.getvalue())
        self.assertIn(b"Scan and ranking", stream.buffer.getvalue())

    def test_invalid_k_skips_infinity(self):
        with patch.object(sys, "argv", ["modelmuse", "search", "question", "--top-k", "0"]), patch(
            "modelmuse.search.request_embeddings"
        ) as request, redirect_stderr(StringIO()):
            self.assertEqual(main(), 1)
            request.assert_not_called()
