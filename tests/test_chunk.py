import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer, models, pre_tokenizers, processors

from modelmuse.chunk import ChunkingError, chunk_bundle, chunk_page


def local_tokenizer():
    """Build a small offline tokenizer with BGE's two special tokens."""
    tokens = ["[UNK]", "[CLS]", "[SEP]", "word", "next", "first", "last"]
    vocab = {token: index for index, token in enumerate(tokens)}
    tokenizer = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    return tokenizer


class ChunkPageTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = local_tokenizer()

    def test_blank_and_short_page(self):
        self.assertEqual(list(chunk_page(" \n\t", self.tokenizer)), [])
        page = "# first\n\nword"
        self.assertEqual(list(chunk_page(page, self.tokenizer)), [(page, 5)])

    def test_long_paragraph_fits_limit_and_preserves_overlap(self):
        words = [f"w{i}" for i in range(800)]
        chunks = list(chunk_page(" ".join(words), self.tokenizer))
        self.assertEqual(chunks[0][0].split(), words[:510])
        self.assertEqual(chunks[1][0].split(), words[460:])
        self.assertEqual([count for _, count in chunks], [512, 342])

    def test_prefers_paragraph_break_near_the_token_limit(self):
        first = " ".join(["first"] * 480)
        second = " ".join(["next"] * 100)

        chunks = list(chunk_page(first + "\n\n" + second, self.tokenizer))

        self.assertEqual(chunks[0], (first + "\n\n", 482))
        self.assertEqual(chunks[1][0].split(), ["first"] * 50 + ["next"] * 100)


class ChunkBundleTests(unittest.TestCase):
    def setUp(self):
        bundle = Path(self.enterContext(TemporaryDirectory()))
        self.manifest = bundle / "manifest.json"
        self.manifest.write_text(json.dumps({
            "document_id": "test-document",
            "pages": [
                {"page_number": 2, "markdown_path": "two.md"},
                {"page_number": 1, "markdown_path": "one.md"},
            ],
        }), encoding="utf-8")
        (bundle / "one.md").write_text("first", encoding="utf-8")
        (bundle / "two.md").write_text("last", encoding="utf-8")
        self.tokenizer = local_tokenizer()

    def test_output_is_deterministic_and_keeps_source_pages(self):
        stats = chunk_bundle(self.manifest, self.tokenizer)
        output = stats.path.read_bytes()
        records = [json.loads(line) for line in output.splitlines()]

        self.assertEqual(stats.count, 2)
        self.assertEqual([r["document_id"] for r in records], ["test-document"] * 2)
        self.assertEqual([r["page_number"] for r in records], [1, 2])
        self.assertEqual([r["chunk_index"] for r in records], [0, 0])
        self.assertEqual([r["text"] for r in records], ["first", "last"])
        self.assertNotEqual(records[0]["chunk_id"], records[1]["chunk_id"])
        chunk_bundle(self.manifest, self.tokenizer)
        self.assertEqual(stats.path.read_bytes(), output)

    def test_failed_run_preserves_previous_output(self):
        stats = chunk_bundle(self.manifest, self.tokenizer)
        previous = stats.path.read_bytes()
        self.manifest.with_name("two.md").unlink()

        with self.assertRaisesRegex(ChunkingError, r"page 2: .*two\.md"):
            chunk_bundle(self.manifest, self.tokenizer)

        self.assertEqual(stats.path.read_bytes(), previous)
        self.assertEqual(list(self.manifest.parent.glob(".chunks-*")), [])
