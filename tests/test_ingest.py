import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Record
from unittest.mock import patch

from modelmuse.ingest import IngestionError, ingest_pdf


def parse_result():
    markdown = [
        Record(page_number=1, success=True, markdown="# First page"),
        Record(page_number=2, success=True, markdown="Second page"),
    ]
    # Deliberately reverse the structured page order and use different filenames
    # for figures that the download stub returns with identical bytes.
    items = [
        Record(page_number=2, success=True, items=[Record(type="image", url="figure-b.png")]),
        Record(page_number=1, success=True, items=[Record(type="image", url="figure-a.png")]),
    ]
    images = [
        Record(filename=name, presigned_url=f"https://example.invalid/{name}")
        for name in ("figure-b.png", "figure-a.png")
    ]
    return Record(
        markdown=Record(pages=markdown),
        items=Record(pages=items),
        images_content_metadata=Record(images=images),
    )


class IngestionTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.pdf = Path(temp) / "input.pdf"
        self.pdf.write_bytes(b"%PDF-1.7\nfixture")
        self.output = Path(temp) / "parsed"
        self.result = parse_result()
        self.parse = self.enterContext(patch("modelmuse.ingest._parse_pdf", return_value=self.result))
        self.download = self.enterContext(
            patch("modelmuse.ingest._download_figure", return_value=b"the same figure")
        )

    def test_preserves_page_references_and_reuses_identical_pdf(self):
        manifest, cache_hit = ingest_pdf(self.pdf, self.output)
        self.assertFalse(cache_hit)
        first, second = json.loads(manifest.read_text(encoding="utf-8"))["pages"]
        self.assertEqual([first["page_number"], second["page_number"]], [1, 2])
        self.assertEqual((manifest.parent / first["markdown_path"]).read_text(), "# First page")
        self.assertEqual(first["figures"], second["figures"])
        self.assertEqual(len(list((manifest.parent / "figures").iterdir())), 1)
        self.assertEqual(
            self.download.call_args_list[0].args, ("https://example.invalid/figure-a.png",)
        )

        renamed = self.pdf.with_name("renamed.pdf")
        self.pdf.rename(renamed)
        self.assertEqual(ingest_pdf(renamed, self.output), (manifest, True))
        self.parse.assert_called_once()
        self.assertEqual(self.download.call_count, 2)

    def test_missing_artifact_invalidates_the_cache(self):
        manifest, _ = ingest_pdf(self.pdf, self.output)
        pages = json.loads(manifest.read_text(encoding="utf-8"))["pages"]
        artifact = manifest.parent / pages[0]["figures"][0]["path"]
        artifact.unlink()

        self.assertEqual(ingest_pdf(self.pdf, self.output), (manifest, False))
        self.assertTrue(artifact.is_file())
        self.assertEqual(self.parse.call_count, 2)

    def test_recovers_figures_without_item_urls(self):
        page_two, page_one = self.result.items.pages
        page_one.items[0].url = None
        page_one.items[0].bbox = [Record(image_filename="figure-a.png")]
        page_two.items[0].url = ""
        self.result.markdown.pages[1].markdown = "![Chart](figure-b.png)"
        self.download.side_effect = [b"page one figure", b"page two figure"]

        manifest, _ = ingest_pdf(self.pdf, self.output)
        first, second = json.loads(manifest.read_text(encoding="utf-8"))["pages"]
        first_figure, = first["figures"]
        second_figure, = second["figures"]
        self.assertEqual((manifest.parent / first_figure["path"]).read_bytes(), b"page one figure")
        self.assertEqual((manifest.parent / second_figure["path"]).read_bytes(), b"page two figure")
        self.assertEqual(
            (manifest.parent / second["markdown_path"]).read_text(encoding="utf-8"),
            f"![Chart]({second_figure['path']})",
        )

    def test_unlinked_image_warns_and_preserves_page_text(self):
        self.result.items.pages[1].items[0].url = None

        with self.assertLogs("modelmuse.ingest", level="WARNING") as logged:
            manifest, _ = ingest_pdf(self.pdf, self.output)

        first = json.loads(manifest.read_text(encoding="utf-8"))["pages"][0]
        self.assertIn("page 1 without a saved file reference", logged.output[0])
        self.assertEqual(first["figures"], [])
        self.assertEqual((manifest.parent / first["markdown_path"]).read_text(encoding="utf-8"), "# First page")
        self.download.assert_called_once_with("https://example.invalid/figure-b.png")

    def test_failed_download_leaves_no_reusable_manifest(self):
        self.download.side_effect = [b"the first figure", OSError("download failed")]
        with self.assertRaisesRegex(IngestionError, "figure-b.png on page 2"):
            ingest_pdf(self.pdf, self.output)
        self.assertEqual(list(self.output.glob("*/manifest.json")), [])

    def test_failed_page_reports_source_page(self):
        self.result.markdown.pages[1] = Record(page_number=2, success=False)
        with self.assertRaisesRegex(IngestionError, "page 2"):
            ingest_pdf(self.pdf, self.output)
        self.assertEqual(list(self.output.glob("*/manifest.json")), [])
