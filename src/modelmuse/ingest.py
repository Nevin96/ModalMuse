from __future__ import annotations

import json
import logging
import re
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Iterator
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen

if TYPE_CHECKING:
    from llama_cloud.types.parsing_get_response import ParsingGetResponse


PARSE_SETTINGS = {
    "tier": "agentic",
    "version": "latest",
    "output_options": {
        "images_to_save": ["layout"],
        "markdown": {"inline_images": True},
    },
    "expand": ["markdown", "items", "images_content_metadata"],
}
BUNDLE_VERSION = 1
LOGGER = logging.getLogger(__name__)
MARKDOWN_IMAGE = re.compile(r"(!\[[^\]\n]*\]\([^\S\n]*)(<[^>\n]+>|[^\s)]+)")


class IngestionError(Exception):
    """The PDF could not be parsed into a complete bundle."""


def _parse_pdf(name: str, data: bytes) -> ParsingGetResponse:
    """Upload the PDF and wait for LlamaParse to return its page and figure data."""
    try:
        from dotenv import load_dotenv
        from llama_cloud import APIError, LlamaCloud, LlamaCloudError, PollingError, PollingTimeoutError
    except ModuleNotFoundError as exc:
        raise IngestionError("Install the project dependencies before parsing a PDF.") from exc

    # Load local settings only when a cache miss requires a cloud request.
    # The SDK reads LLAMA_CLOUD_API_KEY from the process environment.
    load_dotenv(Path.cwd() / ".env", override=False, interpolate=False, encoding="utf-8-sig")
    try:
        client = LlamaCloud()
    except LlamaCloudError as exc:
        raise IngestionError("Set LLAMA_CLOUD_API_KEY in .env or in your shell.") from exc

    try:
        with client:
            # The upload returns a file ID. The SDK uses it to start and poll the parse job.
            uploaded = client.files.create(
                file=(name, data, "application/pdf"), purpose="parse"
            )
            result = client.parsing.parse(file_id=uploaded.id, **PARSE_SETTINGS)
    except APIError as exc:
        status = getattr(exc, "status_code", None)
        detail = f"HTTP {status}" if status else type(exc).__name__
        raise IngestionError(f"LlamaParse request failed ({detail}).") from exc
    except (PollingError, PollingTimeoutError) as exc:
        raise IngestionError(f"LlamaParse job did not complete ({type(exc).__name__}).") from exc

    if result.job.status != "COMPLETED":
        raise IngestionError(f"LlamaParse job {result.job.id} ended as {result.job.status}.")
    return result


def _download_figure(url: str) -> bytes:
    """Fetch figure bytes using the temporary HTTPS URL returned by LlamaParse."""
    if urlsplit(url).scheme != "https":
        raise ValueError("Expected an HTTPS download URL.")
    with urlopen(url, timeout=30) as response:
        return response.read()


def _figure_filename(reference: str) -> str:
    """Extract the asset name from a Parse filename or URL."""
    return PurePosixPath(unquote(urlsplit(reference.strip("<>")).path)).name


def _layout_figure_names(items) -> Iterator[str | None]:
    """Read figure filenames from item URLs and saved layout regions."""
    for item in items:
        # A region can name a saved crop even when the image item has no URL.
        names = [
            box.image_filename
            for box in (getattr(item, "bbox", None) or [])
            if getattr(box, "image_filename", None)
        ]
        if item.type == "image":
            name = _figure_filename(getattr(item, "url", None) or "")
            if name:
                names.insert(0, name)
            if not names:
                yield None
        yield from names
        yield from _layout_figure_names(getattr(item, "items", None) or [])


def _link_local_figures(markdown: str, figures: dict[str, dict[str, str]]) -> str:
    """Replace saved figure destinations with paths relative to the page file."""

    def replace(match: re.Match[str]) -> str:
        figure = figures.get(_figure_filename(match[2]))
        return f"{match[1]}{figure['path']}" if figure else match[0]

    return MARKDOWN_IMAGE.sub(replace, markdown)


def _has_complete_bundle(manifest: Path, identity: dict) -> bool:
    """Check that the cache matches the PDF and settings and has every artifact."""
    try:
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if any(saved[field] != value for field, value in identity.items()):
            return False
        pages = saved["pages"]
        paths = [page["markdown_path"] for page in pages]
        paths.extend(figure["path"] for page in pages for figure in page["figures"])
        return bool(pages) and all((manifest.parent / p).is_file() for p in paths)
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return False


def ingest_pdf(pdf: Path, output_dir: Path) -> tuple[Path, bool]:
    """Save page Markdown and figures, then return the manifest path and cache status."""
    if pdf.suffix.lower() != ".pdf" or not pdf.is_file():
        raise IngestionError(f"Expected an existing PDF file: {pdf}")

    data = pdf.read_bytes()
    if not data.startswith(b"%PDF-"):
        raise IngestionError(f"File does not have a PDF header: {pdf}")

    # Identify a bundle by file contents and parser settings so renames reuse it.
    identity = {
        "bundle_version": BUNDLE_VERSION,
        "document_id": sha256(data).hexdigest(),
        "parser_settings": PARSE_SETTINGS,
    }
    bundle_key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    bundle = output_dir / bundle_key
    manifest = bundle / "manifest.json"
    if _has_complete_bundle(manifest, identity):
        return manifest, True

    parsed = _parse_pdf(pdf.name, data)
    if not parsed.markdown or not parsed.markdown.pages or not parsed.items:
        raise IngestionError("LlamaParse returned no page Markdown or structured items.")

    # Join the two parser outputs by source page number to preserve citation provenance.
    item_pages = {page.page_number: page for page in parsed.items.pages}
    markdown_pages = {page.page_number: page for page in parsed.markdown.pages}
    missing_pages = item_pages.keys() ^ markdown_pages.keys()
    if missing_pages:
        number = min(missing_pages)
        raise IngestionError(f"LlamaParse could not produce complete output for page {number}.")
    images = parsed.images_content_metadata
    downloads = {image.filename: image for image in images.images} if images else {}
    figure_paths: dict[str, str] = {}
    saved_figures: dict[str, dict[str, str]] = {}
    pages = []

    bundle.mkdir(parents=True, exist_ok=True)
    manifest.unlink(missing_ok=True)
    for number, page in sorted(markdown_pages.items()):
        item_page = item_pages[number]
        if not page.success or not item_page.success:
            raise IngestionError(f"LlamaParse could not produce complete output for page {number}.")

        layout_names = list(_layout_figure_names(item_page.items))
        markdown_names = [_figure_filename(match[2]) for match in MARKDOWN_IMAGE.finditer(page.markdown)]
        markdown_names = [name for name in markdown_names if name in downloads]
        if None in layout_names and not markdown_names:
            LOGGER.warning("LlamaParse detected an image on page %d without a saved file reference.", number)

        # A filename from this page can be joined to the job-wide download list.
        page_figures: dict[str, dict[str, str]] = {}
        for name in dict.fromkeys([*layout_names, *markdown_names]):
            if name is None:
                continue
            image = downloads.get(name)
            if image is None or not image.presigned_url:
                LOGGER.warning("LlamaParse provided no download for figure %s on page %d.", name, number)
                continue
            if name not in saved_figures:
                try:
                    content = _download_figure(image.presigned_url)
                except (OSError, HTTPException, ValueError) as exc:
                    raise IngestionError(f"Could not download figure {name} on page {number}.") from exc
                if not content:
                    raise IngestionError(f"Empty download for figure {name} on page {number}.")

                # Identical image bytes share a file while each page keeps its reference.
                digest = sha256(content).hexdigest()
                if digest not in figure_paths:
                    suffix = PurePosixPath(name).suffix.lower()
                    if not suffix[1:].isalnum():
                        suffix = ""
                    relative = f"figures/{digest}{suffix}"
                    (bundle / "figures").mkdir(exist_ok=True)
                    (bundle / relative).write_bytes(content)
                    figure_paths[digest] = relative
                saved_figures[name] = {"sha256": digest, "path": figure_paths[digest]}
            page_figures[name] = saved_figures[name]

        markdown_path = f"page-{number:04}.md"
        (bundle / markdown_path).write_text(
            _link_local_figures(page.markdown, page_figures), encoding="utf-8"
        )
        pages.append({
            "page_number": number,
            "markdown_path": markdown_path,
            "figures": list(page_figures.values()),
        })

    # Publish the manifest only after all of its files are available.
    staged = manifest.with_suffix(".tmp")
    staged.write_text(json.dumps({**identity, "pages": pages}, indent=2) + "\n", encoding="utf-8")
    staged.replace(manifest)
    return manifest, False
