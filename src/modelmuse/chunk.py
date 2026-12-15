from __future__ import annotations

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Iterator

if TYPE_CHECKING:
    from tokenizers import Tokenizer


TOKENIZER_MODEL = "BAAI/bge-small-en-v1.5"
TOKENIZER_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
MAX_TOKENS = 512
OVERLAP = 50
PARAGRAPH_LOOKBACK = 64
PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")


class ChunkingError(Exception):
    """The parsed document could not be turned into chunks."""


@dataclass(frozen=True)
class ChunkStats:
    path: Path
    count: int
    total_tokens: int
    max_tokens: int


def load_tokenizer() -> Tokenizer:
    """Load the pinned BGE tokenizer without loading model weights."""
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise ChunkingError("Install the project dependencies before chunking.") from exc

    try:
        tokenizer = Tokenizer.from_pretrained(TOKENIZER_MODEL, revision=TOKENIZER_REVISION)
    except Exception as exc:
        raise ChunkingError(
            f"Could not load the {TOKENIZER_MODEL} tokenizer. "
            "Check that Hugging Face is reachable or the tokenizer is cached."
        ) from exc

    # Counting must see the entire slice, including any tokens above the limit.
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def chunk_page(markdown: str, tokenizer: Tokenizer) -> Iterator[tuple[str, int]]:
    """Yield slices of one page and their full token counts in source order."""
    if not markdown.strip():
        return

    special_tokens = len(tokenizer.encode("", add_special_tokens=True).ids)
    content_limit = MAX_TOKENS - special_tokens
    offsets = tokenizer.encode(markdown, add_special_tokens=False).offsets
    token_total = len(offsets)
    start = 0

    while start < token_total:
        end = min(start + content_limit, token_total)
        if end < token_total:
            # Search the gaps between tokens for the closest preceding paragraph break.
            earliest = max(start + 1, end - PARAGRAPH_LOOKBACK)
            for boundary in range(end, earliest - 1, -1):
                gap = markdown[offsets[boundary - 1][1]:offsets[boundary][0]]
                if PARAGRAPH_BREAK.search(gap):
                    end = boundary
                    break

        # Offsets let us preserve the source text, punctuation, and Markdown formatting.
        char_start = offsets[start][0] if start else 0
        while end > start:
            char_end = offsets[end][0] if end < token_total else len(markdown)
            text = markdown[char_start:char_end]
            token_count = len(tokenizer.encode(text, add_special_tokens=True).ids)
            if token_count <= MAX_TOKENS:
                break
            end -= 1
        else:
            raise ChunkingError("Could not fit a source token within the BGE input limit.")

        yield text, token_count
        if end == token_total:
            break
        start = max(start + 1, end - OVERLAP)


def _read_manifest(manifest: Path) -> tuple[str, list[tuple[int, str]]]:
    """Read the document ID and ordered page references produced by ingestion."""
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        document_id = data["document_id"]
        pages = [(page["page_number"], page["markdown_path"]) for page in data["pages"]]
        if not isinstance(document_id, str) or not document_id:
            raise ValueError("missing document ID")
        for number, path in pages:
            if type(number) is not int or number < 1 or not isinstance(path, str) or not path:
                raise ValueError("invalid page reference")
        if len({number for number, _ in pages}) != len(pages):
            raise ValueError("duplicate page numbers")
    except (KeyError, TypeError, ValueError) as exc:
        raise ChunkingError(f"Invalid ingestion manifest: {manifest}") from exc
    return document_id, sorted(pages)


def chunk_bundle(manifest: Path, tokenizer: Tokenizer) -> ChunkStats:
    """Write page chunks as JSON Lines and publish the file after all pages succeed."""
    document_id, pages = _read_manifest(manifest)
    bundle = manifest.parent.resolve()
    output = manifest.with_name("chunks.jsonl")
    count = total_tokens = max_tokens = 0

    # Stage beside the manifest so the final replace happens on the same filesystem.
    with TemporaryDirectory(dir=bundle, prefix=".chunks-") as temporary:
        staged_path = Path(temporary) / output.name
        with staged_path.open("w", encoding="utf-8", newline="\n") as staged:
            for number, relative in pages:
                markdown_path = (bundle / relative).resolve()
                if not markdown_path.is_relative_to(bundle):
                    raise ChunkingError(f"Markdown for page {number} is outside the bundle: {relative}")
                try:
                    markdown = markdown_path.read_text(encoding="utf-8")
                except (OSError, UnicodeError) as exc:
                    raise ChunkingError(f"Could not read Markdown for page {number}: {markdown_path}") from exc

                for index, (text, token_count) in enumerate(chunk_page(markdown, tokenizer)):
                    # Include both the source location and text in the reproducible ID.
                    identity = json.dumps([document_id, number, index, text], ensure_ascii=False)
                    record = {
                        "chunk_id": sha256(identity.encode("utf-8")).hexdigest(),
                        "document_id": document_id,
                        "page_number": number,
                        "chunk_index": index,
                        "text": text,
                        "token_count": token_count,
                    }
                    staged.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += 1
                    total_tokens += token_count
                    max_tokens = max(max_tokens, token_count)

        staged_path.replace(output)

    return ChunkStats(output, count, total_tokens, max_tokens)
