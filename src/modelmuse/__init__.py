import argparse
import sys
from pathlib import Path
from time import perf_counter

from .chunk import ChunkingError, chunk_bundle, load_tokenizer
from .ingest import IngestionError, ingest_pdf


def main() -> int:
    """Read CLI arguments and run the requested document processing step."""
    parser = argparse.ArgumentParser(prog="modelmuse")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="Parse a PDF into Markdown and figures")
    ingest.add_argument("pdf", type=Path)
    ingest.add_argument("--output-dir", type=Path, default=Path("data/parsed"))
    chunk = commands.add_parser("chunk", help="Split parsed page Markdown into text chunks")
    chunk.add_argument("manifest", type=Path, help="Path to the ingestion manifest.json")
    args = parser.parse_args()

    if args.command == "chunk":
        return _run_chunk(args.manifest)

    start = perf_counter()
    try:
        manifest, cache_hit = ingest_pdf(args.pdf, args.output_dir)
    except (IngestionError, OSError) as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1

    action = "Reused" if cache_hit else "Created"
    print(f"{action} {manifest} ({perf_counter() - start:.2f}s)")
    return 0


def _run_chunk(manifest: Path) -> int:
    """Time tokenizer setup separately from document processing."""
    start = perf_counter()
    try:
        tokenizer = load_tokenizer()
        ready = perf_counter()
        stats = chunk_bundle(manifest, tokenizer)
    except (ChunkingError, OSError) as exc:
        print(f"Chunking failed: {exc}", file=sys.stderr)
        return 1

    elapsed = perf_counter() - ready
    rate = stats.count / elapsed if elapsed else 0
    average = stats.total_tokens / stats.count if stats.count else 0
    print(f"Created {stats.path} ({stats.count} chunks)")
    print(f"Tokenizer: {ready - start:.2f}s | Chunking: {elapsed:.2f}s ({rate:.1f} chunks/s)")
    print(f"Tokens per chunk: {average:.1f} average, {stats.max_tokens} max")
    return 0
