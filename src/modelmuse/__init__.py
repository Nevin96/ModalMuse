import argparse
import sys
from pathlib import Path
from time import perf_counter

from .ingest import IngestionError, ingest_pdf


def main() -> int:
    """Read CLI arguments, run ingestion, and report the result and elapsed time."""
    parser = argparse.ArgumentParser(prog="modelmuse")
    commands = parser.add_subparsers(required=True)
    ingest = commands.add_parser("ingest", help="Parse a PDF into Markdown and figures")
    ingest.add_argument("pdf", type=Path)
    ingest.add_argument("--output-dir", type=Path, default=Path("data/parsed"))
    args = parser.parse_args()

    start = perf_counter()
    try:
        manifest, cache_hit = ingest_pdf(args.pdf, args.output_dir)
    except (IngestionError, OSError) as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1

    action = "Reused" if cache_hit else "Created"
    print(f"{action} {manifest} ({perf_counter() - start:.2f}s)")
    return 0
