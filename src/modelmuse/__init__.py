import argparse
import os
import sys
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

from . import qdrant
from .chunk import ChunkingError, chunk_bundle, load_tokenizer
from .embed import DEFAULT_BATCH_SIZE, DEFAULT_ENDPOINT, EmbeddingError, check_similarity, embed_chunks
from .ingest import IngestionError, ingest_pdf
from .search import embed_question, search_local


def main() -> int:
    """Read CLI arguments and run the requested document processing step."""
    parser = argparse.ArgumentParser(prog="modelmuse")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="Parse a PDF into Markdown and figures")
    ingest.add_argument("pdf", type=Path)
    ingest.add_argument("--output-dir", type=Path, default=Path("data/parsed"))
    chunk = commands.add_parser("chunk", help="Split parsed page Markdown into text chunks")
    chunk.add_argument("manifest", type=Path, help="Path to the ingestion manifest.json")
    embed = commands.add_parser("embed", help="Embed all text chunks with local Infinity")
    embed.add_argument("chunks", nargs="?", type=Path, help="Path to chunks.jsonl (defaults to CHUNKS)")
    embed.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    embed.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    check = commands.add_parser("embed-check", help="Compare one passage with two questions")
    check.add_argument("chunks", nargs="?", type=Path, help="Path to chunks.jsonl (defaults to CHUNKS)")
    check.add_argument("question", help="Question relevant to the selected chunk")
    check.add_argument("unrelated", help="Unrelated question for comparison")
    check.add_argument("--chunk-id", help="Chunk to compare (default: first chunk)")
    check.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    index = commands.add_parser("index", help="Upload saved passage vectors to local Qdrant")
    index.add_argument("--embeddings", type=Path, help="Path to embeddings.jsonl (defaults to beside CHUNKS)")
    search = commands.add_parser("search", help="Rank saved passages by exact cosine similarity")
    search.add_argument("--backend", choices=("local", "qdrant"), default="local")
    search.add_argument("question")
    search.add_argument("--embeddings", type=Path, help="Path to embeddings.jsonl (defaults to beside CHUNKS)")
    search.add_argument("--top-k", type=int, default=5)
    search.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    args = parser.parse_args()

    if args.command == "chunk":
        return _run_chunk(args.manifest)
    if args.command in {"embed", "embed-check"}:
        return _run_embedding(args)
    if args.command == "index":
        return _run_index(args)
    if args.command == "search":
        return _run_search(args)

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


def _configured_chunks() -> Path:
    load_dotenv(Path.cwd() / ".env", override=False, interpolate=False, encoding="utf-8-sig")
    configured_path = os.getenv("CHUNKS")
    if not configured_path or not configured_path.strip():
        raise EmbeddingError("Set CHUNKS in .env or pass an explicit input path.")
    return Path(configured_path)


def _run_index(args: argparse.Namespace) -> int:
    try:
        path = args.embeddings or _configured_chunks().with_name("embeddings.jsonl")
        start = perf_counter()
        with qdrant.connect() as client:
            count = qdrant.index_embeddings(client, path)
        print(f"Upserted {count} rows into {qdrant.COLLECTION} ({perf_counter() - start:.2f}s)")
    except (EmbeddingError, OSError, UnicodeError) as exc:
        print(f"Indexing failed: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_search(args: argparse.Namespace) -> int:
    try:
        if args.top_k < 1:
            raise EmbeddingError("Top-k must be at least 1.")
        if args.backend == "qdrant" and args.embeddings is not None:
            raise EmbeddingError("Use --embeddings with index or local search.")
        if args.backend == "local":
            path = args.embeddings or _configured_chunks().with_name("embeddings.jsonl")
        start = perf_counter()
        query = embed_question(args.question, args.endpoint)
        embedding_time = perf_counter() - start
        if args.backend == "qdrant":
            with qdrant.connect() as client:
                qdrant.check_collection(client)
                ready = perf_counter()
                hits = qdrant.search_qdrant(client, query, args.top_k)
                elapsed = perf_counter() - ready
            timing = "Qdrant request"
        else:
            ready = perf_counter()
            hits = search_local(path, query, args.top_k)
            elapsed = perf_counter() - ready
            timing = "Scan and ranking"
        for rank, hit in enumerate(hits, start=1):
            print(f"{rank}. Cosine {hit.score:.4f} | Page {hit.page_number} | Chunk {hit.chunk_id}")
            # Redirected Windows output can use a legacy code page that lacks PDF symbols.
            try:
                print(hit.text, end="\n\n")
            except UnicodeEncodeError:
                print(hit.text.encode(sys.stdout.encoding, errors="replace").decode(sys.stdout.encoding), end="\n\n")
        print(f"Query embedding: {embedding_time:.3f}s | {timing}: {elapsed:.3f}s")
    except (EmbeddingError, OSError, UnicodeError) as exc:
        print(f"Search failed: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_embedding(args: argparse.Namespace) -> int:
    """Run the comparison or write a complete batch of document embeddings."""
    try:
        chunks = args.chunks or _configured_chunks()

        if args.command == "embed-check":
            chunk, relevant, unrelated = check_similarity(
                chunks, args.question, args.unrelated, args.endpoint, args.chunk_id
            )
            print(f"Chunk {chunk['chunk_id']} (page {chunk['page_number']})")
            print(f"Cosine similarity: relevant {relevant:.4f} | unrelated {unrelated:.4f}")
        else:
            start = perf_counter()
            output, count = embed_chunks(chunks, args.endpoint, args.batch_size)
            elapsed = perf_counter() - start
            print(f"Created {output} ({count} embeddings, {elapsed:.2f}s, {count / elapsed:.1f} chunks/s)")
    except (EmbeddingError, OSError, UnicodeError) as exc:
        print(f"Embedding failed: {exc}", file=sys.stderr)
        return 1
    return 0
