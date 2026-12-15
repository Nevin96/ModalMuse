# ModelMuse

ModelMuse starts by turning one PDF into artifacts that retrieval can cite later.

Set `LLAMA_CLOUD_API_KEY` in the `.env` file next to `pyproject.toml`.

```dotenv
LLAMA_CLOUD_API_KEY=your-key-here
```

A key already set in your shell takes precedence. From the project directory, run:

```powershell
uv run modelmuse ingest .\sample.pdf
```

Use a public or synthetic PDF for the first run. The command sends the PDF to LlamaParse and saves the result in `data/parsed/` by default. Use `--output-dir` to choose another location.

Open the printed `manifest.json` path to see the source page number, Markdown file, and figure references for each page. Run the same command again to see `Reused` and compare the elapsed times. SHA-256 keys the bundle by PDF content and parse settings. Two pages can point to the same figure file if it contains identical bytes.

Run the offline tests with `uv run python -m unittest discover -s tests`. To check the live parser, try a page of selectable text, a scanned page, and a PDF with a chart. Compare the Markdown reading order and figure page numbers with the original PDFs.

## Chunk parsed pages

Pass the manifest path printed by ingestion to the chunk command.

```powershell
uv run modelmuse chunk ".\data\parsed\<bundle-id>\manifest.json"
```

The command writes `chunks.jsonl` beside the manifest. Each record holds the passage text, token count, document ID, source page, and stable chunk ID. Chunks fit within 512 BGE tokens including special tokens. The splitter prefers paragraph breaks near the limit and carries roughly 50 content tokens into the next chunk.

The first run may download the tokenizer from Hugging Face. The command reports tokenizer setup time, chunking throughput, and average and maximum chunk size. Compare those numbers on two bundles and inspect neighboring records to see how the overlap works.
