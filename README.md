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

## Embed text with Infinity

Start the local CPU server from the project directory. Its first startup downloads the container image and BGE model. The model cache persists in a Docker volume.

```powershell
docker compose up -d infinity
docker compose logs -f infinity
```

Once Infinity is listening on port 7997, open your `chunks.jsonl` and write a question about the first passage. Compare it with an unrelated question using the same 384-dimensional BGE model. Cosine similarity measures how closely the two vectors point in the same direction. Use `--chunk-id` to select a different passage.

Set `CHUNKS` in the same `.env` file as your LlamaParse key. Replace `<bundle-id>` with your parsed bundle's folder name.

```dotenv
CHUNKS='.\data\parsed\<bundle-id>\chunks.jsonl'
```

Run both commands from the project directory. An explicit path immediately after `embed` or `embed-check` overrides the configured path for that run.

```powershell
uv run modelmuse embed-check "<question about the first passage>" "How do I bake sourdough?"
uv run modelmuse embed --batch-size 16
```

Expect the relevant question to score higher for a well-chosen example. The batch command reports throughput and writes `embeddings.jsonl` next to the input. Every row keeps its chunk ID, source page, and text alongside its vector. Both commands use the local Infinity `/embeddings` endpoint by default. The initial download fetches model files from Hugging Face, and the embedding requests send the passages to the local container.

## Search a PDF by meaning

With Infinity running, ask a question whose answer you can locate in the PDF.

```powershell
uv run modelmuse search "How does a robot avoid unexpected obstacles?" --top-k 5
```

Search reads `embeddings.jsonl` beside the configured `CHUNKS` file. Use `--embeddings PATH` to choose a different file or `--endpoint URL` to select the Infinity endpoint.

Infinity embeds the question once. The local search scans every passage, computes cosine similarity, and keeps the highest scores. Ties follow file order. Check the page number and passage text against the PDF and record the rank of the first passage that answers the question. The CLI reports query embedding time and scan time separately.
