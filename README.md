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

## Index and search with Qdrant

Start both services and index the saved vectors once. Indexing reads `embeddings.jsonl` beside `CHUNKS` or accepts `--embeddings PATH`. Only questions need Infinity at search time.

```powershell
docker compose up -d infinity qdrant
uv run modelmuse index
$questionText = "How does a mobile robot localize itself while building a map?"
uv run modelmuse search $questionText --backend local --top-k 5
uv run modelmuse search $questionText --backend qdrant --top-k 5
```

Qdrant stores one 384-dimensional cosine vector per passage in `modelmuse_bge_small_en_v1_5`. Its Docker volume persists across restarts. A stable UUID derived from the chunk ID lets you rerun indexing after an interruption. Each batch of up to 64 points becomes searchable when its write completes. Finish indexing before comparing results. This exercise assumes a single bundle. Importing another bundle adds its chunks to the same collection, and earlier chunks remain searchable.

Open the [local Qdrant dashboard](http://127.0.0.1:6333/dashboard) and browse the collection's points. Match the payload's `chunk_id` to the CLI result. Use `document_id` to identify the bundle in its manifest and `page_number` to locate the passage in the original PDF.

### Exact search comparison

Qdrant scores every vector in exact mode. Compare the ranked chunk IDs, allowing tied scores to swap positions. The Qdrant timer includes the local HTTP round trip and payload decoding. The local timer includes opening and parsing the JSON Lines file. Both exclude question embedding.

One run on the 28-passage Mobile Robots bundle reused each question vector across both searches. All five IDs matched in order for each question. The largest absolute score difference was below 0.000001.

| Question | First page | Embedding | Local scan | Qdrant request |
| --- | ---: | ---: | ---: | ---: |
| What are the three types of ground robots classified by locomotion? | 12 | 281 ms | 6.07 ms | 42.41 ms |
| How does a mobile robot localize itself while building a map? | 26 | 29 ms | 5.67 ms | 31.33 ms |
| How does the potential fields method avoid obstacles while planning a path? | 27 | 16 ms | 5.61 ms | 24.71 ms |

These are individual observations on one small PDF. Use repeated queries and larger collections to measure how retrieval time changes with corpus size.
