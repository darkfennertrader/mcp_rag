MCP RAG
=======

Overview
- FastAPI server exposes metadata ingest, sources ingest, query stub, and metadata fetch endpoints.
- Streamlit client drives ingest/query; webhook sidecar buffers callbacks and serves SSE for job progress.
- Ingest supports PDF and website sources. Dense embeddings follow manifest > env > stub; when model+API key are provided, OpenAI is used; otherwise a deterministic stub is used. Sparse vectors use FastEmbed when enabled, with stub fallback.

Services (docker-compose)
- `server`: FastAPI at `${SERVER_HOST}:${SERVER_PORT}` (default 0.0.0.0:8000).
- `client`: Streamlit UI at `${CLIENT_HOST}:${CLIENT_PORT}` (default 0.0.0.0:8501) with `API_BASE_URL` pointed at `http://server:${SERVER_PORT}/api` in Compose.
- `webhook`: FastAPI + Streamlit debug UI at `${WEBHOOK_PORT}` / `${WEBHOOK_UI_PORT:-8502}`.
- `qdrant`: vector store (HTTP 6333) persisted to `qdrant_storage` volume.
- `redis`: optional backing store (metadata/hash/job/webhook) persisted to `redis_data` volume.
- Shared volume mounts `./src` and `METADATA_HOST_PATH` into containers so edits and uploaded PDFs/configs are visible to all services.

Setup
- Local (without containers): `uv sync --frozen`, then `uv run uvicorn src.server.api:app --host 0.0.0.0 --port 8000 --reload`.
- Compose (recommended): `docker compose up --build` (uses `.env`). Healthchecks wait for `/api/health` and `/health` on webhook. The Dockerfile uses `python:3.13-slim-bookworm` and installs CUDA 12.4 runtime libs (`cuda-cudart-12-4`, `libcublas-12-4`, `libcurand-12-4`, `libcufft-12-4`, `libcudnn9-cuda-12`) with `LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu` so FastEmbed/onnxruntime-gpu can use the GPU.
- Helpful Compose commands:
  - Status: `docker compose ps`
  - Logs: `docker compose logs -f server` (or `client`/`webhook`/`qdrant`)
  - Shell: `docker compose exec server bash`
  - API health (in network): `docker compose exec server curl -s http://server:${SERVER_PORT}/api/health`
  - Qdrant list (in network): `docker compose exec server curl -s http://qdrant:${QDRANT_PORT}/collections`

Configuration
- `METADATA_ROOT` defaults to `artifacts/uploads`; metadata snapshots live under `METADATA_ROOT/topics/{topic}/metadata.json` with hashes in `metadata.hash` and per-source hashes in `sources.hash.json`.
- Env knobs (see `.env`, also passed into Compose):
  - Backends: `METADATA_STORE=fs|redis` (fs default in code; Compose sets redis), `JOB_STORE_BACKEND=memory|redis`, `WEBHOOK_STORE_BACKEND=memory|redis`, `REDIS_URL`.
  - Qdrant: `QDRANT_HOST`/`QDRANT_PORT` or `QDRANT_URL`, optional `QDRANT_COLLECTION_PREFIX`.
  - Ingest parallelism/retries: `SOURCE_INGEST_CONCURRENCY` (default 4, bounded by shard_number), `SOURCE_INGEST_MAX_RETRIES` (default 3).
  - Hybrid vectors: `ENABLE_SPARSE` (default true), `SPARSE_PROVIDER` (fastembed), `SPARSE_MODEL` (default `BAAI/bge-small-en-v1.5` unless overridden).
  - Dense embeddings: `EMBEDDING_MODEL` (fallback when manifest omits `dense_model`), `EMBEDDING_API_KEY` (or `OPENAI_API_KEY`), and optional `EMBEDDING_BASE_URL` (defaults to OpenAI v1 embeddings endpoint). Manifest `features.embedding.api_key` / `base_url` override env. If both model and key resolve to stub/empty, dense vectors use the deterministic stub with a terminal warning.
  - Metadata labeler: `ENABLE_METADATA_LABELER` (default true), `METADATA_LABELER_MODEL` (default `stub` in code; `.env` sets `gpt-5.1`), `METADATA_LABELER_API_KEY` (required when labeler enabled and not using stub).
  - Paths: `METADATA_HOST_PATH`/`METADATA_CONTAINER_PATH`/`PDFS_HOST_PATH` control where configs/PDFs are read from.

Ingest workflow (YAML/JSON manifest)
- Required top-level keys: `metadata` and `sources`.
- `metadata.corpus.source_type` is optional and can act as a default; each source can set its own `doc_type` (`pdf|website|repo`, repo not implemented). Mixed `doc_type` values are allowed in one manifest and land in the same collection when their configs match the stored metadata. The dispatcher routes per source by `doc_type`; payloads include `doc_type` for query-time filtering.
- `sources` items need `id` plus either `path` (resolved relative to config dir, `PDFS_HOST_PATH`, or `METADATA_ROOT`) or `uri` (HTTP(S) fetch).
- Optional `verbosity`: `quiet|normal|verbose` controls webhook chatter (default `normal`).
- Order of operations:
  1) Call `POST /api/metadata_ingest` with `config` or `config_path` (relative to `METADATA_ROOT`). Computes metadata-only hash (version/job/corpus/features) and persists snapshot + hash. If hash unchanged, returns `accepted=false` and emits a termination event.
  2) Call `POST /api/sources_ingest` with the same config. It reloads stored metadata, validates the hash, and then processes sources.
- Hashing and skip behavior:
  - Metadata hash ignores `query_phase`; it covers only metadata fields.
  - Source “effective hash” = SHA256(content) + SHA256 of a config fingerprint (chunk sizes, embed dim/model, sparse on/off, labeler on/off, labeler model). Any change to those knobs forces reingest.
  - If all sources hash the same as the registry, the job short-circuits with `accepted=false, message="sources unchanged; nothing ingested"`.
- Collection lifecycle:
  - On metadata change (and existing hash), Qdrant collection is dropped before ingest and per-source hashes are reset.
  - If sources were removed since last run, their points are deleted before ingest continues.

Source processing (PDF)
- Fetch PDF from path or URL, extract text via `pypdf` (required dependency).
- Chunk via whitespace using `features.chunking.max_tokens` / `overlap_tokens` (defaults 800/200).
- Dense embedding priority: manifest > env > stub. If `features.embedding.dense_model` is provided, it is used; otherwise falls back to `EMBEDDING_MODEL` env, else `stub` with a terminal warning. API base URL/key also prefer manifest (`features.embedding.base_url`/`api_key`) then env (`EMBEDDING_BASE_URL`/`EMBEDDING_API_KEY` or `OPENAI_API_KEY`). Stub path logs a warning; OpenAI path uses the configured model and returns real embeddings. Embed dim is inferred from `features.embedding.dim` or model (3072 for `text-embedding-3-large`, 1536 for `text-embedding-3-small`/`text-embedding-ada-002`, else 256).
- Sparse embedding (optional) uses FastEmbed when `enable_sparse` is true; otherwise falls back to a deterministic stub sparse vector.
- Metadata labeler:
  - Enabled by default; uses stub labeling when model is `stub` or no API key.
  - When enabled with a real model/key, chunks are labeled via OpenAI (`METADATA_LABELER_MODEL`, defaults to `gpt-5.1` in `.env`).
  - Label outputs (`service`, `domain`, `family`, optional `doc_type`/`version`/`language`) are stored per chunk and sent to Qdrant payloads.
- Upsert to Qdrant using a multi-vector schema: `{dense: [...], sparse: {...}}` when sparse enabled. Collections are ensured once up front to avoid racey creation.

Source processing (Website)
- Uses the strategy-based scraper under `src/server/scraping` (static/Playwright hybrid). Per-source knobs come from the manifest `manual_metadata` (`start_url`, `depth`, `link_selection_hint`, `cleaning_hint`, `max_links_per_page`, `max_pages`, `same_domain`, optional `mode`); env defaults (`SCRAPE_DEFAULT_*`, `SCRAPE_TIMEOUT_SECONDS`) only apply when fields are missing.
- Strategy selection is by `start_url` domain matched against `STRATEGIES` in `scraping/site_configs.py` (falls back to `default`); hooks (`mutate_config`, `filter_candidates`, `prep_page`) are honored. If Playwright is unavailable, the source fails.
- Scraping/cleaning runs via `asyncio.to_thread` with a 60s timeout to avoid blocking the ingest event loop; multiple website sources still honor the ingest semaphore.
- Effective hashes now include the scrape config fingerprint (manifest values + strategy-mutated runtime config) so any manifest change for that source forces reingest; unchanged sources on other domains remain cached.
- Cleaned pages are concatenated with URL markers and then chunked/embedded/labeled/upserted identically to PDFs. Webhook events include strategy name, start_url, and fetch stats.

Retries, progress, and events
- Per-source retries up to `SOURCE_INGEST_MAX_RETRIES`; fatal sparse/ImportError errors abort retries.
- Concurrency = `min(metadata.corpus.shard_number, SOURCE_INGEST_CONCURRENCY)`.
- Webhook events fire on start/skip/retry/failure/completion. Job/sources status is also available via `/api/ingest/{job_id}/status`.

Webhook events (envelope)
- All events follow a stable envelope: `schema_version`, `event_id`, `seq`, `job_id`, `source_id` (optional), `phase`, `stage`, `severity`, `verbosity`, `timestamp`, `accepted`, `message`, `type`, `details`.
- Example:
```json
{
  "schema_version": "1.0",
  "event_id": "f3e1e3...",
  "seq": 5,
  "job_id": "sources-123",
  "source_id": "kemet-base",
  "phase": "sources",
  "stage": "processing",
  "severity": "info",
  "verbosity": "normal",
  "timestamp": "2025-01-01T00:00:00Z",
  "accepted": true,
  "message": "dense embedding started",
  "type": "source.dense_embedding_started",
  "details": {"chunks": 24}
}
```

Endpoints
- `POST /api/metadata_ingest` — persist metadata snapshot + hash (no sources).
- `POST /api/sources_ingest` — ingest sources using stored metadata; fails if metadata missing or hash mismatch.
- `GET /api/ingest/{job_id}/status` — read ingest status.
- `GET /api/metadata/{topic}` — fetch stored metadata + hash.
- `GET /api/get_topics` — list topics + hashes.
- Admin: `/api/metadata` (DELETE all), `/api/metadata/{topic}` (DELETE one), `/api/admin/redis/reset`, `/api/admin/qdrant/reset`, `/api/admin/qdrant/collection/{collection_name}`, `/api/admin/qdrant/collections`.
- Query stub: `POST /api/query` (returns a generated job id; no retrieval pipeline yet).
- Webhook sidecar: `POST /webhook`, `GET /jobs/{job_id}`, `GET /events/{job_id}` (SSE); set `WEBHOOK_STORE_BACKEND=redis` for shared buffering across processes.

Examples (from repo root, Compose defaults)
- Mixed (single collection, PDF + website sources):
```bash
curl -X POST http://localhost:8000/api/metadata_ingest \
  -H "Content-Type: application/json" \
  -d '{"config_path":"topics/boardgames/config_all_sources.yml","callback_url":"http://webhook:8100/webhook"}'

curl -X POST http://localhost:8000/api/sources_ingest \
  -H "Content-Type: application/json" \
  -d '{"config_path":"topics/boardgames/config_all_sources.yml","callback_url":"http://webhook:8100/webhook"}'
```
- If running everything locally (no Compose), change callback to `http://localhost:8100/webhook`.
- Watch events: `curl -N http://localhost:8100/events/<job_id>`

Client & debug UI
- Streamlit client: `uv run streamlit run src/client/app.py --server.address 0.0.0.0 --server.port 8501` (or via Compose).
- Webhook debug UI: `http://localhost:${WEBHOOK_UI_PORT:-8502}` shows recent jobs and live SSE stream with filters (phase/severity/job-vs-source/verbosity) and a JSON download button.

Adding a new website / customizing scraping
- Add a source entry in your manifest (`sources` list) with `doc_type: website` and populate `manual_metadata` keys: `start_url` (required), `depth`, `link_selection_hint`, `cleaning_hint`, `max_links_per_page`, `max_pages`, `same_domain`, optional `mode` (`auto|static|dynamic`), and optional `strategy_key` (defaults to `start_url` domain).
- Strategy selection is by `start_url` domain (or `strategy_key`) against `scraping/site_configs.py:STRATEGIES`; if no match, `default` is used. To customize behavior, add a new strategy class under `src/server/scraping/strategies/` and register an instance in `scraping/site_configs.py` (keys can be domains or any string you reference via `strategy_key`).
- Strategy hooks: `filter_candidates(current_url, candidates)` to prune links pre-LLM, `prep_page(page)` for Playwright actions (expand/scroll/click), and `mutate_config(cfg)` to adjust runtime knobs (e.g., force `mode="dynamic"`, cap depth/pages/links). Hooks are applied automatically when the strategy is selected.
- Defaults: env vars `SCRAPE_DEFAULT_*` and `SCRAPE_TIMEOUT_SECONDS` are used only when a manifest field is missing. Any manifest change for a website source (including strategy or hints) is included in the effective hash and forces reingest for that source.
- Run ingest as usual (`metadata_ingest` then `sources_ingest`); website scraping runs in threads under the same async semaphore and fails fast if Playwright is unavailable.

Notes and caveats
- PDF and website sources are implemented; repo ingestion is not available yet. Mixed manifests (pdf + website) are allowed and ingest into a single collection when metadata matches the stored snapshot for the topic. Each source carries `doc_type` in webhook details and Qdrant payloads; repo `doc_type` is still rejected.
- Ensure `pypdf` (PDF) and `beautifulsoup4` (website) and (if using sparse) `fastembed` are installed; missing deps cause ingest failures. GPU embedding requires the CUDA runtime libs above; the Dockerfile installs them. Provider logs show `providers=['CUDAExecutionProvider', 'CPUExecutionProvider']`; monitor `nvidia-smi` during ingest to confirm GPU use.
- `.env` contains sample API keys; rotate/remove before sharing.

Mixed ingest flow (one collection, mixed sources)
- Build a manifest with both PDFs and websites (see `topics/boardgames/config_all_sources.yml`), setting `doc_type` per source.
- Run `metadata_ingest` once with that manifest, then `sources_ingest` with the same manifest; the stored metadata snapshot must match or ingest will terminate with a metadata mismatch event.
- Dispatcher runs up to `min(shard_number, SOURCE_INGEST_CONCURRENCY)` sources concurrently across all types; per-source processing is sequential.
- Webhook events include `doc_type` in `details` (fetch/chunk/label/embed/sparse/upsert/completed) so the webhook UI shows which type each source is.
