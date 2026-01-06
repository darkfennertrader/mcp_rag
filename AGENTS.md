# Project Overview
FastAPI + Streamlit-based RAG ingestion sandbox. The server accepts metadata-only and sources-only ingest jobs, snapshots metadata/hashes to the filesystem or Redis, extracts text from PDFs or websites (strategy-based scraper using manifest-driven knobs), chunks and embeds content, and upserts vectors to Qdrant. A webhook sidecar buffers ingest events (REST + SSE) and a Streamlit debug UI visualizes job progress; the Streamlit client drives ingest/query flows against the API. Hybrid ingest supports dense + sparse vectors (sparse via FastEmbed or stub) and a metadata labeler (OpenAI by default, stub when unset). Mixed manifests (pdf + website) are supported in one collection; repo ingestion is planned. Dense embeddings follow manifest > env > stub precedence: `features.embedding.dense_model` (and optional `api_key`/`base_url`) override env (`EMBEDDING_MODEL`, `EMBEDDING_API_KEY`/`OPENAI_API_KEY`, `EMBEDDING_BASE_URL`); otherwise a deterministic stub is used with a terminal warning.

# Tech Stack
- Python 3.13 managed with uv (`pyproject.toml`/`uv.lock`). Dockerfile uses `python:3.13-slim-bookworm` and installs CUDA 12.4 runtime libs (`cuda-cudart-12-4`, `libcublas-12-4`, `libcurand-12-4`, `libcufft-12-4`, `libcudnn9-cuda-12`) with `LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu` so `fastembed-gpu`/`onnxruntime-gpu` can use GPU.
- FastAPI + Pydantic; httpx for outbound calls; redis.asyncio for optional backends.
- Streamlit for the client (`src/client`) and webhook debug UI.
- Qdrant 1.11.1 container for vector storage; Redis 7 container for optional metadata/hash/job/webhook stores.
- PDF ingestion via pypdf; website ingestion via httpx + BeautifulSoup; fastembed optional for sparse vectors; langgraph + OpenAI for labeler; graphviz for diagrams.

# Essential Commands
- Setup: `uv sync --frozen`.
- Local API: `uv run uvicorn src.server.api:app --host 0.0.0.0 --port 8000 --reload`.
- Webhook sidecar: `uv run uvicorn src.webhook.app:app --host 0.0.0.0 --port 8100 --reload`; debug UI: `uv run streamlit run src/webhook/debug_ui.py --server.address 0.0.0.0 --server.port 8502`.
- Client UI: `uv run streamlit run src/client/app.py --server.address 0.0.0.0 --server.port 8501` (set `API_BASE_URL`/`WEBHOOK_BASE_URL`).
- Docker Compose (server + client + webhook + qdrant + redis): `docker compose up --build` (uses `.env`; mounts `./src` and metadata volume into containers). Health checks hit `/api/health` and `/health`.
- Example ingest: call `/api/metadata_ingest` then `/api/sources_ingest` with the same config (see README curls). SSE at `/events/{job_id}` on the webhook.

# Directory Structure & Architecture
- `src/server`: FastAPI app (`api.py`) wiring to `ServerService`; ingest orchestration in `sources_service.py`; storage abstractions (`metadata_store.py`, `hash_registry.py`, `source_registry.py`, `job_store.py`) support FS or Redis; pipelines (`metadata_pipeline.py`, `ingest_pipeline.py`, dispatcher across `pdf_ingestor.py` / `web_ingestor.py` with shared helpers in `ingest_common.py`) handle hashing, fetch/extract/crawl/chunk/embed/label, and Qdrant upserts via `vector_store.py`; config in `config.py`.
- Website ingest is powered by `scraping` (strategy registry in `scraping/site_configs.py`, crawler/cleaner in `scraping/crawl.py` and friends). Source knobs come from manifest `manual_metadata` (`start_url`, `depth`, `link_selection_hint`, `cleaning_hint`, `max_links_per_page`, `max_pages`, `same_domain`, optional `mode`); env defaults `SCRAPE_DEFAULT_*` and `SCRAPE_TIMEOUT_SECONDS` only apply when missing. Strategies are keyed by `start_url` domain (fallback to `default`) and may mutate config or provide Playwright prep/link filters.
- `src/webhook`: FastAPI webhook receiver + SSE streamer (`app.py`); pluggable event stores (`store.py`), schemas (`schemas.py`); Streamlit debug UI (`debug_ui.py`).
- `src/client`: Streamlit UI for driving ingest/query.
- `artifacts/uploads`: default metadata root (`topics/{topic}/metadata.json`, hashes, sample `topics/boardgames/config_pdfs.yml` and PDFs); `artifacts/design/rag_general.py` diagram generator.
- Infra: `docker-compose.yml` wires services/volumes; `Dockerfile` builds uv-driven image.

# Code Style & Conventions
- Prefer async-first and guard network/storage calls with timeouts (`httpx.AsyncClient`, `asyncio.wait_for`).
- Keep strict type hints and Pydantic models; reuse shared schemas.
- Centralize configuration via `AppConfig`/env vars (`.env`, Compose). Hybrid knobs: `ENABLE_SPARSE`, `SPARSE_PROVIDER`, `SPARSE_MODEL`, `ENABLE_METADATA_LABELER`, `METADATA_LABELER_MODEL`, `METADATA_LABELER_API_KEY`, dense embeddings (`EMBEDDING_MODEL`, `EMBEDDING_API_KEY`/`OPENAI_API_KEY`, `EMBEDDING_BASE_URL`); per-topic overrides via config YAML (`features.embedding.*`, `features.metadata_labeler.*`).
- Ingest phases: metadata first (hashes metadata fields only), then sources. Source effective hashes include content plus chunk/embed/sparse/labeler/dense-model toggles so config changes trigger reingest. Removed sources are deleted; metadata changes drop the collection. Ingest requests accept optional `verbosity` (`quiet|normal|verbose`) to control webhook chatter.
- Concurrency and retries: workers = `min(metadata.corpus.shard_number, SOURCE_INGEST_CONCURRENCY)` (default 4); retries per source = `SOURCE_INGEST_MAX_RETRIES` (default 3). Dense embeddings call OpenAI when model+key provided; otherwise deterministic stub with warning. Sparse and labeler optional with stub fallbacks.
- Default backends are filesystem; enable Redis with `METADATA_STORE=redis`/`JOB_STORE_BACKEND=redis`/`WEBHOOK_STORE_BACKEND=redis` and `REDIS_URL`. Compose uses Redis by default.

# Webhook Events
- Envelope fields: `schema_version`, `event_id`, `seq`, `job_id`, `source_id?`, `phase`, `stage`, `severity`, `verbosity`, `timestamp`, `accepted`, `message`, `type`, `details`.
- Debug UI filters by severity/phase/job-vs-source/verbosity; table view plus optional JSON download.

# Testing Requirements
- No committed automated suite. Validate manually by running metadata then sources ingest (sample in README) and watching webhook SSE (`/events/{job_id}`) or the Streamlit debug UI.
- If/when adding tests, cover: metadata hash computation vs stored hash, skip-on-unchanged-source behavior, FS vs Redis backends for metadata/hash/job/webhook stores, Qdrant collection create/delete flows, sparse/labeler failure paths, PDF ingest errors (missing files, empty text, missing pypdf), website ingest errors (crawl blocked, empty extraction, selector misconfig).
- Exercise Docker Compose flows before release to ensure env wiring and volume mounts behave as expected.

#AI Agent Guidelines
You must always ask the user before modifying or creating scripts unless explicitly told to code directly. If the operation is not simple, show a plan before coding. After modifying code, run a test when possible to check everything is fine (for doc-only changes, note what was not run).
