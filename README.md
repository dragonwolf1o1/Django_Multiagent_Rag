# private-mmrag — Privacy-first Multimodal RAG (Django + FastAPI)

A production-oriented multimodal Retrieval-Augmented Generation system where **every model runs on
your own hardware**. Documents (PDF, DOCX, text/Markdown, images) are parsed, embedded and indexed
locally; questions are answered by a local LLM/VLM, with citations, over text **and** images.

- **No third-party AI APIs. No telemetry.** Embeddings, reranking, captioning, OCR and generation
  all run locally (sentence-transformers + Ollama). After a one-time model download the system runs
  fully offline, and systemd can *enforce* "loopback only" at the OS level.
- **Django owns the write path** (users, JWT auth, uploads, document lifecycle, Celery ingestion).
- **FastAPI owns the read path** (JWT-verified, per-user rate-limited queries, SSE streaming,
  search, image serving) and shares nothing with Django except the JWT secret and Qdrant.
- **Strict tenant isolation**: every vector read/write/delete is filtered by `owner_id`.

---

## 1. Architecture

```mermaid
flowchart LR
  U[Client] -->|HTTPS| N[nginx<br/>TLS · limits · headers]
  N -->|/api/*| D[Django + DRF<br/>auth · upload · documents]
  N -->|/v1/*| A[FastAPI<br/>query · stream · search · images]
  D -->|enqueue| R[(Redis<br/>broker · cache)]
  R --> W[Celery worker<br/>parse → caption → embed → index]
  D --> P[(Postgres)]
  W --> Q[(Qdrant<br/>dense + sparse, owner-scoped)]
  W --> O[Ollama<br/>VLM captions / OCR]
  A --> Q
  A --> O2[Ollama<br/>LLM / VLM answers]
  A -. rate limits .-> R
  W --> F[(Private disk<br/>uploads 0600 · extracted images)]
  A --> F
```

**Ingestion** (Celery worker): validate → parse (PyMuPDF / python-docx) → extract & normalise images →
embed images (CLIP) → caption images with the local VLM (so *text* queries can find them) →
structure-aware chunking → embed chunks (BGE-M3) + BM25-style sparse vector → upsert to Qdrant.
Idempotent: retries and re-indexing never duplicate vectors.

**Query** (FastAPI): hybrid retrieval (dense + sparse, fused by RRF inside Qdrant) → cross-encoder
rerank → CLIP text→image search → prompt with delimited, sanitised sources → local LLM (or VLM when
images are attached) → answer with `[1]` / `[I1]` citations. Streaming over Server-Sent Events.

---

## 2. Project structure

```
private-mmrag/
├── rag_core/                    # framework-agnostic library (no Django/FastAPI imports)
│   ├── config.py                #   RAG_* settings (pydantic-settings), telemetry/offline guards
│   ├── service.py               #   RAGService facade used by BOTH Django workers and FastAPI
│   ├── types.py  exceptions.py  assets.py
│   ├── security/                #   files.py (upload validation) · text.py (prompt hygiene)
│   ├── embeddings/              #   base.py (Protocols) · local_models.py · sparse.py · hashing.py (tests)
│   ├── ingestion/               #   parsers.py · chunking.py · pipeline.py
│   ├── vectorstore/             #   qdrant_store.py (hybrid search, tenant filter)
│   ├── retrieval/               #   retriever.py
│   └── generation/              #   ollama.py (sync + async + streaming) · prompts.py · vision.py
├── api/                         # FastAPI read path
│   ├── main.py                  #   app factory, lifespan, middleware wiring
│   ├── settings.py  security.py #   API_* settings · JWT verification
│   ├── ratelimit.py middleware.py errors.py schemas.py
│   └── routers/                 #   query.py · search.py · images.py · health.py
├── webapp/                      # Django write path
│   ├── settings.py              #   hardened; refuses weak secrets
│   ├── celery.py  urls.py  wsgi.py  asgi.py
│   └── documents/               #   models · serializers · views · tasks · signals · admin
│       └── management/commands/ #   rag_init · reindex_documents
├── scripts/                     # setup_linux.sh · download_models.py
├── deploy/                      # systemd/*.service · nginx/mmrag.conf
├── tests/                       # 70 tests (core, API, Django e2e, deploy config, Redis limiter)
├── docker-compose.yml           # Qdrant · Postgres · Redis · (optional) Ollama, all on 127.0.0.1
├── requirements/{base,ml,dev}.txt  ·  pyproject.toml  ·  Makefile  ·  .env.example
└── manage.py
```

---

## 3. Recommended libraries (by component)

| Component | Default | Why | Swap for |
|---|---|---|---|
| Text embeddings | **BAAI/bge-m3** via sentence-transformers | Multilingual (incl. Hindi), 1024-d, 8k context, MIT-style licence | `intfloat/multilingual-e5-large`, `nomic-embed-text` |
| Image embeddings | **CLIP ViT-B/32** (`sentence-transformers/clip-ViT-B-32`) | Joint text↔image space; small and fast | SigLIP, OpenCLIP ViT-L |
| Multilingual image queries | `clip-ViT-B-32-multilingual-v1` (text tower, opt-in) | Maps 50+ languages into the same CLIP space | — |
| Reranker | **BAAI/bge-reranker-v2-m3** (cross-encoder) | Large precision gain over vector search alone; multilingual | `RAG_RERANKER_BACKEND=none` for speed |
| Sparse / keyword | Built-in hashed BM25 (`sparse.py`) + Qdrant IDF | No model, Unicode-aware, exact-term recall | SPLADE / BGE-M3 sparse |
| Vector DB | **Qdrant** (self-hosted) | Server-side hybrid + RRF, payload filters, tenant index, on-disk payload | pgvector, Weaviate |
| LLM / VLM runtime | **Ollama** on localhost | Simple, GPU/CPU, quantised models | vLLM / llama.cpp server (implement `OllamaClient` interface) |
| PDF / DOCX | **PyMuPDF**, python-docx | Fast, no external services; images + page numbers | `unstructured`, Docling |
| API | **FastAPI** + uvicorn, PyJWT, httpx | Async, streaming, typed | — |
| Web / auth | **Django 5.2+**, DRF, simplejwt | Mature auth, admin, ORM, migrations | — |
| Jobs | **Celery** + Redis | Retries, acks-late, isolation of heavy work | RQ, Dramatiq |
| Data | Postgres (Django), Redis (broker/cache/rate limit) | Standard, robust | — |

> Model names reflect what was current when this was written. Check the Ollama library and
> Hugging Face for newer releases and **verify each model's licence** for your use before deploying.

**Rough memory budget** (API process): BGE-M3 ≈ 2.3 GB, reranker ≈ 2.3 GB, CLIP ≈ 0.6 GB (fp32).
Ollama separately: ~5–6 GB per 7–8B model at 4-bit. CPU-only works but generation is slow; a GPU
with 12–16 GB VRAM is comfortable.

---

## 4. Linux setup, step by step

Tested layout: Debian/Ubuntu-family, Python ≥ 3.10, Docker Engine + Compose v2.

### Option A — one command

```bash
git clone <your-repo> /opt/private-mmrag && cd /opt/private-mmrag
./scripts/setup_linux.sh            # CPU PyTorch.  Use --cuda for NVIDIA GPUs
```

It installs packages, creates `.venv`, installs dependencies, generates a `.env` with **fresh random
secrets** (chmod 600), starts Qdrant/Postgres/Redis (127.0.0.1 only), downloads the models, runs
migrations and creates the vector collections. It never overwrites an existing `.env`.

### Option B — manual

```bash
# 1. System packages
sudo apt-get update && sudo apt-get install -y python3 python3-venv python3-pip build-essential libpq-dev curl git

# 2. Python environment (torch FIRST, from the right index)
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip wheel
pip install torch --index-url https://download.pytorch.org/whl/cpu      # NVIDIA: pip install torch
pip install -r requirements/base.txt -r requirements/ml.txt

# 3. Configuration
cp .env.example .env && chmod 600 .env     # then replace every __TOKEN__ with a random value:
python3 -c "import secrets; print(secrets.token_urlsafe(64))"
mkdir -p var/{uploads,assets,models,qdrant,postgres,redis,ollama,static} && chmod 700 var var/uploads var/assets

# 4. Backing services (bound to 127.0.0.1)
docker compose up -d qdrant postgres redis

# 5. Ollama (native install recommended on GPU hosts) and the generation models
curl -fsSL https://ollama.com/install.sh | sh
python scripts/download_models.py          # HF models into var/models + `ollama pull` of the LLM/VLM

# 6. Database + vector collections
python manage.py migrate && python manage.py collectstatic --noinput
python manage.py rag_init                  # loads models once, creates/verifies Qdrant collections
python manage.py createsuperuser

# 7. Run (three processes)
make run-django     # :8000  auth + uploads
make run-api        # :8001  queries
make run-worker     # Celery ingestion
```

### Production services (systemd + nginx + TLS)

```bash
sudo useradd --system --home /opt/private-mmrag --shell /usr/sbin/nologin mmrag
sudo chown -R mmrag:mmrag /opt/private-mmrag/var && sudo chmod 640 /opt/private-mmrag/.env && sudo chown root:mmrag /opt/private-mmrag/.env
sudo cp deploy/systemd/*.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now mmrag-django mmrag-api mmrag-worker

sudo apt-get install -y nginx certbot python3-certbot-nginx
sudo cp deploy/nginx/mmrag-proxy.conf /etc/nginx/snippets/
sudo cp deploy/nginx/mmrag.conf /etc/nginx/conf.d/        # edit the server_name first
sudo certbot --nginx -d rag.example.edu && sudo nginx -t && sudo systemctl reload nginx
```

Air-gapped host? Run `download_models.py` on a connected machine and copy `var/models/` and the
Ollama model directory across. `RAG_OFFLINE=true` (default) makes any attempted download fail loudly.

---

## 5. Using it

```bash
BASE=https://rag.example.edu

# Log in (Django issues the JWT; FastAPI verifies it)
TOKEN=$(curl -s $BASE/api/auth/token/ -H 'Content-Type: application/json' \
        -d '{"username":"alice","password":"..."}' | jq -r .access)
AUTH="Authorization: Bearer $TOKEN"

# Upload (202 Accepted; ingestion runs in the background)
curl -s $BASE/api/documents/ -H "$AUTH" -F file=@handbook.pdf
curl -s $BASE/api/documents/ -H "$AUTH"                         # list + status: pending|processing|ready|failed

# Ask
curl -s $BASE/v1/query -H "$AUTH" -H 'Content-Type: application/json' \
     -d '{"question":"What are the library timings?","top_k":6}'

# Stream tokens (Server-Sent Events: sources → token… → done)
curl -N $BASE/v1/query/stream -H "$AUTH" -H 'Content-Type: application/json' -d '{"question":"Summarise chapter 2"}'

# Retrieval only / image search / fetch an image
curl -s $BASE/v1/search       -H "$AUTH" -H 'Content-Type: application/json' -d '{"query":"circuit diagram"}'
curl -s $BASE/v1/search/image -H "$AUTH" -F file=@photo.png
curl -s $BASE/v1/images/<image_id> -H "$AUTH" -o image.jpg

# Delete (removes the file, vectors and extracted images)
curl -s -X DELETE $BASE/api/documents/<id>/ -H "$AUTH"
```

Access tokens last 10 minutes; refresh at `/api/auth/token/refresh/` (rotating, blacklisted after use).
Set `API_DOCS_ENABLED=true` in a **non-production** environment to get Swagger at `/docs`.

---

## 6. Security model

| Threat | Mitigation |
|---|---|
| Data leaving the machine | Local models only; `RAG_OFFLINE=true` + `HF_HUB_OFFLINE`; telemetry disabled (HF, Qdrant, Chroma-style flags); systemd `IPAddressDeny=any` / `IPAddressAllow=localhost` makes outbound traffic **impossible** for the app processes; no cloud SDKs in the dependency tree |
| Token forgery / replay | Algorithm pinned (no `none`/alg-confusion), `exp` required, optional `aud`/`iss`, access-only tokens, 10-min lifetime, refresh rotation + blacklist, ≥32-char secret enforced at startup |
| Cross-tenant access (IDOR) | `owner_id` filter (indexed as Qdrant tenant key) on **every** search/delete/get; Django querysets scoped to the user; foreign ids return **404**, identical to missing; image endpoint re-checks ownership |
| Malicious uploads | Extension allow-list **and** magic-byte check, size cap, DOCX zip-bomb ratio/entry limits, macros rejected, encrypted PDFs rejected, pixel-bomb limit, images **re-encoded** (EXIF stripped), server-generated filenames, private 0600 storage that nginx never serves |
| Prompt injection from documents | Sources are delimited data with an explicit "untrusted" rule, prompt scaffolding tags neutralised, invisible/bidi characters stripped, model has **no tools** (worst case is a wrong answer, not an action). *Mitigation, not elimination.* |
| Abuse / DoS | nginx + ASGI body limits, per-user Redis rate limits (query 20/min, search 60/min), login throttle, inference/generation semaphores, page/image/caption caps, timeouts |
| Information leakage | Generic 5xx bodies with a request id; validation errors never echo input; logs never contain questions or answers; `/readyz` returns booleans only; OpenAPI off in production |
| Web hardening | TrustedHost allow-list, CORS off by default, security headers, HSTS, secure cookies, relocatable admin path, DRF browsable API disabled, no pickle in Celery |
| Supply chain | `trust_remote_code=False` for all models; pin and audit dependencies (`pip-audit`) in your CI |

---

## 7. Performance and scaling

- **Models load once per process** and are warmed at startup; blocking work (embedding, Qdrant)
  runs in threads behind semaphores so the event loop is never blocked and CPUs/GPUs aren't oversubscribed.
- **One Qdrant round trip** per text query: dense + sparse prefetch fused with RRF server-side.
- **Rerank only the top 30** candidates; `RAG_RERANKER_BACKEND=none` trades some precision for latency.
- **Streaming** answers start immediately; `keep_alive` keeps the LLM resident between requests.
- **Ingestion is isolated** in Celery (`acks_late`, 1 job per process, recycled every 200 tasks).
- **Scale out**: the API is stateless — run more instances behind nginx (shared Redis limiter + Qdrant);
  put Ollama on a GPU box (`RAG_OLLAMA_URL`); move Qdrant to a cluster; use quantisation and HNSW
  tuning past ~1M vectors. Size `--workers` by **memory**, not cores: each worker holds its own models.

---

## 8. Production checklist

- [ ] `DJANGO_ENV=production`, all secrets generated, `.env` is `0600`/`0640`, never in git
- [ ] `DJANGO_ALLOWED_HOSTS`, `API_ALLOWED_HOSTS`, `DJANGO_CSRF_TRUSTED_ORIGINS` set to your real domain
- [ ] TLS via certbot; `DJANGO_ADMIN_URL` changed and the nginx admin block restricted by IP
- [ ] Pin Docker image tags in `docker-compose.yml` (Qdrant, Postgres, Redis, Ollama) to tested versions
- [ ] Models downloaded; `RAG_OFFLINE=true`; systemd `IPAddress*` lines left in
- [ ] Backups: Postgres (`pg_dump`), `var/uploads`, `var/qdrant` (Qdrant snapshots). Vectors can be rebuilt with `python manage.py reindex_documents --status all`
- [ ] Full-disk encryption on the data volume; restrict who can read `var/`
- [ ] `python manage.py check --deploy` clean (HSTS *preload* is intentionally left to you)
- [ ] Monitor `/readyz`, Celery queue depth, disk, GPU memory; ship logs somewhere private
- [ ] Review model licences; run `pip-audit` in CI; pin a lock file (`pip-compile`)

---

## 9. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `OSError … couldn't connect to huggingface.co` at startup | Models not cached. Run `python scripts/download_models.py` once (online), then keep `RAG_OFFLINE=true` |
| `ConfigurationError: Collection … has dimension N` | You changed the embedding model. Point `RAG_TEXT_COLLECTION`/`RAG_IMAGE_COLLECTION` at new names, then `python manage.py reindex_documents --status all` |
| 503 "language model is not installed" | `ollama pull <RAG_LLM_MODEL>` / `<RAG_VLM_MODEL>` |
| 401 from FastAPI but Django login works | `API_JWT_SECRET` / algorithm / audience differ between the two services, or `user_id` claim name changed |
| Documents stuck in `pending` | Worker not running or broker down: start `mmrag-worker`, then `python manage.py reindex_documents` |
| Streaming arrives in one burst | A proxy is buffering: keep `proxy_buffering off` on `/v1/query/stream` |
| Image never found by a text query | Captioning needs the VLM (`RAG_CAPTION_IMAGES=true`); for non-English queries enable the multilingual CLIP text tower; tune `RAG_IMAGE_MIN_SCORE` |

---

## 10. Testing — and what has / hasn't been verified

```bash
pip install -r requirements/dev.txt && make test      # 70 tests, ~3 s, no model downloads needed
```

The suite uses a deterministic hashing embedder, embedded Qdrant and a stub LLM, so the **whole
pipeline** runs anywhere: upload validation, parsing, chunking, hybrid retrieval, tenant isolation,
Django → Celery → Qdrant → FastAPI end to end (a token issued by Django is verified by FastAPI),
JWT attacks, rate limiting (including against a real Redis), security headers, deletion cascades,
and that `.env.example` loads identically under systemd, python-dotenv, pydantic and Django.

**Not verifiable in the build sandbox — validate these on your hardware before relying on them:**

- The real model paths (sentence-transformers embedders, the cross-encoder, Ollama generation,
  captioning/OCR). The code is written against documented APIs but was never run with real weights.
  `python manage.py rag_init` and one test upload are the fastest smoke test.
- A real Qdrant **server** (tests used its embedded mode; server-only behaviour such as payload/tenant
  indexes and RRF fusion is standard API usage but unexercised here), Postgres, and Docker Compose startup.
- nginx (`nginx -t`) and actually running the systemd units. Compose and unit files were validated for
  syntax only (`docker compose config`, `systemd-analyze verify`).
- Retrieval *quality*. Tune `RAG_CHUNK_SIZE`, `RAG_TOP_K`, `RAG_IMAGE_MIN_SCORE` and the prompt on a
  sample of your real documents and questions.

---

## 11. Extending

- **New embedding model**: implement the `TextEmbedder` / `ImageEmbedder` Protocols in `rag_core/embeddings/base.py`.
- **vLLM / llama.cpp instead of Ollama**: provide a class with `chat`, `chat_stream`, `chat_sync`, `aping`, `aclose`.
- **More formats** (PPTX, HTML, audio via local Whisper): add a parser returning `ParsedDocument`.
- **Per-document sharing / groups**: add a `shared_with` payload field and widen the Qdrant filter in `QdrantStore._filter`.
