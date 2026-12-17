.PHONY: setup up down models migrate init run-django run-api run-worker test lint check

PY ?= .venv/bin/python

setup:            ## full first-time setup (CPU torch). Use scripts/setup_linux.sh --cuda for GPU
	./scripts/setup_linux.sh

up:               ## start Qdrant / Postgres / Redis
	docker compose up -d qdrant postgres redis

down:
	docker compose down

models:           ## one-time model download (needs internet)
	$(PY) scripts/download_models.py

migrate:
	$(PY) manage.py migrate --noinput

init:             ## create/verify Qdrant collections, load models once
	$(PY) manage.py rag_init

run-django:       ## uploads + auth (gunicorn)
	.venv/bin/gunicorn webapp.wsgi:application --bind 127.0.0.1:8000 --workers 3 --timeout 60

run-api:          ## queries (uvicorn). Each worker loads its own copy of the models.
	.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8001 --proxy-headers --forwarded-allow-ips=127.0.0.1

run-worker:       ## ingestion worker. Concurrency 1: each process holds the models in memory.
	.venv/bin/celery -A webapp worker --loglevel=INFO --concurrency=1 --max-tasks-per-child=200

test:
	$(PY) -m pytest

lint:
	.venv/bin/ruff check .

check:            ## Django deployment checks
	$(PY) manage.py check --deploy
