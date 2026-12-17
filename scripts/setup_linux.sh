#!/usr/bin/env bash
# One-shot, idempotent setup for Debian/Ubuntu-family Linux. Safe to re-run.
#
#   ./scripts/setup_linux.sh            # CPU-only PyTorch
#   ./scripts/setup_linux.sh --cuda     # NVIDIA GPU build of PyTorch
#   ./scripts/setup_linux.sh --no-docker --no-models   # skip those steps
#
# It never overwrites an existing .env, and never prints a secret.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="$(pwd)"
TORCH="cpu"; DOCKER=1; MODELS=1; APT=1
for arg in "$@"; do
  case "$arg" in
    --cuda) TORCH="cuda" ;;
    --no-docker) DOCKER=0 ;;
    --no-models) MODELS=0 ;;
    --no-apt) APT=0 ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

log() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
die() { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

# ------------------------------------------------------------------ 1. system packages
if [[ $APT -eq 1 ]] && command -v apt-get >/dev/null; then
  log "Installing system packages (sudo)"
  SUDO=""; [[ $EUID -ne 0 ]] && SUDO="sudo"
  $SUDO apt-get update -y
  $SUDO apt-get install -y --no-install-recommends \
    python3 python3-venv python3-pip build-essential libpq-dev curl ca-certificates git
fi

# ---------------------------------------------------------------------- 2. python venv
command -v python3 >/dev/null || die "python3 not found"
python3 - <<'PY' || die "Python 3.10+ is required"
import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)
PY
log "Creating virtualenv (.venv)"
[[ -d .venv ]] || python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip wheel

log "Installing PyTorch ($TORCH)"
if [[ "$TORCH" == "cpu" ]]; then
  pip install torch --index-url https://download.pytorch.org/whl/cpu
else
  pip install torch
fi
log "Installing project dependencies"
pip install -r requirements/base.txt -r requirements/ml.txt -r requirements/dev.txt

# -------------------------------------------------------------- 3. directories + secrets
log "Creating private data directories"
mkdir -p var/{uploads,assets,models,qdrant,postgres,redis,ollama,static}
chmod 700 var var/uploads var/assets

if [[ ! -f .env ]]; then
  log "Generating .env with fresh secrets"
  ROOT="$ROOT" python3 - <<'PY'
import os, pathlib, secrets
root = os.environ["ROOT"]
text = pathlib.Path(".env.example").read_text()
subs = {
    "__DJANGO_SECRET__": secrets.token_urlsafe(64),
    "__JWT_SECRET__": secrets.token_urlsafe(48),
    "__PG_PASSWORD__": secrets.token_urlsafe(24),
    "__REDIS_PASSWORD__": secrets.token_urlsafe(24),
    "__QDRANT_KEY__": secrets.token_urlsafe(32),
    "__ADMIN_PATH__": secrets.token_urlsafe(8),
    "__INSTALL_DIR__": root,
}
for token, value in subs.items():
    text = text.replace(token, value)
pathlib.Path(".env").write_text(text)
PY
  chmod 600 .env
  echo "Created .env (chmod 600). Edit DJANGO_ALLOWED_HOSTS / API_ALLOWED_HOSTS for your domain."
else
  echo ".env already exists, leaving it untouched."
fi

# ------------------------------------------------------------- 4. backing services
if [[ $DOCKER -eq 1 ]]; then
  command -v docker >/dev/null || die "docker not found (re-run with --no-docker to skip, or install Docker Engine)"
  log "Starting Qdrant, Postgres and Redis (bound to 127.0.0.1)"
  docker compose up -d qdrant postgres redis
  echo "Waiting for Postgres..."
  for _ in $(seq 1 30); do
    docker compose exec -T postgres pg_isready >/dev/null 2>&1 && break; sleep 2
  done
fi

# ---------------------------------------------------------------------- 5. models
if [[ $MODELS -eq 1 ]]; then
  log "Downloading models (one-time; the system runs offline afterwards)"
  python scripts/download_models.py || echo "Model download incomplete: fix the error above and re-run."
fi

# ------------------------------------------------------------------ 6. database + init
log "Applying database migrations"
python manage.py migrate --noinput
python manage.py collectstatic --noinput >/dev/null
log "Initialising vector collections"
python manage.py rag_init || echo "rag_init failed: are the models downloaded and Qdrant running?"

cat <<EOF

Setup finished. Next steps:
  1. Create an admin:      python manage.py createsuperuser
  2. Run the stack (3 terminals, or use deploy/systemd):
       make run-django      # http://127.0.0.1:8000   uploads + auth
       make run-api         # http://127.0.0.1:8001   queries
       make run-worker      # Celery: parsing + embedding
  3. Review the production checklist in README.md before exposing anything.
EOF
