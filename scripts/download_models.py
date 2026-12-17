#!/usr/bin/env python
"""One-time model download. Run this on a machine WITH internet access; afterwards the whole
system runs offline (RAG_OFFLINE=true makes any further Hugging Face access fail loudly).

Usage:  python scripts/download_models.py [--skip-ollama]
Copy var/models/ to an air-gapped host to deploy without any internet access at all.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Must be set BEFORE huggingface_hub is imported: this script is the one place allowed to go online.
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag_core.config import Settings  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-ollama", action="store_true", help="only download the HF models")
    args = parser.parse_args()

    s = Settings()
    from huggingface_hub import snapshot_download

    repos = [s.text_embedding_model, s.image_embedding_model]
    if s.image_text_embedding_model:
        repos.append(s.image_text_embedding_model)
    if s.reranker_backend == "cross_encoder":
        repos.append(s.reranker_model)

    s.model_cache_dir.mkdir(parents=True, exist_ok=True)
    for repo in dict.fromkeys(repos):  # de-duplicate, keep order
        print(f"==> {repo}")
        snapshot_download(repo_id=repo, cache_dir=str(s.model_cache_dir))
    print(f"Hugging Face models cached in {s.model_cache_dir.resolve()}")

    if args.skip_ollama:
        return 0
    if not shutil.which("ollama"):
        print("\n'ollama' not found. Install it (https://ollama.com/download/linux), then run:")
        for model in (s.llm_model, s.vlm_model):
            print(f"  ollama pull {model}")
        return 0
    for model in (s.llm_model, s.vlm_model):
        print(f"==> ollama pull {model}")
        subprocess.run(["ollama", "pull", model], check=True)  # noqa: S603,S607
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
