"""Local vision-language model helpers used at ingestion time (captioning, OCR)."""

from __future__ import annotations

import base64

from rag_core.config import Settings
from rag_core.generation.ollama import OllamaClient
from rag_core.generation.prompts import CAPTION_PROMPT, OCR_PROMPT
from rag_core.security.text import clean_text


class VisionHelper:
    def __init__(self, client: OllamaClient, s: Settings):
        self._client = client
        self._model = s.vlm_model

    def _ask(self, prompt: str, image: bytes) -> str:
        msg = {"role": "user", "content": prompt, "images": [base64.b64encode(image).decode()]}
        return clean_text(self._client.chat_sync(self._model, [msg]))

    def caption(self, image: bytes) -> str:
        return self._ask(CAPTION_PROMPT, image)[:1500]

    def transcribe(self, page_png: bytes) -> str:
        return self._ask(OCR_PROMPT, page_png)
