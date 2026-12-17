"""Private on-disk store for images extracted from documents.

Layout: <root>/<owner_id>/<doc_id>/<image_id>.<ext>   (dirs 0700, files 0600)
IDs are validated against a strict pattern, and every resolved path must stay under the root,
so a crafted id can never escape the directory.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

from rag_core.exceptions import InvalidDocument

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_EXTS = {"jpg", "png"}


def safe_id(value: object, what: str = "id") -> str:
    v = str(value)
    if not _ID_RE.match(v):
        raise InvalidDocument(f"Invalid {what}.")
    return v


class AssetStore:
    def __init__(self, root: Path | str):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)

    def _dir(self, owner_id: str, doc_id: str) -> Path:
        return self.root / safe_id(owner_id, "owner") / safe_id(doc_id, "document")

    def save(self, owner_id: str, doc_id: str, image_id: str, ext: str, data: bytes) -> str:
        if ext not in _EXTS:
            raise ValueError("unsupported asset extension")
        directory = self._dir(owner_id, doc_id)
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        name = f"{safe_id(image_id, 'image')}.{ext}"
        target, tmp = directory / name, directory / f".{name}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, target)
        return f"{owner_id}/{doc_id}/{name}"

    def resolve(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root):
            raise InvalidDocument("Invalid asset key.")
        return path

    def read(self, key: str) -> bytes:
        return self.resolve(key).read_bytes()

    def delete_document(self, owner_id: str, doc_id: str) -> None:
        shutil.rmtree(self._dir(owner_id, doc_id), ignore_errors=True)
