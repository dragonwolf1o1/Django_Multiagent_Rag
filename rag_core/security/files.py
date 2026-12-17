"""Upload validation: extension allow-list, magic bytes, size, zip-bomb and pixel-bomb checks.

Never trust the client-supplied filename, MIME type or extension on its own. These checks run
in Django at upload time *and* again in the ingestion pipeline (defence in depth).
"""

from __future__ import annotations

import hashlib
import io
import re
import unicodedata
import zipfile
from dataclasses import dataclass
from typing import BinaryIO, Literal

from PIL import Image, UnidentifiedImageError

from rag_core.exceptions import InvalidDocument

Kind = Literal["pdf", "docx", "text", "image"]

EXT_KIND: dict[str, Kind] = {
    "pdf": "pdf",
    "docx": "docx",
    "txt": "text",
    "md": "text",
    "markdown": "text",
    "png": "image",
    "jpg": "image",
    "jpeg": "image",
    "webp": "image",
}
EXT_MIME = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "txt": "text/plain",
    "md": "text/markdown",
    "markdown": "text/markdown",
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
}
ALLOWED_DESCRIPTION = "pdf, docx, txt, md, png, jpg, jpeg, webp"

_MAX_ZIP_ENTRIES = 2000
_MAX_ZIP_UNCOMPRESSED = 500 * 1024 * 1024
_MAX_ZIP_RATIO = 200


@dataclass(frozen=True, slots=True)
class ValidatedFile:
    kind: Kind
    ext: str
    mime: str
    size: int
    sha256: str


def _extension(filename: str) -> str:
    name = (filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    return name.rsplit(".", 1)[-1].lower() if "." in name else ""


def validate_file(
    fileobj: BinaryIO, filename: str, *, max_bytes: int, max_image_pixels: int
) -> ValidatedFile:
    """Validate a seekable binary file. Leaves the stream positioned at 0."""
    ext = _extension(filename)
    kind = EXT_KIND.get(ext)
    if kind is None:
        raise InvalidDocument(f"Unsupported file type. Allowed types: {ALLOWED_DESCRIPTION}.")

    fileobj.seek(0, io.SEEK_END)
    size = fileobj.tell()
    fileobj.seek(0)
    if size == 0:
        raise InvalidDocument("The file is empty.")
    if size > max_bytes:
        raise InvalidDocument(f"The file is larger than {max_bytes // (1024 * 1024)} MB.")

    head = fileobj.read(8192)
    fileobj.seek(0)
    _check_magic(ext, head)

    digest = hashlib.sha256()
    while chunk := fileobj.read(1024 * 1024):
        digest.update(chunk)
    fileobj.seek(0)

    if kind == "docx":
        _check_docx(fileobj)
    elif kind == "image":
        _check_image(fileobj, max_image_pixels)
    fileobj.seek(0)

    return ValidatedFile(kind, ext, EXT_MIME[ext], size, digest.hexdigest())


def validate_image_bytes(data: bytes, *, max_bytes: int, max_image_pixels: int) -> ValidatedFile:
    """Validate an in-memory image whose type we must detect ourselves (query-by-image)."""
    ext = _sniff_image_ext(data[:16])
    if ext is None:
        raise InvalidDocument("Unsupported image. Allowed types: png, jpg, webp.")
    return validate_file(
        io.BytesIO(data), f"upload.{ext}", max_bytes=max_bytes, max_image_pixels=max_image_pixels
    )


def _sniff_image_ext(head: bytes) -> str | None:
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    return None


def _check_magic(ext: str, head: bytes) -> None:
    if ext == "pdf":
        ok = b"%PDF-" in head[:1024]
    elif ext == "docx":
        ok = head.startswith(b"PK\x03\x04")
    elif ext in {"png", "jpg", "jpeg", "webp"}:
        sniffed = _sniff_image_ext(head)
        ok = sniffed is not None and (sniffed == ext or {sniffed, ext} == {"jpg", "jpeg"})
    else:  # text / markdown
        sample = head.decode("utf-8", errors="replace")
        ok = b"\x00" not in head and sample.count("�") <= max(2, int(len(sample) * 0.01))
    if not ok:
        raise InvalidDocument("The file content does not match its extension.")


def _check_docx(fileobj: BinaryIO) -> None:
    try:
        with zipfile.ZipFile(fileobj) as zf:
            infos = zf.infolist()
            if len(infos) > _MAX_ZIP_ENTRIES:
                raise InvalidDocument("The Word file is malformed (too many parts).")
            total = 0
            for info in infos:
                total += info.file_size
                if (
                    info.file_size > 1024 * 1024
                    and info.compress_size
                    and info.file_size / info.compress_size > _MAX_ZIP_RATIO
                ):
                    raise InvalidDocument("The Word file looks like a decompression bomb.")
            if total > _MAX_ZIP_UNCOMPRESSED:
                raise InvalidDocument("The Word file expands to an unreasonable size.")
            names = {i.filename for i in infos}
            if "[Content_Types].xml" not in names or "word/document.xml" not in names:
                raise InvalidDocument("This is not a valid .docx file.")
            if any(n.lower().endswith("vbaproject.bin") for n in names):
                raise InvalidDocument("Documents containing macros are not accepted.")
    except zipfile.BadZipFile as exc:
        raise InvalidDocument("This is not a valid .docx file.") from exc


def _check_image(fileobj: BinaryIO, max_pixels: int) -> None:
    try:
        with Image.open(fileobj) as im:
            if im.format not in {"PNG", "JPEG", "WEBP"}:
                raise InvalidDocument("Unsupported image format.")
            w, h = im.size
            if w * h > max_pixels:
                raise InvalidDocument("The image resolution is too large.")
    except InvalidDocument:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidDocument("The image could not be read.") from exc


def sanitize_filename(name: str, default: str = "file", max_len: int = 150) -> str:
    """Return a display-safe filename (no path parts, control chars or odd symbols).

    Keeps letters/marks/digits of any script (Devanagari etc. survive).
    """
    name = unicodedata.normalize("NFKC", name or "")
    name = name.replace("\\", "/").rsplit("/", 1)[-1]
    kept = []
    for ch in name:
        cat = unicodedata.category(ch)
        if cat[0] in "LMN" or ch in " ._-()[]":
            kept.append(ch)
        elif cat[0] != "C":
            kept.append("_")
    name = re.sub(r"_{2,}", "_", "".join(kept)).strip(" .")
    if len(name) > max_len:
        stem, dot, ext = name.rpartition(".")
        name = (stem[: max_len - len(ext) - 1] + "." + ext) if dot and len(ext) < 10 else name[:max_len]
    return name or default
