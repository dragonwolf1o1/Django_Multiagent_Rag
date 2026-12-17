"""Format parsers: PDF (PyMuPDF), DOCX (python-docx), text/markdown, images (Pillow).

Parsers only extract; they never execute or render active content. Everything returned is
normalised: cleaned text blocks (with page / section) and re-encoded images (JPEG/PNG,
downscaled), so downstream code never touches untrusted original image bytes.
"""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from rag_core.config import Settings
from rag_core.exceptions import InvalidDocument
from rag_core.security.files import Kind
from rag_core.security.text import clean_text
from rag_core.types import ImageBlock, ParsedDocument, TextBlock

_MAX_IMAGE_SIDE = 1536
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$", re.MULTILINE)


def normalize_image(data: bytes, *, max_pixels: int, min_side: int) -> ImageBlock | None:
    """Decode, bound, orient, downscale and re-encode an image. None => skip it."""
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
            if w * h > max_pixels or min(w, h) < min_side:
                return None
            im.load()
            has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
            im = ImageOps.exif_transpose(im) or im
            im = im.convert("RGBA" if has_alpha else "RGB")
            im.thumbnail((_MAX_IMAGE_SIDE, _MAX_IMAGE_SIDE))
            buf = io.BytesIO()
            if has_alpha:
                im.save(buf, format="PNG", optimize=True)
                mime = "image/png"
            else:
                im.save(buf, format="JPEG", quality=92, optimize=True)
                mime = "image/jpeg"
            out = buf.getvalue()
            return ImageBlock(
                data=out,
                mime=mime,
                width=im.width,
                height=im.height,
                sha256=hashlib.sha256(out).hexdigest(),
            )
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return None


def parse_document(
    path: Path, kind: Kind, s: Settings, *, render_empty_pages: bool = False
) -> ParsedDocument:
    if kind == "pdf":
        return _parse_pdf(path, s, render_empty_pages)
    if kind == "docx":
        return _parse_docx(path, s)
    if kind == "text":
        return _parse_text(path)
    if kind == "image":
        return _parse_image(path, s)
    raise InvalidDocument("Unsupported file type.")


# ----------------------------------------------------------------------------- PDF
def _parse_pdf(path: Path, s: Settings, render_empty_pages: bool) -> ParsedDocument:
    try:
        import pymupdf
    except ImportError:  # older PyMuPDF
        import fitz as pymupdf

    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:  # noqa: BLE001 - PyMuPDF raises many types
        raise InvalidDocument("The PDF could not be read.") from exc

    blocks: list[TextBlock] = []
    images: list[ImageBlock] = []
    renders: dict[int, bytes] = {}
    seen_xrefs: set[int] = set()

    with doc:
        if doc.needs_pass or doc.is_encrypted:
            raise InvalidDocument("Encrypted or password-protected PDFs are not supported.")
        if doc.page_count > s.max_pdf_pages:
            raise InvalidDocument(f"The PDF has more than {s.max_pdf_pages} pages.")

        for index in range(doc.page_count):
            page_no = index + 1
            try:
                page = doc.load_page(index)
                text = clean_text(page.get_text("text", sort=True))
            except Exception as exc:  # noqa: BLE001
                raise InvalidDocument("The PDF is damaged and could not be parsed.") from exc
            if text:
                blocks.append(TextBlock(text=text, page=page_no))

            if len(images) < s.max_images_per_doc:
                for info in page.get_images(full=True):
                    xref, width, height = info[0], info[2], info[3]
                    if xref in seen_xrefs or min(width, height) < s.min_image_side:
                        continue
                    seen_xrefs.add(xref)
                    try:
                        raw = doc.extract_image(xref)["image"]
                    except Exception:  # noqa: BLE001,S112 - one unreadable embedded image must not fail the document
                        continue
                    block = normalize_image(
                        raw, max_pixels=s.max_image_pixels, min_side=s.min_image_side
                    )
                    if block is not None:
                        block.page = page_no
                        images.append(block)
                    if len(images) >= s.max_images_per_doc:
                        break

            if render_empty_pages and len(text) < 20 and len(renders) < s.max_ocr_pages:
                try:
                    renders[page_no] = page.get_pixmap(dpi=150).tobytes("png")
                except Exception:  # noqa: BLE001,S110 - OCR render is best-effort; page is just skipped
                    pass

        return ParsedDocument(blocks, images, page_count=doc.page_count, empty_page_renders=renders)


# ---------------------------------------------------------------------------- DOCX
def _parse_docx(path: Path, s: Settings) -> ParsedDocument:
    try:
        from docx import Document as DocxDocument
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        doc = DocxDocument(str(path))
    except Exception as exc:  # noqa: BLE001
        raise InvalidDocument("The Word file could not be read.") from exc

    blocks: list[TextBlock] = []
    section: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        text = clean_text("\n".join(buffer))
        if text:
            blocks.append(TextBlock(text=text, section=section))
        buffer.clear()

    items = (
        doc.iter_inner_content()
        if hasattr(doc, "iter_inner_content")
        else [*doc.paragraphs, *doc.tables]
    )
    for item in items:
        if isinstance(item, Paragraph):
            style = (item.style.name if item.style is not None else "") or ""
            text = item.text.strip()
            if not text:
                continue
            if style.startswith("Heading") or style == "Title":
                flush()
                section = text[:200]
                continue
            buffer.append(text)
        elif isinstance(item, Table):
            for row in item.rows:
                cells: list[str] = []
                for cell in row.cells:
                    value = cell.text.strip().replace("\n", " ")
                    if value and (not cells or cells[-1] != value):  # merged cells repeat
                        cells.append(value)
                if cells:
                    buffer.append(" | ".join(cells))
    flush()

    images: list[ImageBlock] = []
    for rel in doc.part.rels.values():
        if len(images) >= s.max_images_per_doc:
            break
        if "image" in rel.reltype and not rel.is_external:
            block = normalize_image(
                rel.target_part.blob, max_pixels=s.max_image_pixels, min_side=s.min_image_side
            )
            if block is not None:
                images.append(block)
    return ParsedDocument(blocks, images, page_count=None)


# ------------------------------------------------------------------------ TEXT / MD
def _parse_text(path: Path) -> ParsedDocument:
    raw = path.read_bytes().decode("utf-8", errors="replace")
    text = clean_text(raw)
    blocks: list[TextBlock] = []
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        if text:
            blocks.append(TextBlock(text=text))
        return ParsedDocument(blocks, [])

    head = text[: matches[0].start()].strip()
    if head:
        blocks.append(TextBlock(text=head))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end() : end].strip()
        if body:
            blocks.append(TextBlock(text=body, section=m.group(2)[:200]))
    return ParsedDocument(blocks, [])


# --------------------------------------------------------------------------- IMAGE
def _parse_image(path: Path, s: Settings) -> ParsedDocument:
    block = normalize_image(path.read_bytes(), max_pixels=s.max_image_pixels, min_side=1)
    if block is None:
        raise InvalidDocument("The image could not be processed.")
    return ParsedDocument([], [block], page_count=1)
