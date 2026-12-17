"""Shared test helpers: stub LLM and tiny document generators (no model downloads needed)."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image


class StubLLM:
    """Stands in for Ollama."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def chat_sync(self, model, messages):
        self.calls.append(("sync", model))
        return "A bright red square diagram with the caption quarterly revenue."

    async def chat(self, model, messages):
        self.calls.append(("chat", model, messages))
        return "Stub answer [1]."

    async def chat_stream(self, model, messages):
        self.calls.append(("stream", model, messages))
        for token in ("Stub ", "answer ", "[1]."):
            yield token

    async def aping(self):
        return True

    async def aclose(self):
        return None


def png_bytes(kind: str = "gradient", size: int = 200) -> bytes:
    im = Image.new("RGB", (size, size))
    px = im.load()
    for x in range(size):
        for y in range(size):
            if kind == "gradient":
                v = int(255 * x / size)
            elif kind == "checker":
                v = 255 if ((x // 25) + (y // 25)) % 2 == 0 else 0
            else:  # vertical gradient
                v = int(255 * y / size)
            px[x, y] = (v, v // 2, 255 - v)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def make_pdf(path: Path, pages: list[str], image: bytes | None = None) -> Path:
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf
    doc = pymupdf.open()
    for i, text in enumerate(pages):
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 500), text, fontsize=11)
        if image is not None and i == 0:
            page.insert_image(pymupdf.Rect(50, 520, 250, 720), stream=image)
    doc.save(str(path))
    doc.close()
    return path


def make_docx(path: Path, image: bytes | None = None) -> Path:
    from docx import Document

    d = Document()
    d.add_heading("Laboratory Safety", level=1)
    d.add_paragraph("Always wear goggles and gloves when handling corrosive acids in the chemistry lab.")
    d.add_heading("Fire Drills", level=1)
    d.add_paragraph("Evacuate through the nearest marked exit and assemble at the north parking area.")
    table = d.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text = "Item"
    table.rows[0].cells[1].text = "Location"
    table.rows[1].cells[0].text = "Extinguisher"
    table.rows[1].cells[1].text = "Corridor B"
    if image is not None:
        tmp = path.with_suffix(".png")
        tmp.write_bytes(image)
        d.add_picture(str(tmp))
    d.save(str(path))
    return path
