"""Structure-aware recursive text splitter (no framework dependency).

Splits on the largest natural boundary available (paragraph > line > sentence > clause > word),
then greedily merges pieces up to `size` characters, carrying `overlap` characters of context
into the next chunk. Page / section metadata from the parser is preserved on every chunk.
"""

from __future__ import annotations

from collections.abc import Iterable

from rag_core.types import Chunk, TextBlock

_SEPARATORS = ["\n\n", "\n", "। ", ". ", "? ", "! ", "; ", ", ", " ", ""]


def _keep_sep(text: str, sep: str) -> list[str]:
    parts = text.split(sep)
    out = [p + sep for p in parts[:-1]]
    if parts[-1]:
        out.append(parts[-1])
    return out


def _split(text: str, size: int, seps: list[str]) -> list[str]:
    if len(text) <= size:
        return [text]
    for i, sep in enumerate(seps):
        if sep == "":
            return [text[j : j + size] for j in range(0, len(text), size)]
        if sep in text:
            out: list[str] = []
            for piece in _keep_sep(text, sep):
                out.extend([piece] if len(piece) <= size else _split(piece, size, seps[i + 1 :]))
            return out
    return [text]


def _merge(pieces: list[str], size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for piece in pieces:
        if cur and cur_len + len(piece) > size:
            chunks.append("".join(cur).strip())
            while cur and (cur_len > overlap or cur_len + len(piece) > size):
                cur_len -= len(cur.pop(0))
        cur.append(piece)
        cur_len += len(piece)
    if cur:
        chunks.append("".join(cur).strip())
    return [c for c in chunks if c]


def split_text(text: str, size: int, overlap: int) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    return _merge(_split(text, size, _SEPARATORS), size, overlap)


def chunk_blocks(
    blocks: Iterable[TextBlock], *, size: int, overlap: int, min_chars: int = 15
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for block in blocks:
        for piece in split_text(block.text, size, overlap):
            if len(piece) < min_chars:
                continue
            chunks.append(
                Chunk(
                    text=piece,
                    index=len(chunks),
                    page=block.page,
                    section=block.section,
                    kind=block.kind,
                    image_id=block.image_id,
                )
            )
    return chunks
