from __future__ import annotations

from dataclasses import dataclass

from sophons.documents import Document
from sophons.parsers.elements import Element, ParsedDocument


@dataclass(frozen=True, slots=True)
class _Piece:
    element: Element
    start: int
    end: int


class HybridStructureSplitter:
    """Combine typed document structure with recursive prose splitting.

    Paragraphs and list items obey a hard character limit by falling back from
    paragraph boundaries to lines, sentences, words, and finally characters.
    Tables, code, and other non-prose elements remain intact and may be marked
    oversized. Headings are held for the following content, and footnotes are
    attached as metadata instead of emitted as context-free chunks.
    """

    def __init__(
        self,
        *,
        max_chunk_size: int = 1000,
        separators: tuple[str, ...] = ("\n\n", "\n", ". ", " ", ""),
        splittable_kinds: frozenset[str] = frozenset({"paragraph", "list_item"}),
    ) -> None:
        if max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be greater than 0")
        if not separators or separators[-1] != "":
            raise ValueError("separators must end with an empty-string fallback")
        self.max_chunk_size = max_chunk_size
        self.separators = separators
        self.splittable_kinds = splittable_kinds

    def split_parsed(
        self,
        parsed: ParsedDocument,
        *,
        id: str | None = None,
        metadata: dict | None = None,
    ) -> list[Document]:
        """Split a parsed document while retaining source provenance."""
        parent_id = id if id is not None else parsed.source
        base = {
            key: value
            for key, value in {
                "source": parsed.source,
                "mime_type": parsed.mime_type,
                "parser": parsed.parser,
                **parsed.metadata,
                **(metadata or {}),
            }.items()
            if value is not None
        }
        paths = parsed.heading_paths()
        chunks: list[Document] = []
        pending: list[_Piece] = []
        pending_footnotes: list[dict] = []

        def render(pieces: list[_Piece]) -> str:
            content = ""
            previous: _Piece | None = None
            for piece in pieces:
                body = parsed.text[piece.start : piece.end].strip()
                if not body:
                    continue
                continued = (
                    previous is not None
                    and piece.element.metadata.get("continued_from") == previous.element.id
                )
                separator = " " if continued else "\n\n" if content else ""
                content += separator + body
                previous = piece
            return content

        def footnote_record(element: Element) -> dict:
            return {
                "element_id": element.id,
                "text": parsed.text_of(element).strip(),
                "start": element.start,
                "end": element.end,
                **({"page": element.page_index + 1} if element.page_index is not None else {}),
            }

        def emit() -> None:
            if not pending:
                return
            content = render(pending)
            if not content:
                pending.clear()
                pending_footnotes.clear()
                return
            index = len(chunks)
            start = min(piece.start for piece in pending)
            end = max(piece.end for piece in pending)
            pages = parsed.page_indexes(start, end)
            page_metadata = {}
            if pages:
                numbers = [page + 1 for page in pages]
                page_metadata = {
                    "pages": numbers,
                    "page": numbers[0],
                    "start_page": numbers[0],
                    "end_page": numbers[-1],
                }
            elements = [piece.element for piece in pending]
            element_ids = list(dict.fromkeys(element.id for element in elements))
            flags = sorted({flag for element in elements for flag in element.quality_flags})
            chunk_metadata = {
                **base,
                **page_metadata,
                "parent_id": parent_id,
                "chunk_index": index,
                "heading_path": list(paths[elements[-1].id]),
                "block_types": [element.kind for element in elements],
                "element_ids": element_ids,
                "start": start,
                "end": end,
                "methods": sorted({element.method for element in elements}),
                "oversized": len(content) > self.max_chunk_size,
            }
            if flags:
                chunk_metadata["quality_flags"] = flags
            if pending_footnotes:
                chunk_metadata["footnotes"] = list(pending_footnotes)
            chunks.append(
                Document(
                    content=content,
                    id=f"{parent_id}#hybrid_{index}" if parent_id is not None else None,
                    metadata=chunk_metadata,
                )
            )
            pending.clear()
            pending_footnotes.clear()

        def attach_footnote(element: Element) -> None:
            record = footnote_record(element)
            footnote_path = list(paths[element.id])
            if pending and list(paths[pending[-1].element.id]) == footnote_path:
                pending_footnotes.append(record)
                return
            if chunks and chunks[-1].metadata.get("heading_path") == footnote_path:
                existing = list(chunks[-1].metadata.get("footnotes", []))
                chunks[-1] = chunks[-1].with_metadata(footnotes=[*existing, record])
                return
            pending_footnotes.append(record)

        for element in parsed.leaves():
            body = parsed.text_of(element)
            if not body.strip():
                continue

            if element.kind == "heading":
                emit()
                pending.append(_Piece(element, element.start, element.end))
                continue

            if element.kind == "footnote":
                attach_footnote(element)
                continue

            spans = [(element.start, element.end)]
            if element.kind in self.splittable_kinds:
                heading_size = len(render(pending))
                first_limit = self.max_chunk_size
                if pending and all(piece.element.kind == "heading" for piece in pending):
                    first_limit = max(1, self.max_chunk_size - heading_size - 2)
                spans = self._split_with_first_limit(
                    parsed.text,
                    element.start,
                    element.end,
                    first_limit,
                )

            for start, end in spans:
                piece = _Piece(element, start, end)
                candidate = render([*pending, piece])
                if pending and len(candidate) > self.max_chunk_size:
                    headings_only = all(item.element.kind == "heading" for item in pending)
                    protected = element.kind not in self.splittable_kinds
                    if not (headings_only and protected):
                        emit()
                        candidate = render([piece])
                pending.append(piece)
                if len(candidate) > self.max_chunk_size:
                    emit()

        emit()
        return chunks

    def _split_with_first_limit(
        self,
        text: str,
        start: int,
        end: int,
        first_limit: int,
    ) -> list[tuple[int, int]]:
        start, end = self._trim(text, start, end)
        if start >= end:
            return []
        if end - start <= first_limit:
            return [(start, end)]
        first = self._split_range(text, start, end, first_limit)[0]
        remainder_start, remainder_end = self._trim(text, first[1], end)
        if remainder_start >= remainder_end:
            return [first]
        return [first, *self._split_range(text, remainder_start, remainder_end, self.max_chunk_size)]

    def _split_range(
        self,
        text: str,
        start: int,
        end: int,
        limit: int,
    ) -> list[tuple[int, int]]:
        atoms = self._split_recursive(text, start, end, limit, self.separators)
        packed: list[tuple[int, int]] = []
        for atom_start, atom_end in atoms:
            if packed and atom_end - packed[-1][0] <= limit:
                packed[-1] = (packed[-1][0], atom_end)
            else:
                packed.append((atom_start, atom_end))
        return packed

    def _split_recursive(
        self,
        text: str,
        start: int,
        end: int,
        limit: int,
        separators: tuple[str, ...],
    ) -> list[tuple[int, int]]:
        start, end = self._trim(text, start, end)
        if start >= end:
            return []
        if end - start <= limit:
            return [(start, end)]

        separator = separators[0]
        remaining = separators[1:]
        if separator == "":
            return [(position, min(position + limit, end)) for position in range(start, end, limit)]
        if separator not in text[start:end]:
            return self._split_recursive(text, start, end, limit, remaining)

        raw: list[tuple[int, int]] = []
        cursor = start
        while cursor < end:
            index = text.find(separator, cursor, end)
            if index < 0:
                raw.append((cursor, end))
                break
            boundary = index + len(separator)
            raw.append((cursor, boundary))
            cursor = boundary

        pieces: list[tuple[int, int]] = []
        for piece_start, piece_end in raw:
            piece_start, piece_end = self._trim(text, piece_start, piece_end)
            if piece_start >= piece_end:
                continue
            if piece_end - piece_start <= limit:
                pieces.append((piece_start, piece_end))
            else:
                pieces.extend(
                    self._split_recursive(
                        text,
                        piece_start,
                        piece_end,
                        limit,
                        remaining,
                    )
                )
        return pieces

    @staticmethod
    def _trim(text: str, start: int, end: int) -> tuple[int, int]:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        return start, end
