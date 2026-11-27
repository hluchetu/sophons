from sophons.parsers import Blob, MarkdownParser
from sophons.parsers.elements import Element, ParsedDocument
from sophons.splitters import HybridStructureSplitter


def parsed(text: str, elements: list[Element]) -> ParsedDocument:
    return ParsedDocument(
        text=text,
        elements=tuple(elements),
        mime_type="application/pdf",
        parser="test",
        source="paper.pdf",
    ).validate()


def test_oversized_paragraph_uses_recursive_fallback_and_keeps_offsets():
    source = "1 Background\nFirst sentence is short. Second sentence is also short."
    heading_end = source.index("\n")
    document = parsed(
        source,
        [
            Element("h", "heading", 0, heading_end, level=1, page_index=0),
            Element("p", "paragraph", heading_end + 1, len(source), page_index=0),
        ],
    )

    chunks = HybridStructureSplitter(max_chunk_size=42).split_parsed(document)

    assert all(len(chunk.content) <= 42 for chunk in chunks)
    assert chunks[0].content.startswith("1 Background\n\nFirst sentence")
    assert all(chunk.metadata["heading_path"] == ["1 Background"] for chunk in chunks)
    assert chunks[0].metadata["start"] == 0
    assert chunks[-1].metadata["end"] == len(source)
    assert not any(chunk.metadata["oversized"] for chunk in chunks)


def test_footnote_is_metadata_not_a_context_free_chunk():
    source = "1 Intro\nMain claim.\nA supporting footnote."
    heading_end = source.index("\n")
    paragraph_end = source.index("\n", heading_end + 1)
    document = parsed(
        source,
        [
            Element("h", "heading", 0, heading_end, level=1, page_index=0),
            Element("p", "paragraph", heading_end + 1, paragraph_end, page_index=0),
            Element("f", "footnote", paragraph_end + 1, len(source), page_index=0),
        ],
    )

    chunks = HybridStructureSplitter(max_chunk_size=100).split_parsed(document)

    assert len(chunks) == 1
    assert "footnote" not in chunks[0].content
    assert chunks[0].metadata["footnotes"] == [
        {
            "element_id": "f",
            "text": "A supporting footnote.",
            "start": paragraph_end + 1,
            "end": len(source),
            "page": 1,
        }
    ]


def test_oversized_table_stays_intact_with_its_heading():
    markdown = b"# Results\n\n| Name | Score |\n| --- | --- |\n| DPR | 82 |"
    document = MarkdownParser().parse(Blob(markdown, "text/markdown", source="results.md"))

    chunks = HybridStructureSplitter(max_chunk_size=20).split_parsed(document)

    assert len(chunks) == 1
    assert chunks[0].content.startswith("Results\n\n| Name | Score |")
    assert chunks[0].metadata["oversized"] is True
    assert chunks[0].metadata["block_types"] == ["heading", "table"]


def test_invalid_configuration_is_rejected():
    try:
        HybridStructureSplitter(max_chunk_size=0)
    except ValueError as error:
        assert "greater than 0" in str(error)
    else:
        raise AssertionError("expected max_chunk_size validation")

    try:
        HybridStructureSplitter(separators=(" ",))
    except ValueError as error:
        assert "empty-string fallback" in str(error)
    else:
        raise AssertionError("expected separator validation")
