from sophons.parsers import (
    Element,
    ParsedDocument,
    apply_extraction_repairs,
    evaluate_extraction_quality,
    propose_hyphen_repairs,
)


def parsed(text: str, parser: str, elements=()) -> ParsedDocument:
    return ParsedDocument(
        text=text,
        elements=elements
        or (Element(id="p-0", kind="paragraph", start=0, end=len(text)),),
        mime_type="application/pdf",
        parser=parser,
    )


def test_proposes_hyphen_only_with_independent_matching_context():
    primary = parsed(
        "Before softwareengineering agents remain reliable. After.", "docling"
    )
    alternative = parsed(
        "Before software-\nengineering agents remain reliable. After.", "pypdf"
    )
    report = evaluate_extraction_quality(primary, long_word_length=18)

    repairs = propose_hyphen_repairs(primary, report, [alternative])

    assert len(repairs) == 1
    repair = repairs[0]
    assert repair.original == "softwareengineering"
    assert repair.replacement == "software-engineering"
    assert repair.evidence_parser == "pypdf"
    assert "software- engineering" in repair.evidence_context

    unrelated = parsed("Elsewhere software-engineering has different neighbors.", "other")
    assert propose_hyphen_repairs(primary, report, [unrelated]) == ()


def test_applying_repair_preserves_original_and_remaps_all_offsets():
    text = "Before softwareengineering agents.\n\nAfter heading"
    boundary = text.index("After")
    primary = parsed(
        text,
        "docling",
        elements=(
            Element(id="p-0", kind="paragraph", start=0, end=boundary - 2),
            Element(id="h-1", kind="heading", start=boundary, end=len(text), level=1),
        ),
    )
    alternative = parsed(
        "Before software-engineering agents.\n\nAfter heading", "pypdf"
    )
    report = evaluate_extraction_quality(primary, long_word_length=18)
    repairs = propose_hyphen_repairs(primary, report, [alternative])

    repaired = apply_extraction_repairs(primary, repairs)

    assert primary.text == text
    assert "software-engineering" in repaired.text
    assert repaired.text_of(repaired.elements[0]) == "Before software-engineering agents."
    assert repaired.text_of(repaired.elements[1]) == "After heading"
    assert repaired.elements[1].start == boundary + 1
    assert repaired.metadata["extraction_repairs"][0]["original"] == "softwareengineering"
    assert "cross_extractor_repairs_applied" in repaired.quality_flags
