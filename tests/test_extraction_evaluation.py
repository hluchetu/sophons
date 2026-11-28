import pytest

from sophons.parsers import (
    Blob,
    Element,
    ParsedDocument,
    compare_extractors,
    edit_distance,
    evaluate_extraction,
)


def document(text, *, parser="test", kind="paragraph", flags=()):
    return ParsedDocument(
        text=text,
        elements=(Element("element-0", kind, 0, len(text), quality_flags=flags),),
        mime_type="image/png",
        parser=parser,
    )


def test_edit_distance_counts_operations_for_characters_and_words():
    assert edit_distance("rabbit", "rabbot") == 1
    assert edit_distance("rabbit", "rabits") == 2
    assert edit_distance(["the", "rabbit"], ["a", "rabbit"]) == 1


def test_extraction_evaluation_reports_accuracy_and_structure_separately():
    reference = "The rabbit eats hay."
    parsed = document("The rabbit eats hdy.", parser="ocr", flags=("ocr_unreviewed",))

    result = evaluate_extraction(parsed, reference)

    assert result.character_errors == 1
    assert result.character_error_rate == pytest.approx(1 / len(reference))
    assert result.word_errors == 1
    assert result.word_error_rate == pytest.approx(1 / 4)
    assert result.element_counts == {"paragraph": 1}
    assert result.quality_flags == ("ocr_unreviewed",)


def test_whitespace_is_normalized_but_exact_mode_can_measure_it():
    parsed = document("Heading\n\nRabbit housing")
    reference = "Heading Rabbit housing"

    assert evaluate_extraction(parsed, reference).character_error_rate == 0
    assert evaluate_extraction(
        parsed, reference, normalize_whitespace=False
    ).character_error_rate > 0


def test_reference_must_be_human_verified_non_empty_text():
    with pytest.raises(ValueError, match="non-empty reference"):
        evaluate_extraction(document("invented"), "  ")


def test_compare_extractors_runs_each_parser_on_the_same_blob():
    class FakeParser:
        def __init__(self, name, text, kind):
            self.name = name
            self.text = text
            self.kind = kind
            self.seen = []

        def parse(self, blob):
            self.seen.append(blob.checksum)
            return document(self.text, parser=self.name, kind=self.kind)

    plain = FakeParser("ocr", "Rabbit housing", "paragraph")
    structured = FakeParser("docling", "Rabbit housing", "heading")
    blob = Blob(b"same-image", "image/png")

    results = compare_extractors(
        blob,
        {"tesseract": plain, "docling_tesseract": structured},
        "Rabbit housing",
    )

    assert results["tesseract"].character_error_rate == 0
    assert results["docling_tesseract"].element_counts == {"heading": 1}
    assert results["tesseract"].elapsed_seconds is not None
    assert plain.seen == structured.seen == [blob.checksum]
