from sophons.parsers import (
    Blob,
    Element,
    ParsedDocument,
    QualityScope,
    QualityVerdict,
    corroborate_extraction_quality,
    evaluate_extraction_quality,
    page_document,
)


def document(text: str, *, flags: tuple[str, ...] = ()) -> ParsedDocument:
    elements = (
        Element(id="paragraph-0", kind="paragraph", start=0, end=len(text)),
    ) if text else ()
    return ParsedDocument(
        text=text,
        elements=elements,
        mime_type="text/plain",
        parser="test",
        quality_flags=flags,
    )


def issue_codes(report):
    return {issue.code for issue in report.issues}


def test_clean_extraction_passes_with_json_safe_report():
    report = evaluate_extraction_quality(document("A short, ordinary paragraph."))

    assert report.verdict is QualityVerdict.PASS
    assert report.acceptable is True
    assert report.to_dict()["verdict"] == "pass"
    assert report.metrics["words"] == 4


def test_empty_and_corrupt_text_fail_deterministically():
    empty = evaluate_extraction_quality(document(""))
    corrupt = evaluate_extraction_quality(document("good\x00bad\ufffd\x07"))

    assert empty.verdict is QualityVerdict.FAIL
    assert issue_codes(empty) == {"empty_text"}
    assert corrupt.verdict is QualityVerdict.FAIL
    assert issue_codes(corrupt) == {
        "nul_characters",
        "replacement_characters",
        "unexpected_control_characters",
    }


def test_joined_word_heuristic_warns_but_does_not_claim_corruption():
    report = evaluate_extraction_quality(
        document("The runtimesubstituting layer surrounds the model."),
        long_word_length=18,
    )

    assert report.verdict is QualityVerdict.WARN
    issue = next(issue for issue in report.issues if issue.code == "unusually_long_words")
    assert issue.samples == ("runtimesubstituting",)


def test_parser_flags_and_low_page_density_require_review():
    parsed = page_document(
        Blob(b"pdf", "application/pdf"),
        [("tiny", "pdf"), ("", "pdf")],
        parser="pypdf",
    )
    report = evaluate_extraction_quality(parsed, min_characters_per_page=50)

    assert report.verdict is QualityVerdict.WARN
    assert report.metrics["page_count"] == 2
    assert {"low_text_density", "extractor_quality_flags"} <= issue_codes(report)
    assert report.source_flag_counts["empty_page"] == 1
    assert report.source_flag_counts["layout_unresolved"] >= 1


def test_localized_table_limitations_are_reported_without_blocking_acceptance():
    base = document("Reliable prose beside a complex table.")
    table = Element(
        id="table-0",
        kind="table",
        start=0,
        end=len(base.text),
        quality_flags=("merged_cells_unresolved",),
    )
    parsed = ParsedDocument(
        text=base.text,
        elements=(table,),
        mime_type=base.mime_type,
        parser=base.parser,
    )

    report = evaluate_extraction_quality(parsed)

    assert report.verdict is QualityVerdict.PASS
    assert report.acceptable is True
    issue = next(issue for issue in report.issues if issue.code == "localized_quality_flags")
    assert issue.scope is QualityScope.LOCALIZED
    assert issue.blocks_acceptance is False
    assert issue.samples == ("merged_cells_unresolved",)


def test_independent_extraction_can_corroborate_a_legitimate_long_token():
    primary = document("James Christodoulopoulos wrote the paper.")
    report = evaluate_extraction_quality(primary, long_word_length=18)

    corroborated = corroborate_extraction_quality(
        report, [document("The author Christodoulopoulos appears here too.")]
    )

    assert report.verdict is QualityVerdict.WARN
    assert corroborated.verdict is QualityVerdict.PASS
    assert corroborated.issues == ()


def test_uncorroborated_or_unreported_long_tokens_remain_blocking():
    primary = document("softwareengineering and runtimesubstituting are damaged")
    report = evaluate_extraction_quality(primary, long_word_length=18, sample_limit=1)

    reconciled = corroborate_extraction_quality(
        report, [document("software-engineering and runtime-substituting are correct")]
    )

    assert reconciled.verdict is QualityVerdict.WARN
    issue = next(issue for issue in reconciled.issues if issue.code == "unusually_long_words")
    assert issue.count == 2
