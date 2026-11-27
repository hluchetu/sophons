import json

import pytest

from sophons.parsers import (
    AttemptStatus,
    Blob,
    Element,
    ExtractionArtifactStore,
    ExtractionAttempt,
    ExtractionQualityReport,
    ExtractionResult,
    ExtractionStatus,
    ParsedDocument,
    QualityIssue,
    QualityVerdict,
)


def document(text: str, parser: str) -> ParsedDocument:
    return ParsedDocument(
        text=text,
        elements=(Element(id="p-0", kind="paragraph", start=0, end=len(text)),),
        mime_type="application/pdf",
        parser=parser,
        source="upload.pdf",
    )


def quality(verdict: QualityVerdict) -> ExtractionQualityReport:
    issues = () if verdict is QualityVerdict.PASS else (
        QualityIssue("joined_words", verdict, "Possible joined words", samples=("wordjoin",)),
    )
    return ExtractionQualityReport(verdict=verdict, metrics={"characters": 4}, issues=issues)


def result(status: ExtractionStatus) -> ExtractionResult:
    selected_verdict = (
        QualityVerdict.PASS if status is ExtractionStatus.ACCEPTED else QualityVerdict.WARN
    )
    warning = ExtractionAttempt(
        parser="docling",
        status=AttemptStatus.EVALUATED,
        duration_seconds=1.25,
        document=document("text", "docling"),
        quality=quality(selected_verdict),
    )
    declined = ExtractionAttempt(
        parser="other/parser",
        status=AttemptStatus.DECLINED,
        duration_seconds=0.1,
        reason="not readable",
    )
    return ExtractionResult(status=status, selected_attempt=0, attempts=(warning, declined))


def test_stores_quarantine_with_selected_output_and_every_attempt(tmp_path):
    blob = Blob(b"%PDF", "application/pdf", source="s3://bucket/upload.pdf")
    stored = ExtractionArtifactStore(tmp_path).save(
        blob, result(ExtractionStatus.QUARANTINED), run_id="test-run"
    )

    assert stored.path == tmp_path / "quarantined" / blob.checksum / "test-run"
    assert (stored.path / "selected" / "text.txt").read_text() == "text"
    assert (stored.path / "attempts" / "00-docling" / "document.json").is_file()
    assert (stored.path / "attempts" / "01-other-parser" / "attempt.json").is_file()
    assert not (stored.path / "source.pdf").exists()  # originals remain in source storage

    manifest = json.loads((stored.path / "manifest.json").read_text())
    assert manifest["schema_version"] == "extraction-artifact-v3"
    assert manifest["status"] == "quarantined"
    assert manifest["source"] == "s3://bucket/upload.pdf"
    assert manifest["source_checksum"] == blob.checksum
    assert manifest["selected_parser"] == "docling"
    assert manifest["attempts"][1]["reason"] == "not readable"


def test_artifacts_are_immutable_and_run_ids_cannot_escape_the_store(tmp_path):
    blob = Blob(b"%PDF", "application/pdf")
    store = ExtractionArtifactStore(tmp_path)
    extraction = result(ExtractionStatus.ACCEPTED)

    store.save(blob, extraction, run_id="same")
    with pytest.raises(FileExistsError):
        store.save(blob, extraction, run_id="same")
    with pytest.raises(ValueError, match="run_id"):
        store.save(blob, extraction, run_id="../escape")

    assert not (tmp_path.parent / "escape").exists()
