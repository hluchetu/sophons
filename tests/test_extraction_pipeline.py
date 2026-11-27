import pytest

from sophons.errors import LoaderError
from sophons.parsers import (
    AttemptStatus,
    Blob,
    Element,
    ExtractionPipeline,
    ExtractionQualityReport,
    ExtractionStatus,
    ParsedDocument,
    ParserDeclined,
    ParserRegistry,
    QualityIssue,
    QualityVerdict,
)


def parsed(text: str, parser: str) -> ParsedDocument:
    return ParsedDocument(
        text=text,
        elements=(Element(id=f"{parser}-0", kind="paragraph", start=0, end=len(text)),),
        mime_type="application/pdf",
        parser=parser,
    )


class FakeParser:
    def __init__(self, name: str, outcome):
        self.name = name
        self.outcome = outcome

    def parse(self, blob):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return parsed(self.outcome, self.name)


def report(verdict: QualityVerdict) -> ExtractionQualityReport:
    issues = () if verdict is QualityVerdict.PASS else (
        QualityIssue("test", verdict, "test quality outcome"),
    )
    return ExtractionQualityReport(verdict=verdict, metrics={}, issues=issues)


def registry(*parsers) -> ParserRegistry:
    found = ParserRegistry()
    for parser in parsers:
        found.register("application/pdf", parser)
    return found


def test_retries_warning_and_accepts_later_passing_extraction():
    verdicts = {"joined text": QualityVerdict.WARN, "good text": QualityVerdict.PASS}
    pipeline = ExtractionPipeline(
        registry(FakeParser("layout", "joined text"), FakeParser("pdf", "good text")),
        evaluator=lambda document: report(verdicts[document.text]),
        cleaners=[],
    )

    result = pipeline.extract(Blob(b"pdf", "application/pdf"))

    assert result.status is ExtractionStatus.ACCEPTED
    assert result.document.text == "good text"
    assert result.attempt.parser == "pdf"
    assert [attempt.parser for attempt in result.attempts] == ["layout", "pdf"]


def test_quarantines_best_candidate_when_no_extraction_passes():
    verdicts = {"corrupt": QualityVerdict.FAIL, "uncertain": QualityVerdict.WARN}
    pipeline = ExtractionPipeline(
        registry(FakeParser("pdf", "corrupt"), FakeParser("layout", "uncertain")),
        evaluator=lambda document: report(verdicts[document.text]),
        cleaners=[],
    )

    result = pipeline.extract(Blob(b"pdf", "application/pdf"))

    assert result.status is ExtractionStatus.QUARANTINED
    assert result.document.text == "uncertain"
    assert result.quality.verdict is QualityVerdict.WARN
    assert len(result.attempts) == 2


def test_decline_is_recorded_before_trying_the_next_parser():
    pipeline = ExtractionPipeline(
        registry(
            FakeParser("first", ParserDeclined("no text layer")),
            FakeParser("second", "readable"),
        ),
        evaluator=lambda document: report(QualityVerdict.PASS),
        cleaners=[],
    )

    result = pipeline.extract(Blob(b"pdf", "application/pdf"))

    assert result.status is ExtractionStatus.ACCEPTED
    assert result.attempts[0].status is AttemptStatus.DECLINED
    assert result.attempts[0].reason == "no text layer"
    assert result.attempts[1].status is AttemptStatus.EVALUATED


def test_all_declined_preserves_reasons_and_operational_errors_are_not_hidden():
    declined = ExtractionPipeline(
        registry(FakeParser("first", ParserDeclined("a")), FakeParser("second", ParserDeclined("b"))),
        cleaners=[],
    )
    with pytest.raises(ParserDeclined) as error:
        declined.extract(Blob(b"pdf", "application/pdf"))
    assert error.value.details == {"declined": ["first: a", "second: b"]}

    broken = ExtractionPipeline(
        registry(FakeParser("broken", LoaderError("backend failed")), FakeParser("next", "good")),
        cleaners=[],
    )
    with pytest.raises(LoaderError, match="backend failed"):
        broken.extract(Blob(b"pdf", "application/pdf"))


def test_matching_long_token_across_extractors_clears_false_positive_quarantine():
    def evaluator(document):
        from sophons.parsers import evaluate_extraction_quality

        return evaluate_extraction_quality(document, long_word_length=18)

    pipeline = ExtractionPipeline(
        registry(
            FakeParser("layout", "Author Christodoulopoulos wrote this."),
            FakeParser("pdf", "Author Christodoulopoulos wrote this too."),
        ),
        evaluator=evaluator,
        cleaners=[],
    )

    result = pipeline.extract(Blob(b"pdf", "application/pdf"))

    assert result.status is ExtractionStatus.ACCEPTED
    assert result.attempt.parser == "layout"
    assert len(result.attempts) == 2
