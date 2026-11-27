from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from enum import Enum
from time import perf_counter

from sophons.errors import UnsupportedFileTypeError
from sophons.parsers.base import ParserDeclined, ParserRegistry
from sophons.parsers.blob import Blob
from sophons.parsers.cleaners import Cleaner, clean
from sophons.parsers.elements import ParsedDocument
from sophons.parsers.quality import (
    ExtractionQualityReport,
    QualityVerdict,
    corroborate_extraction_quality,
    evaluate_extraction_quality,
)
from sophons.parsers.repairs import (
    ExtractionRepair,
    apply_extraction_repairs,
    propose_hyphen_repairs,
)


class ExtractionStatus(str, Enum):
    """Final state of a quality-routed extraction."""

    ACCEPTED = "accepted"
    QUARANTINED = "quarantined"


class AttemptStatus(str, Enum):
    """What happened when one parser was given the document."""

    EVALUATED = "evaluated"
    DECLINED = "declined"


@dataclass(frozen=True, slots=True)
class ExtractionAttempt:
    """One parser execution and the evidence needed to audit its outcome."""

    parser: str
    status: AttemptStatus
    duration_seconds: float
    document: ParsedDocument | None = None
    repaired_document: ParsedDocument | None = None
    repairs: tuple[ExtractionRepair, ...] = ()
    quality: ExtractionQualityReport | None = None
    reason: str | None = None

    @property
    def effective_document(self) -> ParsedDocument | None:
        return self.repaired_document or self.document


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """Accepted output or quarantined best candidate, with full attempt history."""

    status: ExtractionStatus
    selected_attempt: int
    attempts: tuple[ExtractionAttempt, ...]

    def __post_init__(self) -> None:
        if not self.attempts:
            raise ValueError("ExtractionResult requires at least one attempt")
        if not 0 <= self.selected_attempt < len(self.attempts):
            raise ValueError("selected_attempt lies outside the attempt history")
        selected = self.attempts[self.selected_attempt]
        if selected.effective_document is None or selected.quality is None:
            raise ValueError("The selected attempt must contain a document and quality report")
        passed = selected.quality.verdict is QualityVerdict.PASS
        if self.status is ExtractionStatus.ACCEPTED and not passed:
            raise ValueError("An accepted extraction requires a passing quality report")
        if self.status is ExtractionStatus.QUARANTINED and passed:
            raise ValueError("A passing extraction must not be quarantined")

    @property
    def attempt(self) -> ExtractionAttempt:
        return self.attempts[self.selected_attempt]

    @property
    def document(self) -> ParsedDocument:
        document = self.attempt.effective_document
        if document is None:  # Construction keeps this impossible for a selected attempt.
            raise RuntimeError("The selected extraction attempt has no document")
        return document

    @property
    def quality(self) -> ExtractionQualityReport:
        quality = self.attempt.quality
        if quality is None:  # Construction keeps this impossible for a selected attempt.
            raise RuntimeError("The selected extraction attempt has no quality report")
        return quality


class ExtractionPipeline:
    """Try registered parsers until quality passes, otherwise quarantine the best result.

    Parser exceptions other than ``ParserDeclined`` remain errors: a broken or
    misconfigured extractor must not be hidden by silently falling through. The
    pipeline never corrects text. Cleaners may annotate structure before quality
    evaluation, while preserving the parser's text and offsets.
    """

    def __init__(
        self,
        registry: ParserRegistry,
        *,
        evaluator: Callable[[ParsedDocument], ExtractionQualityReport] = (
            evaluate_extraction_quality
        ),
        cleaners: Iterable[Cleaner] | None = None,
    ) -> None:
        self.registry = registry
        self.evaluator = evaluator
        self.cleaners = None if cleaners is None else tuple(cleaners)

    def extract(self, blob: Blob) -> ExtractionResult:
        parsers = self.registry.parsers_for(blob.mime_type)
        if not parsers:
            raise UnsupportedFileTypeError(
                f"No parser is registered for {blob.mime_type}",
                details={"mime_type": blob.mime_type},
            )

        attempts: list[ExtractionAttempt] = []
        candidates: list[int] = []
        declined: list[str] = []

        for parser in parsers:
            started = perf_counter()
            try:
                parsed = parser.parse(blob).validate()
            except ParserDeclined as error:
                reason = str(error)
                declined.append(f"{parser.name}: {reason}")
                attempts.append(
                    ExtractionAttempt(
                        parser=parser.name,
                        status=AttemptStatus.DECLINED,
                        duration_seconds=perf_counter() - started,
                        reason=reason,
                    )
                )
                continue

            prepared = clean(parsed, self.cleaners)
            quality = self.evaluator(prepared)
            attempts.append(
                ExtractionAttempt(
                    parser=parser.name,
                    status=AttemptStatus.EVALUATED,
                    duration_seconds=perf_counter() - started,
                    document=prepared,
                    quality=quality,
                )
            )
            candidates.append(len(attempts) - 1)
            if quality.verdict is QualityVerdict.PASS:
                return ExtractionResult(
                    status=ExtractionStatus.ACCEPTED,
                    selected_attempt=candidates[-1],
                    attempts=tuple(attempts),
                )

        if not candidates:
            raise ParserDeclined(
                f"No registered parser could read this {blob.mime_type} file",
                details={"declined": declined},
            )

        # A second extractor can disprove a long-token false positive without
        # claiming that either extraction is globally correct.
        for index in candidates:
            attempt = attempts[index]
            alternatives = [
                attempts[other].document
                for other in candidates
                if other != index and attempts[other].document is not None
            ]
            reconciled = corroborate_extraction_quality(attempt.quality, alternatives)
            attempts[index] = replace(attempt, quality=reconciled)

        # Repair only a missing hyphen directly evidenced by another extractor
        # in matching local context. Original attempt documents stay untouched.
        for index in candidates:
            attempt = attempts[index]
            if attempt.document is None or attempt.quality is None:
                continue
            alternatives = [
                attempts[other].document
                for other in candidates
                if other != index and attempts[other].document is not None
            ]
            repairs = propose_hyphen_repairs(attempt.document, attempt.quality, alternatives)
            if not repairs:
                continue
            repaired = apply_extraction_repairs(attempt.document, repairs)
            quality = self.evaluator(repaired)
            quality = corroborate_extraction_quality(quality, alternatives)
            attempts[index] = replace(
                attempt,
                repaired_document=repaired,
                repairs=repairs,
                quality=quality,
            )

        for index in candidates:
            quality = attempts[index].quality
            if quality and quality.verdict is QualityVerdict.PASS:
                return ExtractionResult(
                    status=ExtractionStatus.ACCEPTED,
                    selected_attempt=index,
                    attempts=tuple(attempts),
                )

        # WARN is a better review candidate than FAIL; registration order breaks ties.
        selected = min(
            candidates,
            key=lambda index: (
                0
                if attempts[index].quality
                and attempts[index].quality.verdict is QualityVerdict.WARN
                else 1,
                index,
            ),
        )
        return ExtractionResult(
            status=ExtractionStatus.QUARANTINED,
            selected_attempt=selected,
            attempts=tuple(attempts),
        )
