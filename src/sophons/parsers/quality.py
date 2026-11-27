from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

from sophons.parsers.elements import ParsedDocument


_WORDS = re.compile(r"(?u)\b[^\W\d_]+\b")
_REVIEW_FLAGS = frozenset(
    {
        "empty_page",
        "docling_warning",
        "layout_unresolved",
        "merged_cells_unresolved",
        "ocr_unreviewed",
        "structure_unresolved",
    }
)


class QualityVerdict(str, Enum):
    """Whether an extraction may pass automatically or needs intervention."""

    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


class QualityScope(str, Enum):
    """How much of the extraction a quality issue may affect."""

    DOCUMENT = "document"
    LOCALIZED = "localized"


@dataclass(frozen=True, slots=True)
class QualityIssue:
    """One measurable reason an extraction should not be accepted silently."""

    code: str
    severity: QualityVerdict
    message: str
    count: int = 1
    samples: tuple[str, ...] = ()
    scope: QualityScope = QualityScope.DOCUMENT
    blocks_acceptance: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity.value,
            "message": self.message,
            "count": self.count,
            "samples": list(self.samples),
            "scope": self.scope.value,
            "blocks_acceptance": self.blocks_acceptance,
        }


@dataclass(frozen=True, slots=True)
class ExtractionQualityReport:
    """Deterministic checks over one parsed document; no text is rewritten."""

    verdict: QualityVerdict
    metrics: dict[str, int | float | None]
    issues: tuple[QualityIssue, ...] = ()
    source_flag_counts: dict[str, int] = field(default_factory=dict)

    @property
    def acceptable(self) -> bool:
        return self.verdict is QualityVerdict.PASS

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "acceptable": self.acceptable,
            "metrics": dict(self.metrics),
            "issues": [issue.to_dict() for issue in self.issues],
            "source_flag_counts": dict(self.source_flag_counts),
        }


def _verdict(issues: list[QualityIssue] | tuple[QualityIssue, ...]) -> QualityVerdict:
    blocking = [issue for issue in issues if issue.blocks_acceptance]
    if any(issue.severity is QualityVerdict.FAIL for issue in blocking):
        return QualityVerdict.FAIL
    if blocking:
        return QualityVerdict.WARN
    return QualityVerdict.PASS


def corroborate_extraction_quality(
    report: ExtractionQualityReport,
    alternatives: list[ParsedDocument] | tuple[ParsedDocument, ...],
) -> ExtractionQualityReport:
    """Clear long-token warnings only when another extraction agrees exactly.

    Agreement is conservative: every flagged token must be present as a complete
    token in an alternative extraction. Unreported samples remain unresolved, so
    truncating a quality issue's samples can never cause accidental acceptance.
    """

    alternative_words = [set(_WORDS.findall(document.text)) for document in alternatives]
    issues: list[QualityIssue] = []
    for issue in report.issues:
        if issue.code != "unusually_long_words" or not alternative_words:
            issues.append(issue)
            continue
        corroborated = {
            sample for sample in issue.samples if any(sample in words for words in alternative_words)
        }
        unresolved = tuple(sample for sample in issue.samples if sample not in corroborated)
        unknown = max(issue.count - len(issue.samples), 0)
        remaining = len(unresolved) + unknown
        if remaining:
            issues.append(replace(issue, count=remaining, samples=unresolved))

    return replace(report, verdict=_verdict(issues), issues=tuple(issues))


def evaluate_extraction_quality(
    parsed: ParsedDocument,
    *,
    min_characters_per_page: int = 50,
    long_word_length: int = 18,
    sample_limit: int = 5,
) -> ExtractionQualityReport:
    """Measure obvious extraction defects without correcting or guessing text.

    A failed report contains deterministic corruption or unusable text. A warning
    report contains uncertainty that a routing policy should review or retry with
    another parser. Passing means only that these checks found no issue; it is not
    proof that reading order or wording is correct.
    """

    text = parsed.text
    issues: list[QualityIssue] = []
    page_indexes = {element.page_index for element in parsed.elements if element.page_index is not None}
    page_count = max(page_indexes) + 1 if page_indexes else None
    visible_characters = sum(not character.isspace() for character in text)

    if not text.strip():
        issues.append(
            QualityIssue("empty_text", QualityVerdict.FAIL, "No non-whitespace text was extracted")
        )

    nul_count = text.count("\x00")
    if nul_count:
        issues.append(
            QualityIssue(
                "nul_characters",
                QualityVerdict.FAIL,
                "NUL control characters occur in the extracted text",
                count=nul_count,
            )
        )

    replacement_count = text.count("\ufffd")
    if replacement_count:
        issues.append(
            QualityIssue(
                "replacement_characters",
                QualityVerdict.FAIL,
                "Unicode replacement characters indicate undecodable source text",
                count=replacement_count,
            )
        )

    controls = Counter(
        character
        for character in text
        if character != "\x00"
        and character not in "\n\r\t"
        and unicodedata.category(character) == "Cc"
    )
    if controls:
        issues.append(
            QualityIssue(
                "unexpected_control_characters",
                QualityVerdict.FAIL,
                "Unexpected control characters occur in the extracted text",
                count=sum(controls.values()),
                samples=tuple(repr(character) for character in list(controls)[:sample_limit]),
            )
        )

    characters_per_page = visible_characters / page_count if page_count else None
    if page_count and characters_per_page < min_characters_per_page and text.strip():
        issues.append(
            QualityIssue(
                "low_text_density",
                QualityVerdict.WARN,
                "The document has unusually little extracted text per page",
            )
        )

    words = _WORDS.findall(text)
    long_words = sorted(
        {word for word in words if len(word) >= long_word_length},
        key=lambda word: (-len(word), word.casefold()),
    )
    if long_words:
        issues.append(
            QualityIssue(
                "unusually_long_words",
                QualityVerdict.WARN,
                "Long alphabetic tokens may contain words joined during extraction",
                count=len(long_words),
                samples=tuple(long_words[:sample_limit]),
            )
        )

    source_flags = Counter(parsed.quality_flags)
    source_flags.update(flag for element in parsed.elements for flag in element.quality_flags)
    localized_flags = sorted(flag for flag in source_flags if flag == "merged_cells_unresolved")
    blocking_flags = sorted(
        flag for flag in source_flags if flag in _REVIEW_FLAGS and flag not in localized_flags
    )
    if blocking_flags:
        issues.append(
            QualityIssue(
                "extractor_quality_flags",
                QualityVerdict.WARN,
                "The parser reported extraction uncertainty",
                count=sum(source_flags[flag] for flag in blocking_flags),
                samples=tuple(blocking_flags[:sample_limit]),
            )
        )
    if localized_flags:
        issues.append(
            QualityIssue(
                "localized_quality_flags",
                QualityVerdict.WARN,
                "The parser reported limitations confined to specific elements",
                count=sum(source_flags[flag] for flag in localized_flags),
                samples=tuple(localized_flags[:sample_limit]),
                scope=QualityScope.LOCALIZED,
                blocks_acceptance=False,
            )
        )

    return ExtractionQualityReport(
        verdict=_verdict(issues),
        metrics={
            "characters": len(text),
            "visible_characters": visible_characters,
            "words": len(words),
            "page_count": page_count,
            "characters_per_page": round(characters_per_page, 2)
            if characters_per_page is not None
            else None,
        },
        issues=tuple(issues),
        source_flag_counts=dict(sorted(source_flags.items())),
    )
