from __future__ import annotations

import re
from dataclasses import dataclass, replace

from sophons.parsers.elements import ParsedDocument
from sophons.parsers.quality import ExtractionQualityReport


_HYPHENS = "-‐‑‒–—"
_WORD = re.compile(r"(?u)[^\W\d_]+")


@dataclass(frozen=True, slots=True)
class ExtractionRepair:
    """One text edit supported by a second extractor and matching local context."""

    start: int
    end: int
    original: str
    replacement: str
    evidence_parser: str
    evidence_start: int
    evidence_end: int
    source_context: str
    evidence_context: str
    rule: str = "cross-extractor-hyphen-recovery-v1"

    def to_dict(self) -> dict[str, object]:
        return {
            "start": self.start,
            "end": self.end,
            "original": self.original,
            "replacement": self.replacement,
            "evidence_parser": self.evidence_parser,
            "evidence_start": self.evidence_start,
            "evidence_end": self.evidence_end,
            "source_context": self.source_context,
            "evidence_context": self.evidence_context,
            "rule": self.rule,
        }


def propose_hyphen_repairs(
    primary: ParsedDocument,
    report: ExtractionQualityReport,
    alternatives: list[ParsedDocument] | tuple[ParsedDocument, ...],
    *,
    context_words: int = 4,
    minimum_context_matches: int = 2,
) -> tuple[ExtractionRepair, ...]:
    """Propose missing-hyphen repairs using independent extraction evidence."""

    suspicious = {
        sample
        for issue in report.issues
        if issue.code == "unusually_long_words"
        for sample in issue.samples
    }
    proposals: list[ExtractionRepair] = []
    for token in sorted(suspicious):
        source_matches = list(
            re.finditer(rf"(?<![^\W\d_]){re.escape(token)}(?![^\W\d_])", primary.text)
        )
        for source_match in source_matches:
            source_neighbors = _neighbors(
                primary.text, source_match.start(), source_match.end(), context_words
            )
            candidates: list[tuple[int, ParsedDocument, re.Match[str], str]] = []
            for alternative in alternatives:
                for split in range(2, len(token) - 1):
                    left, right = token[:split], token[split:]
                    pattern = re.compile(
                        rf"(?<![^\W\d_]){re.escape(left)}\s*([{re.escape(_HYPHENS)}])"
                        rf"\s*{re.escape(right)}(?![^\W\d_])"
                    )
                    for evidence_match in pattern.finditer(alternative.text):
                        evidence_neighbors = _neighbors(
                            alternative.text,
                            evidence_match.start(),
                            evidence_match.end(),
                            context_words,
                        )
                        score = _context_score(source_neighbors, evidence_neighbors)
                        if score >= minimum_context_matches:
                            replacement = left + evidence_match.group(1) + right
                            candidates.append((score, alternative, evidence_match, replacement))
            if not candidates:
                continue
            score, evidence, evidence_match, replacement = max(
                candidates, key=lambda candidate: candidate[0]
            )
            del score
            proposals.append(
                ExtractionRepair(
                    start=source_match.start(),
                    end=source_match.end(),
                    original=source_match.group(),
                    replacement=replacement,
                    evidence_parser=evidence.parser,
                    evidence_start=evidence_match.start(),
                    evidence_end=evidence_match.end(),
                    source_context=_context(primary.text, source_match.start(), source_match.end()),
                    evidence_context=_context(
                        evidence.text, evidence_match.start(), evidence_match.end()
                    ),
                )
            )
    return tuple(sorted(proposals, key=lambda proposal: proposal.start))


def apply_extraction_repairs(
    parsed: ParsedDocument, repairs: list[ExtractionRepair] | tuple[ExtractionRepair, ...]
) -> ParsedDocument:
    """Apply verified non-overlapping edits and remap every element offset."""

    ordered = tuple(sorted(repairs, key=lambda repair: repair.start))
    previous_end = 0
    parts: list[str] = []
    position = 0
    for repair in ordered:
        if repair.start < previous_end:
            raise ValueError("Extraction repairs overlap")
        if parsed.text[repair.start : repair.end] != repair.original:
            raise ValueError("Extraction repair no longer matches the source text")
        parts.extend((parsed.text[position : repair.start], repair.replacement))
        position = repair.end
        previous_end = repair.end
    if not ordered:
        return parsed
    parts.append(parsed.text[position:])
    text = "".join(parts)

    elements = tuple(
        replace(
            element,
            start=_move_offset(element.start, ordered, end=False),
            end=_move_offset(element.end, ordered, end=True),
        )
        for element in parsed.elements
    )
    history = list(parsed.metadata.get("extraction_repairs", []))
    history.extend(repair.to_dict() for repair in ordered)
    return replace(
        parsed,
        text=text,
        elements=elements,
        quality_flags=(*parsed.quality_flags, "cross_extractor_repairs_applied"),
        metadata={**parsed.metadata, "extraction_repairs": history},
    ).validate()


def _move_offset(
    offset: int, repairs: tuple[ExtractionRepair, ...], *, end: bool
) -> int:
    shift = 0
    for repair in repairs:
        if offset < repair.start:
            break
        new_start = repair.start + shift
        new_end = new_start + len(repair.replacement)
        if offset < repair.end:
            return new_end if end else new_start
        shift += len(repair.replacement) - (repair.end - repair.start)
    return offset + shift


def _neighbors(text: str, start: int, end: int, count: int) -> tuple[tuple[str, ...], tuple[str, ...]]:
    left = tuple(match.group().casefold() for match in _WORD.finditer(text[:start]))[-count:]
    right = tuple(match.group().casefold() for match in _WORD.finditer(text[end:]))[:count]
    return left, right


def _context_score(
    source: tuple[tuple[str, ...], tuple[str, ...]],
    evidence: tuple[tuple[str, ...], tuple[str, ...]],
) -> int:
    source_left, source_right = source
    evidence_left, evidence_right = evidence
    left = 0
    for first, second in zip(reversed(source_left), reversed(evidence_left)):
        if first != second:
            break
        left += 1
    right = 0
    for first, second in zip(source_right, evidence_right):
        if first != second:
            break
        right += 1
    return left + right


def _context(text: str, start: int, end: int, width: int = 100) -> str:
    return " ".join(text[max(0, start - width) : min(len(text), end + width)].split())
