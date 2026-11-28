from __future__ import annotations

import re
import time
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from sophons.parsers.base import Parser
from sophons.parsers.blob import Blob
from sophons.parsers.elements import ParsedDocument

_WHITESPACE = re.compile(r"\s+")


def edit_distance(reference: Sequence[Any], extracted: Sequence[Any]) -> int:
    """Return the minimum insertions, deletions and substitutions needed.

    The function deliberately implements Levenshtein distance here rather than
    hiding the calculation in an OCR or evaluation dependency. It works for
    either a string (characters) or a sequence of words.
    """

    if len(reference) < len(extracted):
        reference, extracted = extracted, reference
    previous = list(range(len(extracted) + 1))
    for row, expected in enumerate(reference, start=1):
        current = [row]
        for column, actual in enumerate(extracted, start=1):
            insertion = current[column - 1] + 1
            deletion = previous[column] + 1
            substitution = previous[column - 1] + (expected != actual)
            current.append(min(insertion, deletion, substitution))
        previous = current
    return previous[-1]


def _comparable(text: str, *, normalize_whitespace: bool) -> str:
    text = unicodedata.normalize("NFC", text)
    return _WHITESPACE.sub(" ", text).strip() if normalize_whitespace else text


@dataclass(frozen=True, slots=True)
class ExtractionEvaluation:
    """Accuracy against verified text plus descriptive structure evidence.

    Element counts describe what a parser produced; they do not prove that its
    detected structure is correct. Accuracy requires human-verified reference
    text and is measured independently using CER and WER.
    """

    parser: str
    character_errors: int
    reference_characters: int
    character_error_rate: float
    word_errors: int
    reference_words: int
    word_error_rate: float
    element_counts: dict[str, int]
    quality_flags: tuple[str, ...]
    elapsed_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "parser": self.parser,
            "character_errors": self.character_errors,
            "reference_characters": self.reference_characters,
            "character_error_rate": self.character_error_rate,
            "word_errors": self.word_errors,
            "reference_words": self.reference_words,
            "word_error_rate": self.word_error_rate,
            "element_counts": dict(self.element_counts),
            "quality_flags": list(self.quality_flags),
            "elapsed_seconds": self.elapsed_seconds,
        }


def evaluate_extraction(
    parsed: ParsedDocument,
    reference_text: str,
    *,
    normalize_whitespace: bool = True,
    elapsed_seconds: float | None = None,
) -> ExtractionEvaluation:
    """Compare one extraction with text that a person has verified as correct.

    CER is edit operations divided by reference characters. WER applies the
    same calculation to whitespace-delimited words. Values can exceed 1.0 when
    an extractor invents more content than exists in the reference.
    """

    reference = _comparable(reference_text, normalize_whitespace=normalize_whitespace)
    extracted = _comparable(parsed.text, normalize_whitespace=normalize_whitespace)
    if not reference:
        raise ValueError("Extraction evaluation requires non-empty reference text")
    reference_words = reference.split()
    extracted_words = extracted.split()
    character_errors = edit_distance(reference, extracted)
    word_errors = edit_distance(reference_words, extracted_words)
    flags = Counter(parsed.quality_flags)
    flags.update(flag for element in parsed.elements for flag in element.quality_flags)
    return ExtractionEvaluation(
        parser=parsed.parser,
        character_errors=character_errors,
        reference_characters=len(reference),
        character_error_rate=character_errors / len(reference),
        word_errors=word_errors,
        reference_words=len(reference_words),
        word_error_rate=word_errors / len(reference_words),
        element_counts=dict(sorted(Counter(element.kind for element in parsed.elements).items())),
        quality_flags=tuple(sorted(flags.elements())),
        elapsed_seconds=elapsed_seconds,
    )


def compare_extractors(
    blob: Blob,
    parsers: Mapping[str, Parser],
    reference_text: str,
    *,
    normalize_whitespace: bool = True,
) -> dict[str, ExtractionEvaluation]:
    """Run named parsers on the same bytes and evaluate each independently."""

    results: dict[str, ExtractionEvaluation] = {}
    for name, parser in parsers.items():
        started = time.perf_counter()
        parsed = parser.parse(blob).validate()
        elapsed = time.perf_counter() - started
        results[name] = evaluate_extraction(
            parsed,
            reference_text,
            normalize_whitespace=normalize_whitespace,
            elapsed_seconds=elapsed,
        )
    return results
