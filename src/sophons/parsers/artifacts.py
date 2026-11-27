from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from sophons.parsers.blob import Blob
from sophons.parsers.extraction import ExtractionAttempt, ExtractionResult


_SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True, slots=True)
class ExtractionArtifact:
    """Location and identity of one durably stored extraction run."""

    run_id: str
    path: Path
    source_checksum: str


class ExtractionArtifactStore:
    """Persist extraction evidence without modifying or copying the source file.

    Each run is immutable and stored below its final status and source checksum.
    A temporary sibling directory is renamed only after every file is written, so
    callers never observe a partially committed artifact.
    """

    schema_version = "extraction-artifact-v3"

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def save(
        self,
        blob: Blob,
        result: ExtractionResult,
        *,
        run_id: str | None = None,
    ) -> ExtractionArtifact:
        run_id = run_id or self._run_id()
        if not _SAFE_NAME.fullmatch(run_id):
            raise ValueError("run_id may contain only letters, numbers, '.', '_' and '-'")

        parent = self.root / result.status.value / blob.checksum
        destination = parent / run_id
        temporary = parent / f".{run_id}.{uuid4().hex}.tmp"
        parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(f"Extraction artifact already exists: {destination}")

        try:
            temporary.mkdir()
            self._write_attempts(temporary / "attempts", result.attempts)
            selected = temporary / "selected"
            selected.mkdir()
            self._write_json(selected / "document.json", result.document.to_dict())
            self._write_json(selected / "quality.json", result.quality.to_dict())
            (selected / "text.txt").write_text(result.document.text, encoding="utf-8")
            self._write_json(
                temporary / "manifest.json",
                {
                    "schema_version": self.schema_version,
                    "run_id": run_id,
                    "created_at": datetime.now(UTC).isoformat(),
                    "status": result.status.value,
                    "source": blob.source,
                    "source_checksum": blob.checksum,
                    "mime_type": blob.mime_type,
                    "source_size_bytes": len(blob.data),
                    "selected_attempt": result.selected_attempt,
                    "selected_parser": result.attempt.parser,
                    "selected_verdict": result.quality.verdict.value,
                    "attempts": [self._attempt_summary(attempt) for attempt in result.attempts],
                },
            )
            temporary.rename(destination)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise

        return ExtractionArtifact(
            run_id=run_id,
            path=destination,
            source_checksum=blob.checksum,
        )

    @staticmethod
    def _write_attempts(directory: Path, attempts: tuple[ExtractionAttempt, ...]) -> None:
        directory.mkdir()
        for index, attempt in enumerate(attempts):
            name = re.sub(r"[^A-Za-z0-9._-]+", "-", attempt.parser).strip("-") or "parser"
            target = directory / f"{index:02d}-{name}"
            target.mkdir()
            ExtractionArtifactStore._write_json(
                target / "attempt.json", ExtractionArtifactStore._attempt_summary(attempt)
            )
            if attempt.document is not None:
                ExtractionArtifactStore._write_json(
                    target / "document.json", attempt.document.to_dict()
                )
                (target / "text.txt").write_text(attempt.document.text, encoding="utf-8")
            if attempt.repaired_document is not None:
                ExtractionArtifactStore._write_json(
                    target / "repaired_document.json", attempt.repaired_document.to_dict()
                )
                (target / "repaired_text.txt").write_text(
                    attempt.repaired_document.text, encoding="utf-8"
                )
                ExtractionArtifactStore._write_json(
                    target / "repairs.json", [repair.to_dict() for repair in attempt.repairs]
                )
            if attempt.quality is not None:
                ExtractionArtifactStore._write_json(
                    target / "quality.json", attempt.quality.to_dict()
                )

    @staticmethod
    def _attempt_summary(attempt: ExtractionAttempt) -> dict[str, object]:
        return {
            "parser": attempt.parser,
            "status": attempt.status.value,
            "duration_seconds": round(attempt.duration_seconds, 6),
            "verdict": attempt.quality.verdict.value if attempt.quality else None,
            "reason": attempt.reason,
            "repair_count": len(attempt.repairs),
        }

    @staticmethod
    def _write_json(path: Path, value: object) -> None:
        path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def _run_id() -> str:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        return f"{timestamp}-{uuid4().hex[:12]}"
