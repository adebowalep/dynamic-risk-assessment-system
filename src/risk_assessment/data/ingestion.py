"""Content-aware, idempotent CSV ingestion.

Change detection uses file content hashes, so an edited file is noticed even
when its name is unchanged. The manifest is only committed by the caller after
downstream work succeeds, so a failed run is retried.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from risk_assessment.config import FEATURES, ID_COLUMN, TARGET, Settings
from risk_assessment.data.validation import ValidationReport, validate_frame
from risk_assessment.storage import read_json, sha256_file, write_json

SOURCE = "_source"


@dataclass
class IngestionResult:
    labeled: pd.DataFrame
    unlabeled: pd.DataFrame
    manifest: dict[str, dict]
    new: list[str]
    modified: list[str]
    removed: list[str]
    reports: list[ValidationReport]
    dataset_version: str
    duplicates_removed: int
    conflicting_labels: int

    @property
    def changed(self) -> bool:
        return bool(self.new or self.modified or self.removed)

    @property
    def rejected(self) -> list[str]:
        return [r.file for r in self.reports if not r.valid]

    def rows_from(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Rows of ``frame`` that came from new or modified files."""
        return frame[frame[SOURCE].isin(self.new + self.modified)]

    def summary(self) -> dict:
        return {
            "dataset_version": self.dataset_version,
            "files": len(self.manifest),
            "new": self.new,
            "modified": self.modified,
            "removed": self.removed,
            "rejected": self.rejected,
            "labeled_rows": len(self.labeled),
            "unlabeled_rows": len(self.unlabeled),
            "duplicates_removed": self.duplicates_removed,
            "conflicting_labels": self.conflicting_labels,
        }


def manifest_path(settings: Settings) -> Path:
    return settings.workspace / "state" / "manifest.json"


def discover(settings: Settings) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for directory in settings.input_dirs:
        for path in sorted(directory.glob("*.csv")):
            files[f"{directory.name}/{path.name}"] = path
    return files


def ingest(settings: Settings) -> IngestionResult:
    """Read every input CSV, validate it and combine the accepted rows."""
    files = discover(settings)
    if not files:
        raise FileNotFoundError(f"No CSV files found in {list(map(str, settings.input_dirs))}")
    previous = read_json(manifest_path(settings), {})

    manifest: dict[str, dict] = {}
    reports: list[ValidationReport] = []
    frames: dict[bool, list[pd.DataFrame]] = {True: [], False: []}
    for name, path in files.items():
        digest = sha256_file(path)
        try:
            raw = pd.read_csv(path)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
            report = ValidationReport(file=name, errors=[f"unreadable CSV: {exc}"])
        else:
            clean, report = validate_frame(raw, name, settings.data.max_missing_fraction)
            if report.valid:
                frames[report.labeled].append(clean.assign(**{SOURCE: name}))
        reports.append(report)
        manifest[name] = {"sha256": digest, "rows": report.rows, "valid": report.valid}

    new = [n for n in manifest if n not in previous]
    modified = [
        n for n in manifest if n in previous and previous[n]["sha256"] != manifest[n]["sha256"]
    ]
    removed = [n for n in previous if n not in manifest]

    labeled, duplicates, conflicts = _combine(frames[True], [ID_COLUMN, *FEATURES, TARGET])
    if not labeled.empty:
        # Same entity and features with different labels: the latest file wins.
        before = len(labeled)
        labeled = labeled.drop_duplicates([ID_COLUMN, *FEATURES], keep="last")
        conflicts = before - len(labeled)
    unlabeled, unlabeled_duplicates, _ = _combine(frames[False], [ID_COLUMN, *FEATURES])

    hashes = "".join(f"{n}:{m['sha256']}" for n, m in sorted(manifest.items()) if m["valid"])
    return IngestionResult(
        labeled=labeled.reset_index(drop=True),
        unlabeled=unlabeled.reset_index(drop=True),
        manifest=manifest,
        new=new,
        modified=modified,
        removed=removed,
        reports=reports,
        dataset_version=hashlib.sha256(hashes.encode()).hexdigest()[:12],
        duplicates_removed=duplicates + unlabeled_duplicates,
        conflicting_labels=conflicts,
    )


def _combine(frames: list[pd.DataFrame], keys: list[str]) -> tuple[pd.DataFrame, int, int]:
    if not frames:
        return pd.DataFrame(columns=[*keys, SOURCE]), 0, 0
    combined = pd.concat(frames, ignore_index=True)
    deduplicated = combined.drop_duplicates(keys, keep="last")
    return deduplicated, len(combined) - len(deduplicated), 0


def commit_manifest(settings: Settings, result: IngestionResult) -> None:
    write_json(manifest_path(settings), result.manifest)
