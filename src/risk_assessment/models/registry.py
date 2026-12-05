"""File-based model registry with integrity checks and rollback.

Layout::

    registry/state.json                 production pointer and audit history
    registry/models/v0001/model.joblib  serialized pipeline
    registry/models/v0001/metadata.json
    registry/models/v0001/reference.csv training distribution for drift checks

Model files are pickles: only artifacts written by this registry are loaded,
and each is verified against its recorded SHA-256 first. That detects
corruption and swapped files, not an attacker who can rewrite the metadata too.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from risk_assessment.storage import now, read_json, sha256_file, write_json


class RegistryError(RuntimeError):
    """Invalid registry operation."""


class IntegrityError(RegistryError):
    """Stored artifact does not match its recorded checksum."""


class ModelRegistry:
    def __init__(self, workspace: Path):
        self.root = workspace / "registry"
        self.state_path = self.root / "state.json"

    def state(self) -> dict[str, Any]:
        return read_json(self.state_path, {"production": None, "previous": [], "history": []})

    def production_version(self) -> str | None:
        return self.state()["production"]

    def versions(self) -> list[dict[str, Any]]:
        paths = sorted((self.root / "models").glob("v*/metadata.json"))
        return [read_json(p) for p in paths]

    def _dir(self, version: str) -> Path:
        path = self.root / "models" / version
        if not (path / "metadata.json").exists():
            raise RegistryError(f"Unknown model version: {version}")
        return path

    def metadata(self, version: str) -> dict[str, Any]:
        return read_json(self._dir(version) / "metadata.json")

    def reference(self, version: str) -> pd.DataFrame:
        return pd.read_csv(self._dir(version) / "reference.csv")

    def register(self, model: Any, reference: pd.DataFrame, metadata: dict[str, Any]) -> str:
        number = len(list((self.root / "models").glob("v*"))) + 1
        version = f"v{number:04d}"
        directory = self.root / "models" / version
        directory.mkdir(parents=True, exist_ok=False)
        joblib.dump(model, directory / "model.joblib")
        reference.to_csv(directory / "reference.csv", index=False)
        write_json(
            directory / "metadata.json",
            {
                **metadata,
                "version": version,
                "created": now(),
                "status": "candidate",
                "sha256": sha256_file(directory / "model.joblib"),
            },
        )
        return version

    def load(self, version: str) -> Any:
        path = self._dir(version) / "model.joblib"
        if sha256_file(path) != self.metadata(version)["sha256"]:
            raise IntegrityError(f"Checksum mismatch for {version}; refusing to load")
        return joblib.load(path)

    def _set_status(self, version: str, status: str, **extra: Any) -> None:
        path = self._dir(version) / "metadata.json"
        write_json(path, {**read_json(path), "status": status, **extra})

    def _record(self, state: dict, action: str, version: str, reason: str) -> None:
        state["history"].append(
            {"ts": now(), "action": action, "version": version, "reason": reason}
        )
        write_json(self.state_path, state)

    def promote(self, version: str, reason: str, decision: dict | None = None) -> None:
        self.load(version)  # never point production at an unreadable artifact
        state = self.state()
        current = state["production"]
        if current == version:
            raise RegistryError(f"{version} is already in production")
        if current:
            state["previous"].append(current)
            self._set_status(current, "archived")
        state["production"] = version
        extra = {"decision": decision} if decision else {}  # keep the original record
        self._set_status(version, "production", deployed=now(), **extra)
        self._record(state, "promote", version, reason)

    def reject(self, version: str, reason: str, decision: dict | None = None) -> None:
        self._set_status(version, "rejected", decision=decision)
        self._record(self.state(), "reject", version, reason)

    def rollback(self, reason: str) -> str:
        state = self.state()
        if not state["previous"]:
            raise RegistryError("No previous production model to roll back to")
        target = state["previous"][-1]
        self.load(target)
        current = state["production"]
        state["previous"].pop()
        state["production"] = target
        self._set_status(current, "rolled_back")
        self._set_status(target, "production", deployed=now())
        self._record(state, "rollback", target, reason)
        return target
