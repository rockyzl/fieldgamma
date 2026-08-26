from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Protocol:
    raw: dict[str, Any]
    path: Path

    @property
    def version(self) -> str:
        return str(self.raw["protocol_version"])

    @property
    def seeds(self) -> list[int]:
        return [int(value) for value in self.raw["random_seeds"]]

    @property
    def budgets(self) -> list[int]:
        return [int(value) for value in self.raw["training_budgets_per_class"]]

    @property
    def data(self) -> dict[str, Any]:
        return dict(self.raw["data"])

    @property
    def model_names(self) -> list[str]:
        return [str(value) for value in self.raw["models"]]


def load_protocol(path: str | Path) -> Protocol:
    protocol_path = Path(path).resolve()
    with protocol_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    required = {
        "protocol_version",
        "scientific_question",
        "primary_metric",
        "random_seeds",
        "training_budgets_per_class",
        "data",
        "models",
        "selection",
        "metrics",
        "budgets",
        "publication_gates",
    }
    missing = required.difference(raw)
    if missing:
        raise ValueError(f"Protocol is missing required keys: {sorted(missing)}")
    if raw["publication_gates"].get("publication_ready") is not False:
        raise ValueError("A new protocol must begin with publication_ready=false")
    return Protocol(raw=raw, path=protocol_path)
