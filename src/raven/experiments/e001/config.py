"""E001 configuration: a YAML file with ``${ENV}`` references resolved at load time."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class _Section(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class BackendConfig(_Section):
    spec: str
    plugin_paths: tuple[str, ...] = ()
    options: dict[str, Any] = Field(default_factory=dict)


class Gates(_Section):
    """Fixed before a report run. The validator promotes only if all hold."""

    min_novel_recall: float
    max_false_novel: float
    max_retention_drop: float


class MemoryConfig(_Section):
    kind: str = "none"  # none | fake | ksg
    url: str | None = None
    admin_secret: str | None = None


class E001Config(_Section):
    name: str
    image_size: int = 256
    objects_per_scene: int = 3
    categories: tuple[str, ...]
    known: int
    distractors: int
    known_budget: int
    novel_budget: int
    validation_scenes: int
    test_scenes: int
    crop_margin: int = 8
    backend: BackendConfig
    # Option overrides that give the recipient a different encoder version; empty: skipped.
    mismatch_options: dict[str, Any] = Field(default_factory=dict)
    gates: Gates
    memory: MemoryConfig = MemoryConfig()

    @model_validator(mode="after")
    def _enough_categories(self) -> E001Config:
        if self.known + 1 + self.distractors > len(self.categories):
            raise ValueError("not enough categories for known + novel + distractors")
        return self


def _expand(value: Any) -> Any:
    if isinstance(value, str):

        def replace(match: re.Match[str]) -> str:
            name = match.group(1)
            if name not in os.environ:
                raise KeyError(f"configuration needs environment variable {name}")
            return os.environ[name]

        return _ENV.sub(replace, value)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def load_config(path: Path | str) -> E001Config:
    return E001Config.model_validate(_expand(yaml.safe_load(Path(path).read_text())))
