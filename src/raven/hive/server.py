"""Run the hive as its own process: ``python -m raven.hive.server --config hive.json``.

The configuration file holds bearer tokens, so it is written with owner-only
permissions by whoever starts the hive and is never committed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import uvicorn

from raven.adapters.memory import MemoryIndex
from raven.hive.app import create_app
from raven.hive.registry import Credential, Registry, Role
from raven.protocol import ArtifactEnvelope


class NoMemoryIndex:
    """Used when no memory service is configured. Records nothing and says so."""

    name = "none"

    def record(self, envelope: ArtifactEnvelope) -> str:
        return ""

    def concept(self, tenant_id: str, concept_id: str) -> dict[str, Any] | None:
        return None


def build_memory(config: dict[str, Any]) -> MemoryIndex:
    kind = config.get("kind", "none")
    if kind == "none":
        return NoMemoryIndex()
    if kind == "fake":
        from raven.adapters.fake_memory import FakeMemoryIndex

        return FakeMemoryIndex()
    if kind == "ksg":
        from raven.adapters.ksg import KsgMemoryIndex

        return KsgMemoryIndex(config["url"], config["tenant_tokens"])
    raise ValueError(f"unknown memory index kind '{kind}'")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Raven hive service")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text())
    credentials = {
        token: Credential(c["principal"], c["tenant_id"], Role(c["role"]))
        for token, c in config["credentials"].items()
    }
    registry = Registry(config["db"], config["payload_dir"])
    app = create_app(registry, credentials, build_memory(config.get("memory", {})))
    uvicorn.run(
        app, host=config.get("host", "127.0.0.1"), port=int(config["port"]), log_level="warning"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
