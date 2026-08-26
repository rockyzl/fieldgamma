from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_digest(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def git_state(root: str | Path) -> dict[str, object]:
    repo = Path(root)

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    return {
        "commit": run("rev-parse", "HEAD") if (repo / ".git").exists() else None,
        "status": run("status", "--porcelain=v1"),
        "diff_sha256": hashlib.sha256(
            subprocess.run(
                ["git", "-C", str(repo), "diff", "HEAD", "--binary"],
                check=True,
                capture_output=True,
            ).stdout
        ).hexdigest()
        if (repo / ".git").exists()
        else None,
    }


def build_start_manifest(
    *, root: str | Path, protocol_path: str | Path, inputs: Iterable[str | Path]
) -> dict[str, object]:
    root_path = Path(root).resolve()
    protocol = Path(protocol_path).resolve()
    input_rows = [
        {"path": str(Path(path).resolve().relative_to(root_path)), "sha256": sha256_file(path)}
        for path in sorted((Path(value).resolve() for value in inputs), key=str)
    ]
    payload: dict[str, object] = {
        "schema": "fieldgamma.start-manifest.v1",
        "created_at": datetime.now(UTC).isoformat(),
        "command": sys.argv,
        "python": sys.version,
        "platform": platform.platform(),
        "protocol": {
            "path": str(protocol.relative_to(root_path)),
            "sha256": sha256_file(protocol),
        },
        "inputs": input_rows,
        "git": git_state(root_path),
        "publication_ready": False,
        "scientific_result": False,
    }
    payload["run_digest"] = canonical_json_digest(payload)
    return payload
