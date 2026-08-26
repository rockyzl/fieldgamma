from __future__ import annotations

import hashlib
import json
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

SOURCES = {
    "U-235_th_FALCON_11MIN_fg_seeds.h5": {
        "url": "https://raw.githubusercontent.com/sandialabs/BALDR-Study-07.04/886a1d97b9aeff5f1bc5374514d1f14b1ce58d53/study/data/U-235_th_FALCON_11MIN_fg_seeds.h5",
        "sha256": "375827f39a9449c23ecc3b068ac6bd1a52fb469b1658a40a42c9a3898261cba4",
        "purpose": "GADRAS-derived foreground seed signatures for synthetic synthesis",
    },
    "U-235_th_FALCON_11MIN_bg_seeds.h5": {
        "url": "https://raw.githubusercontent.com/sandialabs/BALDR-Study-07.04/886a1d97b9aeff5f1bc5374514d1f14b1ce58d53/study/data/U-235_th_FALCON_11MIN_bg_seeds.h5",
        "sha256": "dda639deb8376792b98e701862d7b02879138fb58dbdabaa2cf30d7399d42f33",
        "purpose": "GADRAS-derived background seed signatures for synthetic synthesis",
    },
    "U-235_th_FALCON_11MIN_ood_seeds.h5": {
        "url": "https://raw.githubusercontent.com/sandialabs/BALDR-Study-07.04/886a1d97b9aeff5f1bc5374514d1f14b1ce58d53/study/data/U-235_th_FALCON_11MIN_ood_seeds.h5",
        "sha256": "f8e7566bb25377c5953b22416e43bb5cdc513dee173ab5bf10ad7ceb7f7d7fd5",
        "purpose": "GADRAS-derived OOD seed signatures for abstention evaluation",
    },
    "Mn56_DetX_Shielded.n42": {
        "url": "https://raw.githubusercontent.com/sandialabs/SpecUtils/b2b20fd5d5923996fc4c9d914c5480c420a410f2/unit_tests/test_data/spectra/Mn56_DetX_Shielded.n42",
        "sha256": "cbc3c226b7b7592f43af674047b4181504a45516574f25658a96f18d4da571d7",
        "purpose": "Public N42 parsing and sensor-replay compatibility fixture",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "fieldgamma.download-manifest.v1",
        "created_at": datetime.now(UTC).isoformat(),
        "files": [],
    }
    for name, metadata in SOURCES.items():
        destination = RAW / name
        if not destination.exists() or sha256(destination) != metadata["sha256"]:
            with urllib.request.urlopen(metadata["url"], timeout=90) as response:
                payload = response.read()
            observed = hashlib.sha256(payload).hexdigest()
            if observed != metadata["sha256"]:
                raise RuntimeError(
                    f"Hash mismatch for {name}: expected {metadata['sha256']}, got {observed}"
                )
            destination.write_bytes(payload)
        observed = sha256(destination)
        if observed != metadata["sha256"]:
            raise RuntimeError(f"Existing file failed hash check: {destination}")
        manifest["files"].append(
            {"path": str(destination.relative_to(ROOT)), **metadata, "observed_sha256": observed}
        )
        print(f"verified {name} {observed}")
    (RAW / "download-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
