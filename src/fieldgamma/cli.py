from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from fieldgamma.config import load_protocol
from fieldgamma.experiment import run_experiment
from fieldgamma.io.n42 import parse_n42

ROOT = Path(__file__).resolve().parents[2]


def _default_run_id(prefix: str) -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{timestamp}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fieldgamma")
    subparsers = parser.add_subparsers(dest="command", required=True)
    inspect_parser = subparsers.add_parser("inspect-n42", help="inspect one ANSI N42 file")
    inspect_parser.add_argument("path")
    smoke_parser = subparsers.add_parser("smoke", help="run every backend on a bounded fixture")
    smoke_parser.add_argument("--config", default="configs/protocol.yaml")
    smoke_parser.add_argument("--run-id")
    run_parser = subparsers.add_parser("run", help="run the frozen benchmark")
    run_parser.add_argument("--config", default="configs/protocol.yaml")
    run_parser.add_argument("--run-id")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "inspect-n42":
        document = parse_n42(args.path)
        payload = {
            "document_uuid": document.document_uuid,
            "creator": document.creator,
            "instrument_manufacturer": document.instrument_manufacturer,
            "instrument_model": document.instrument_model,
            "measurements": [
                {
                    "measurement_id": measurement.measurement_id,
                    "spectrum_id": measurement.spectrum_id,
                    "channels": len(measurement.counts),
                    "total_counts": measurement.total_counts,
                    "live_time_seconds": measurement.live_time_seconds,
                    "energy_min_kev": float(measurement.channel_energies_kev[0]),
                    "energy_max_kev": float(measurement.channel_energies_kev[-1]),
                }
                for measurement in document.measurements
            ],
        }
        print(json.dumps(payload, indent=2))
        return
    protocol = load_protocol(ROOT / args.config)
    smoke = args.command == "smoke"
    run_id = args.run_id or _default_run_id("smoke" if smoke else "formal")
    output = run_experiment(root=ROOT, protocol=protocol, run_id=run_id, smoke=smoke)
    print(output)


if __name__ == "__main__":
    main()
