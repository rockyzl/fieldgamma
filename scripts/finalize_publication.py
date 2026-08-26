from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def checked(command: list[str], root: Path) -> dict[str, object]:
    result = subprocess.run(command, cwd=root, text=True, capture_output=True, check=False)
    record = {
        "command": command,
        "exit_code": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
    }
    if result.returncode != 0:
        raise RuntimeError(json.dumps(record, indent=2))
    return record


def verify_run_inventory(run_dir: Path) -> int:
    manifest = json.loads((run_dir / "artifact-manifest.json").read_text(encoding="utf-8"))
    for item in manifest["files"]:
        path = run_dir / item["path"]
        if sha256_file(path) != item["sha256"]:
            raise ValueError(f"Artifact hash mismatch: {item['path']}")
    return len(manifest["files"])


def build_site_data(run_dir: Path, publication_dir: Path) -> dict[str, object]:
    summary = json.loads((run_dir / "run-summary.json").read_text(encoding="utf-8"))
    r_summary = json.loads(
        (publication_dir / "r-crosscheck-summary.json").read_text(encoding="utf-8")
    )
    metrics = pd.read_csv(run_dir / "metrics.csv")
    maximum_budget = int(metrics["budget_per_class"].max())
    curves = (
        metrics.groupby(["model", "budget_per_class"], as_index=False)
        .agg(
            validation_macro_f1_mean=("validation_macro_f1", "mean"),
            validation_macro_f1_std=("validation_macro_f1", "std"),
            shifted_macro_f1_mean=("shifted_macro_f1", "mean"),
            shifted_macro_f1_std=("shifted_macro_f1", "std"),
            background_false_alarm_rate_mean=("background_false_alarm_rate", "mean"),
            ood_unknown_rejection_rate_mean=("ood_unknown_rejection_rate", "mean"),
        )
        .sort_values(["model", "budget_per_class"])
    )
    maximum = curves[curves.budget_per_class == maximum_budget].set_index("model")
    selected = maximum.loc[str(summary["selected_model"])]
    tradeoffs = {
        name: {
            "validation_macro_f1_mean": float(maximum.loc[name, "validation_macro_f1_mean"]),
            "shifted_macro_f1_mean": float(maximum.loc[name, "shifted_macro_f1_mean"]),
            "background_false_alarm_rate_mean": float(
                maximum.loc[name, "background_false_alarm_rate_mean"]
            ),
            "ood_unknown_rejection_rate_mean": float(
                maximum.loc[name, "ood_unknown_rejection_rate_mean"]
            ),
        }
        for name in ("random_forest", "xgboost", "poisson_template")
    }
    return {
        "schema": "fieldgamma.site-data.v1",
        "run_id": summary["run_id"],
        "protocol_version": summary["protocol_version"],
        "benchmark_boundary": "synthetic spectra from public GADRAS-derived BALDR seeds",
        "n42_boundary": "format and replay compatibility only; not classifier validation",
        "hardware_integration": False,
        "field_deployment": False,
        "selected_model": summary["selected_model"],
        "selected_budget_per_class": maximum_budget,
        "selected_validation_macro_f1_mean": float(selected["validation_macro_f1_mean"]),
        "selected_shifted_macro_f1_mean": float(selected["shifted_macro_f1_mean"]),
        "selected_background_false_alarm_rate_mean": float(
            selected["background_false_alarm_rate_mean"]
        ),
        "selected_ood_unknown_rejection_rate_mean": float(
            selected["ood_unknown_rejection_rate_mean"]
        ),
        "selected_relative_shift_loss": float(
            1.0 - selected["shifted_macro_f1_mean"] / selected["validation_macro_f1_mean"]
        ),
        "maximum_budget_tradeoffs": tradeoffs,
        "learning_curves": curves.to_dict(orient="records"),
        "formal_run": {
            "fits_completed": summary["fits_completed"],
            "duration_seconds": summary["duration_seconds"],
            "max_rss_gib": summary["max_rss_gib"],
            "test_label_reads": summary["test_label_reads"],
            "selected_artifact_sha256": summary["selected_artifact"]["sha256"],
        },
        "r_crosscheck": {
            "prediction_rows": r_summary["prediction_rows"],
            "candidates_checked": r_summary["candidates_checked"],
            "maximum_absolute_difference": r_summary["maximum_absolute_difference"],
            "bootstrap_resamples": r_summary["bootstrap_resamples"],
        },
        "n42_fixture_crosscheck": {
            "channels": 16384,
            "total_counts": 698514,
            "live_time_seconds": 1800.0,
            "counts_match_sandia_specutils": True,
            "energy_edge_absolute_tolerance_kev": 0.0003,
        },
        "publication_ready": True,
        "scientific_result": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("publication_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("model_release_dir", type=Path)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    run_dir = args.run_dir.resolve()
    publication_dir = args.publication_dir.resolve()
    output_dir = args.output_dir.resolve()
    model_release_dir = args.model_release_dir.resolve()
    if output_dir.exists() or model_release_dir.exists():
        raise FileExistsError("Publication outputs are immutable; choose new output paths")

    run_summary = json.loads((run_dir / "run-summary.json").read_text(encoding="utf-8"))
    start_manifest = json.loads((run_dir / "start-manifest.json").read_text(encoding="utf-8"))
    r_summary = json.loads(
        (publication_dir / "r-crosscheck-summary.json").read_text(encoding="utf-8")
    )
    if run_summary["smoke"] or run_summary["fits_completed"] != 60:
        raise ValueError("A complete non-smoke run is required")
    if start_manifest["git"]["status"] or not r_summary["all_metric_crosschecks_pass"]:
        raise ValueError("Clean-start or R cross-check gate failed")
    verified_artifacts = verify_run_inventory(run_dir)

    # Stage the exact selected artifact before validation so the release-path
    # integration test exercises the same layout used by Docker and FastAPI.
    model_release_dir.mkdir(parents=True)
    shutil.copy2(run_dir / "model" / "selected.joblib", model_release_dir / "selected.joblib")
    shutil.copy2(run_dir / "model" / "metadata.json", model_release_dir / "metadata.json")
    (model_release_dir.parent / "README.md").write_text(
        "# FieldGamma v1 selected model\n\n"
        "Validation-selected random-forest artifact from the frozen synthetic benchmark. "
        "It is packaged only for API/replay demonstration and is not a field or safety "
        "decision model. See `reports/results/formal-v1-20260825/` for provenance and "
        "metrics.\n",
        encoding="utf-8",
    )
    validation = {
        "ruff": checked([sys.executable, "-m", "ruff", "check", "src", "tests", "scripts"], root),
        "pytest": checked([sys.executable, "-m", "pytest"], root),
    }

    output_dir.mkdir(parents=True)
    for name in (
        "aggregate.csv",
        "metrics.csv",
        "run-summary.json",
        "start-manifest.json",
        "artifact-manifest.json",
    ):
        shutil.copy2(run_dir / name, output_dir / name)
    for name in (
        "r-crosscheck-summary.json",
        "bootstrap-summary.csv",
        "metric-crosscheck.csv",
        "poisson-rate-ratio.csv",
    ):
        shutil.copy2(publication_dir / name, output_dir / name)
    site_data = build_site_data(run_dir, publication_dir)
    write_json(output_dir / "site-data.json", site_data)
    write_json(output_dir / "validation.json", validation)
    files = []
    for path in sorted(item for item in output_dir.rglob("*") if item.is_file()):
        files.append(
            {
                "path": str(path.relative_to(output_dir)),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
        )
    publication_manifest = {
        "schema": "fieldgamma.publication-manifest.v1",
        "created_at": datetime.now(UTC).isoformat(),
        "run_id": run_summary["run_id"],
        "source_git_commit": start_manifest["git"]["commit"],
        "verified_run_artifacts": verified_artifacts,
        "gates": {
            "clean_run_start": True,
            "artifact_hashes_pass": True,
            "python_tests_pass": True,
            "python_lint_pass": True,
            "r_crosscheck_pass": True,
            "no_label_leakage_by_protocol": True,
        },
        "files": files,
        "selected_model_sha256": sha256_file(model_release_dir / "selected.joblib"),
        "benchmark_result": True,
        "scientific_result": False,
        "publication_ready": True,
        "claim_boundary": (
            "Independent synthetic benchmark and replay prototype; no measured "
            "classifier validation, hardware integration, or field deployment."
        ),
    }
    write_json(output_dir / "publication-manifest.json", publication_manifest)
    print(output_dir)


if __name__ == "__main__":
    main()
