from __future__ import annotations

import json
import os
import resource
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from fieldgamma.config import Protocol
from fieldgamma.data import build_dataset_bundle, limited_training_subset
from fieldgamma.metrics import (
    choose_threshold,
    evaluate_known,
    evaluate_negative,
    prediction_rows,
    replay_time_to_detect,
)
from fieldgamma.models import KerasCNNClassifier, fit_model
from fieldgamma.provenance import build_start_manifest, canonical_json_digest, sha256_file


def _write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _append_event(path: Path, event: dict[str, object]) -> None:
    event = {"timestamp": datetime.now(UTC).isoformat(), **event}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _rss_gib() -> float:
    peak_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(peak_kib) / (1024.0 * 1024.0)


def _flatten_metrics(prefix: str, metrics: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def _artifact_inventory(run_dir: Path) -> list[dict[str, object]]:
    rows = []
    for path in sorted(item for item in run_dir.rglob("*") if item.is_file()):
        if path.name == "artifact-manifest.json":
            continue
        rows.append(
            {
                "path": str(path.relative_to(run_dir)),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return rows


def _save_model(run_dir: Path, model: Any, metadata: dict[str, object]) -> dict[str, object]:
    model_dir = run_dir / "model"
    model_dir.mkdir(exist_ok=False)
    if isinstance(model, KerasCNNClassifier):
        model_path = model_dir / "selected.keras"
        model.model.save(model_path)
        encoder_path = model_dir / "classes.json"
        _write_json(encoder_path, model.classes_.tolist())
        model_format = "keras"
    else:
        model_path = model_dir / "selected.joblib"
        joblib.dump(model, model_path)
        model_format = "joblib"
    metadata_path = model_dir / "metadata.json"
    _write_json(metadata_path, {**metadata, "format": model_format})
    return {
        "path": str(model_path.relative_to(run_dir)),
        "format": model_format,
        "sha256": sha256_file(model_path),
        "metadata_path": str(metadata_path.relative_to(run_dir)),
    }


def run_experiment(
    *, root: str | Path, protocol: Protocol, run_id: str, smoke: bool = False
) -> Path:
    root_path = Path(root).resolve()
    run_dir = root_path / "artifacts" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    telemetry_path = run_dir / "telemetry.jsonl"
    started = time.monotonic()
    data_files = [
        root_path / "data" / "raw" / name
        for name in (
            "U-235_th_FALCON_11MIN_fg_seeds.h5",
            "U-235_th_FALCON_11MIN_bg_seeds.h5",
            "U-235_th_FALCON_11MIN_ood_seeds.h5",
            "Mn56_DetX_Shielded.n42",
            "download-manifest.json",
        )
    ]
    if not all(path.exists() for path in data_files):
        raise FileNotFoundError("Run scripts/fetch_data.py before starting an experiment")
    start_manifest = build_start_manifest(
        root=root_path, protocol_path=protocol.path, inputs=data_files
    )
    start_manifest["run_id"] = run_id
    start_manifest["smoke"] = smoke
    _write_json(run_dir / "start-manifest.json", start_manifest)
    _append_event(
        telemetry_path,
        {
            "event": "run_started",
            "run_id": run_id,
            "run_digest": start_manifest["run_digest"],
            "planned_seeds": protocol.seeds[:1] if smoke else protocol.seeds,
            "planned_budgets": [1] if smoke else protocol.budgets,
            "planned_models": protocol.model_names,
            "test_label_reads": 0,
        },
    )

    seeds = protocol.seeds[:1] if smoke else protocol.seeds
    budgets = [1] if smoke else protocol.budgets
    models = protocol.model_names
    metric_rows: list[dict[str, object]] = []
    all_prediction_rows: list[dict[str, object]] = []
    trained_models: dict[tuple[int, int, str], Any] = {}
    test_label_reads = 0
    wall_limit = float(protocol.raw["budgets"]["wall_clock_minutes"]) * 60.0
    max_rss = float(protocol.raw["budgets"]["max_rss_gib"])

    try:
        for seed in seeds:
            _append_event(telemetry_path, {"event": "data_build_started", "seed": seed})
            bundle = build_dataset_bundle(root_path / "data" / "raw", protocol.data, seed)
            _append_event(
                telemetry_path,
                {
                    "event": "data_build_completed",
                    "seed": seed,
                    "rows": {
                        "train_pool": len(bundle.train_pool.labels),
                        "validation": len(bundle.validation_known.labels),
                        "test_id": len(bundle.test_in_distribution.labels),
                        "test_shifted": len(bundle.test_shifted.labels),
                        "test_background": len(bundle.test_background.labels),
                        "test_ood": len(bundle.test_ood.labels),
                    },
                    "test_label_reads": 0,
                },
            )
            for budget in budgets:
                training = limited_training_subset(
                    bundle.train_pool, bundle.isotope_classes, budget, seed
                )
                for model_name in models:
                    if time.monotonic() - started >= wall_limit:
                        raise TimeoutError("Experiment exceeded frozen wall-clock budget")
                    fit_started = time.monotonic()
                    _append_event(
                        telemetry_path,
                        {
                            "event": "fit_started",
                            "seed": seed,
                            "budget_per_class": budget,
                            "model": model_name,
                            "fit_rows": len(training.labels),
                            "rss_gib": _rss_gib(),
                        },
                    )
                    model = fit_model(
                        model_name,
                        training.counts,
                        training.labels,
                        seed=seed,
                        validation_counts=bundle.validation_known.counts,
                        validation_labels=bundle.validation_known.labels,
                        cnn_epochs=int(protocol.raw["budgets"]["cnn_epochs"]),
                        cnn_patience=int(protocol.raw["budgets"]["cnn_patience"]),
                    )
                    threshold = choose_threshold(
                        model,
                        bundle.validation_known,
                        bundle.validation_background,
                        [
                            float(value)
                            for value in protocol.raw["selection"]["abstain_threshold_grid"]
                        ],
                        float(protocol.raw["selection"]["target_background_false_alarm_rate"]),
                    )
                    validation_metrics, _, _ = evaluate_known(
                        model, bundle.validation_known, threshold.threshold
                    )
                    # This is the sole evaluation point that consumes test labels
                    # for this predeclared candidate. No candidate configuration is
                    # changed after this block begins.
                    test_label_reads += 1
                    id_metrics, id_predictions, id_probabilities = evaluate_known(
                        model, bundle.test_in_distribution, threshold.threshold
                    )
                    shifted_metrics, shifted_predictions, shifted_probabilities = evaluate_known(
                        model, bundle.test_shifted, threshold.threshold
                    )
                    background_metrics, background_predictions, background_probabilities = (
                        evaluate_negative(model, bundle.test_background, threshold.threshold)
                    )
                    ood_metrics, ood_predictions, ood_probabilities = evaluate_negative(
                        model, bundle.test_ood, threshold.threshold
                    )
                    time_to_detect = replay_time_to_detect(
                        model,
                        bundle.test_shifted,
                        threshold.threshold,
                        seed=seed + budget,
                    )
                    row: dict[str, object] = {
                        "seed": seed,
                        "budget_per_class": budget,
                        "model": model_name,
                        "fit_rows": len(training.labels),
                        "threshold": threshold.threshold,
                        **{
                            f"threshold_{key}": value
                            for key, value in asdict(threshold).items()
                            if key != "threshold"
                        },
                        **_flatten_metrics("validation", validation_metrics),
                        **_flatten_metrics("id", id_metrics),
                        **_flatten_metrics("shifted", shifted_metrics),
                        **_flatten_metrics("background", background_metrics),
                        **_flatten_metrics("ood", ood_metrics),
                        "shifted_time_to_detect_seconds_median": time_to_detect,
                        "fit_seconds": time.monotonic() - fit_started,
                        "rss_gib": _rss_gib(),
                    }
                    metric_rows.append(row)
                    for split, dataset, predictions, probabilities in (
                        ("test_id", bundle.test_in_distribution, id_predictions, id_probabilities),
                        (
                            "test_shifted",
                            bundle.test_shifted,
                            shifted_predictions,
                            shifted_probabilities,
                        ),
                        (
                            "test_background",
                            bundle.test_background,
                            background_predictions,
                            background_probabilities,
                        ),
                        ("test_ood", bundle.test_ood, ood_predictions, ood_probabilities),
                    ):
                        all_prediction_rows.extend(
                            prediction_rows(
                                dataset=dataset,
                                predictions=predictions,
                                probabilities=probabilities,
                                classes=model.classes_,
                                model=model_name,
                                budget=budget,
                                seed=seed,
                                split=split,
                                threshold=threshold.threshold,
                            )
                        )
                    trained_models[(seed, budget, model_name)] = model
                    if _rss_gib() > max_rss:
                        raise MemoryError("Experiment exceeded frozen RSS budget")
                    _append_event(
                        telemetry_path,
                        {
                            "event": "fit_completed",
                            "seed": seed,
                            "budget_per_class": budget,
                            "model": model_name,
                            "fit_seconds": row["fit_seconds"],
                            "validation_macro_f1": validation_metrics["macro_f1"],
                            "shifted_macro_f1": shifted_metrics["macro_f1"],
                            "background_false_alarm_rate": background_metrics["false_alarm_rate"],
                            "rss_gib": _rss_gib(),
                            "test_label_reads": test_label_reads,
                        },
                    )
                    print(
                        f"seed={seed} budget={budget:>2} model={model_name:<20} "
                        f"val_f1={validation_metrics['macro_f1']:.3f} "
                        f"shift_f1={shifted_metrics['macro_f1']:.3f} "
                        f"far={background_metrics['false_alarm_rate']:.3f}",
                        flush=True,
                    )

        metrics_frame = pd.DataFrame(metric_rows)
        predictions_frame = pd.DataFrame(all_prediction_rows)
        metrics_path = run_dir / "metrics.csv"
        predictions_path = run_dir / "predictions.csv.gz"
        metrics_frame.to_csv(metrics_path, index=False)
        predictions_frame.to_csv(predictions_path, index=False, compression="gzip")

        maximum_budget = max(budgets)
        selection_frame = metrics_frame[metrics_frame.budget_per_class == maximum_budget]
        aggregate = (
            selection_frame.groupby("model", as_index=False)
            .agg(
                validation_macro_f1_mean=("validation_macro_f1", "mean"),
                validation_macro_f1_std=("validation_macro_f1", "std"),
                validation_brier_mean=("validation_multiclass_brier", "mean"),
                shifted_macro_f1_mean=("shifted_macro_f1", "mean"),
                shifted_macro_f1_std=("shifted_macro_f1", "std"),
                background_false_alarm_rate_mean=("background_false_alarm_rate", "mean"),
                ood_unknown_rejection_rate_mean=("ood_unknown_rejection_rate", "mean"),
            )
            .sort_values(
                ["validation_macro_f1_mean", "validation_brier_mean"],
                ascending=[False, True],
            )
        )
        aggregate_path = run_dir / "aggregate.csv"
        aggregate.to_csv(aggregate_path, index=False)
        selected_model_name = str(aggregate.iloc[0].model)
        selected_seed = seeds[0]
        selected_model = trained_models[(selected_seed, maximum_budget, selected_model_name)]
        selected_row = metrics_frame[
            (metrics_frame.seed == selected_seed)
            & (metrics_frame.budget_per_class == maximum_budget)
            & (metrics_frame.model == selected_model_name)
        ].iloc[0]
        selected_artifact = _save_model(
            run_dir,
            selected_model,
            {
                "model": selected_model_name,
                "seed": selected_seed,
                "budget_per_class": maximum_budget,
                "threshold": float(selected_row.threshold),
                "classes": selected_model.classes_.tolist(),
                "channels": int(protocol.data["target_channels"]),
                "selection_rule": "highest mean validation macro-F1 at maximum budget; validation Brier tie-break",
                "synthetic_benchmark_only": True,
                "field_deployment": False,
            },
        )
        summary: dict[str, object] = {
            "schema": "fieldgamma.run-summary.v1",
            "run_id": run_id,
            "protocol_version": protocol.version,
            "smoke": smoke,
            "completed_at": datetime.now(UTC).isoformat(),
            "duration_seconds": time.monotonic() - started,
            "fits_completed": len(metric_rows),
            "test_label_reads": test_label_reads,
            "selected_model": selected_model_name,
            "selected_budget_per_class": maximum_budget,
            "selected_seed_for_artifact": selected_seed,
            "selected_artifact": selected_artifact,
            "primary_metric": protocol.raw["primary_metric"],
            "data_boundary": "synthetic spectra from public GADRAS-derived BALDR seed signatures",
            "n42_boundary": "format and replay compatibility only; not classifier validation",
            "hardware_integration": False,
            "field_deployment": False,
            "scientific_result": False,
            "publication_ready": False,
            "r_crosscheck_pass": False,
            "max_rss_gib": _rss_gib(),
        }
        summary["summary_digest"] = canonical_json_digest(summary)
        _write_json(run_dir / "run-summary.json", summary)
        _append_event(
            telemetry_path,
            {
                "event": "run_completed",
                "fits_completed": len(metric_rows),
                "test_label_reads": test_label_reads,
                "publication_ready": False,
                "scientific_result": False,
            },
        )
        manifest = {
            "schema": "fieldgamma.artifact-manifest.v1",
            "run_id": run_id,
            "files": _artifact_inventory(run_dir),
        }
        manifest["manifest_digest"] = canonical_json_digest(manifest)
        _write_json(run_dir / "artifact-manifest.json", manifest)
        return run_dir
    except Exception as exc:
        failure = {
            "schema": "fieldgamma.failure.v1",
            "run_id": run_id,
            "failed_at": datetime.now(UTC).isoformat(),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "test_label_reads": test_label_reads,
            "scientific_result": False,
            "publication_ready": False,
        }
        _write_json(run_dir / "failure.json", failure)
        _append_event(telemetry_path, {"event": "run_failed", **failure})
        raise
