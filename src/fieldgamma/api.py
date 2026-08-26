from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from fieldgamma.io.n42 import parse_n42
from fieldgamma.streaming import InferenceEngine, rebin_counts


class SpectrumRequest(BaseModel):
    counts: list[float] = Field(min_length=1, max_length=131_072)


class ReplayRequest(SpectrumRequest):
    live_time_seconds: float = Field(gt=0, le=86_400)
    frame_seconds: float = Field(default=1.0, gt=0, le=60)
    seed: int = 73


def create_app(engine: InferenceEngine | None = None) -> FastAPI:
    if engine is None:
        run_dir = os.environ.get("FIELDGAMMA_RUN_DIR")
        if run_dir:
            engine = InferenceEngine.from_run(Path(run_dir))
    app = FastAPI(
        title="FieldGamma",
        version="0.1.0",
        description="Streaming gamma-spectrum integration prototype; not a field decision system.",
    )
    app.state.engine = engine
    app.state.request_count = 0
    app.state.error_count = 0
    app.state.latencies_ms = []

    def require_engine() -> InferenceEngine:
        active = app.state.engine
        if active is None:
            raise HTTPException(status_code=503, detail="No selected model artifact is loaded")
        return active

    @app.get("/health")
    def health() -> dict[str, object]:
        active = app.state.engine
        return {
            "status": "ok" if active else "degraded",
            "model_loaded": active is not None,
            "prototype_boundary": "synthetic benchmark and replay only",
        }

    @app.get("/metrics")
    def metrics() -> dict[str, object]:
        latencies = np.asarray(app.state.latencies_ms, dtype=np.float64)
        return {
            "requests": app.state.request_count,
            "errors": app.state.error_count,
            "latency_ms_p50": float(np.median(latencies)) if len(latencies) else None,
            "latency_ms_p95": float(np.quantile(latencies, 0.95)) if len(latencies) else None,
        }

    @app.post("/v1/predict")
    def predict(request: SpectrumRequest) -> dict[str, object]:
        active = require_engine()
        started = time.perf_counter()
        app.state.request_count += 1
        try:
            return active.predict(np.asarray(request.counts, dtype=np.float64))
        except ValueError as exc:
            app.state.error_count += 1
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            app.state.latencies_ms.append((time.perf_counter() - started) * 1000.0)

    @app.post("/v1/n42/inspect")
    async def inspect_n42(request: Request) -> dict[str, object]:
        payload = await request.body()
        if len(payload) > 10 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="N42 payload exceeds 10 MiB")
        try:
            document = parse_n42(payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "document_uuid": document.document_uuid,
            "instrument": {
                "manufacturer": document.instrument_manufacturer,
                "model": document.instrument_model,
            },
            "measurements": [
                {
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

    @app.post("/v1/replay")
    def replay(request: ReplayRequest) -> dict[str, object]:
        active = require_engine()
        counts = rebin_counts(np.asarray(request.counts, dtype=np.float64), active.channels)
        probabilities = counts / max(float(counts.sum()), 1.0)
        rate = float(counts.sum()) / request.live_time_seconds
        rng = np.random.default_rng(request.seed)
        cumulative = np.zeros(active.channels, dtype=np.float64)
        events = []
        frames = int(np.ceil(request.live_time_seconds / request.frame_seconds))
        for sequence in range(1, frames + 1):
            frame_total = int(rng.poisson(rate * request.frame_seconds))
            cumulative += rng.multinomial(frame_total, probabilities)
            decision = active.predict(cumulative, include_latency=False)
            events.append(
                {
                    "sequence": sequence,
                    "elapsed_seconds": min(
                        sequence * request.frame_seconds, request.live_time_seconds
                    ),
                    "frame_counts": frame_total,
                    "decision": decision,
                }
            )
        return {"events": events, "frames": frames, "failure_recovery": "deterministic replay"}

    return app


app = create_app()
