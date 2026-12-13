"""HTTP API: ingest readings, serve live state, history and alerts.

    uvicorn pdm.api:app --host 0.0.0.0 --port 8000

State is held in memory, so run a single worker process per deployment.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field, field_validator

from .alerts import AlertDispatcher, build_notifiers
from .config import SENSORS, Settings
from .model import ModelBundle
from .service import IncomingReading, PredictionService

log = logging.getLogger("pdm.api")

Number = Annotated[float, Field(allow_inf_nan=False)]


class ReadingIn(BaseModel):
    machine_id: str = Field(pattern=r"^[A-Za-z0-9_.\-]{1,64}$", examples=["M-01"])
    timestamp: datetime
    readings: dict[str, Number | None] = Field(
        description=f"Sensor values; null or omitted = missing. Known sensors: {', '.join(SENSORS)}",
        examples=[{"temperature": 71.2, "vibration": 2.4, "pressure": 101.0, "rpm": 1495, "current": 24.1, "oil_quality": 93.0}],
    )

    @field_validator("readings")
    @classmethod
    def _known_sensors(cls, value: dict) -> dict:
        unknown = sorted(set(value) - set(SENSORS))
        if unknown:
            raise ValueError(f"unknown sensors: {unknown}")
        return value

    @field_validator("timestamp")
    @classmethod
    def _utc(cls, value: datetime) -> datetime:
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)

    def to_domain(self) -> IncomingReading:
        return IncomingReading(self.machine_id, self.timestamp, self.readings)


class BatchIn(BaseModel):
    readings: list[ReadingIn] = Field(min_length=1, max_length=1000)


def build_service(settings: Settings) -> PredictionService:
    bundle = ModelBundle.load(settings.model_path)
    notifiers = build_notifiers(settings)
    log.info("model %s loaded; alert threshold %.2f; channels: %s",
             bundle.version, settings.alert_threshold, [n.name for n in notifiers] or "log only")
    return PredictionService(bundle, settings, AlertDispatcher(notifiers, settings.alerts_log))


def create_app(service: PredictionService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or build_service(Settings.from_env())
        yield
        app.state.service.dispatcher.close()

    app = FastAPI(title="Predictive Maintenance API", version="1.0.0", lifespan=lifespan)

    def svc(request: Request) -> PredictionService:
        return request.app.state.service

    @app.get("/health")
    def health(request: Request) -> dict:
        s = svc(request)
        return {"status": "ok", "model_version": s.bundle.version, "machines": len(s.machines())}

    @app.get("/model")
    def model_info(request: Request) -> dict:
        s = svc(request)
        return {
            "version": s.bundle.version,
            "alert_threshold": s.settings.alert_threshold,
            "alert_consecutive": s.settings.alert_consecutive,
            "channels": [n.name for n in s.dispatcher.notifiers],
            "metrics": s.bundle.metrics,
        }

    @app.post("/ingest")
    def ingest(reading: ReadingIn, request: Request) -> dict:
        return svc(request).ingest([reading.to_domain()])[0]

    @app.post("/ingest/batch")
    def ingest_batch(batch: BatchIn, request: Request) -> dict:
        results = svc(request).ingest([r.to_domain() for r in batch.readings])
        return {"processed": len(results), "alerts": [r["alert"] for r in results if r["alert"]], "results": results}

    @app.get("/machines")
    def machines(request: Request) -> list[dict]:
        return svc(request).machines()

    @app.get("/machines/{machine_id}/history")
    def history(machine_id: str, request: Request, limit: int = Query(300, ge=1, le=2000)) -> list[dict]:
        points = svc(request).history(machine_id, limit)
        if points is None:
            raise HTTPException(404, f"unknown machine {machine_id!r}")
        return points

    @app.get("/alerts")
    def alerts(request: Request, limit: int = Query(50, ge=1, le=200)) -> list[dict]:
        return svc(request).dispatcher.recent(limit)

    @app.post("/alerts/test")
    def test_alert(request: Request) -> dict:
        """Push a test alert through every configured channel (use it to verify email/webhook)."""
        return svc(request).send_test_alert()

    return app


app = create_app()
