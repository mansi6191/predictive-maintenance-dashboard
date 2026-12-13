"""Streaming inference core: per-machine windows -> features -> probability -> alerts.

Kept free of any web framework so it can be unit-tested and reused behind another
transport (e.g. a Kafka consumer calling `PredictionService.ingest`).
"""
from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Sequence

import numpy as np

from .alerts import Alert, AlertDispatcher, AlertPolicy
from .config import (
    DRIFT_WINDOW,
    DRIFT_Z_LIMIT,
    GAP_RESET_SECONDS,
    MIN_DRIFT_SAMPLES,
    SENSOR_BOUNDS,
    SENSORS,
    WATCH_THRESHOLD,
    Settings,
)
from .features import nan_mean, window_features
from .model import ModelBundle

_LO = np.array([SENSOR_BOUNDS[s][0] for s in SENSORS])
_HI = np.array([SENSOR_BOUNDS[s][1] for s in SENSORS])


@dataclass
class IncomingReading:
    machine_id: str
    timestamp: datetime                       # timezone-aware
    readings: dict[str, float | None]


@dataclass
class _MachineState:
    window: deque
    policy: AlertPolicy
    history: deque
    last_ts: datetime | None = None
    latest: dict | None = None


@dataclass
class _Pending:
    item: IncomingReading
    state: _MachineState
    values: np.ndarray
    invalid: int
    features: np.ndarray
    drift_z: dict[str, float]
    window_len: int


def _clean(values: np.ndarray) -> dict[str, float | None]:
    return {s: (None if math.isnan(v) else round(float(v), 3)) for s, v in zip(SENSORS, values)}


class PredictionService:
    def __init__(self, bundle: ModelBundle, settings: Settings, dispatcher: AlertDispatcher) -> None:
        self.bundle, self.settings, self.dispatcher = bundle, settings, dispatcher
        self._machines: dict[str, _MachineState] = {}
        self._lock = threading.Lock()
        self._mean_idx = [bundle.feature_names.index(f"{s}_mean_s") for s in SENSORS]
        self._base_mean = np.array([bundle.baseline[s]["mean"] for s in SENSORS])
        self._base_std = np.array([bundle.baseline[s]["std"] for s in SENSORS])

    # -- helpers --------------------------------------------------------------
    def _state(self, machine_id: str) -> _MachineState:
        if machine_id not in self._machines:
            s = self.settings
            self._machines[machine_id] = _MachineState(
                window=deque(maxlen=DRIFT_WINDOW),
                policy=AlertPolicy(s.alert_threshold, s.alert_consecutive, s.alert_clear_margin),
                history=deque(maxlen=s.history_size),
            )
        return self._machines[machine_id]

    @staticmethod
    def _to_array(readings: dict[str, float | None]) -> tuple[np.ndarray, int]:
        """Missing -> NaN; values outside physical bounds are rejected as sensor glitches."""
        values = np.array([np.nan if readings.get(s) is None else readings[s] for s in SENSORS], dtype=float)
        with np.errstate(invalid="ignore"):
            glitch = (values < _LO) | (values > _HI)
        values[glitch] = np.nan
        return values, int(glitch.sum())

    def _drift(self, window: np.ndarray) -> dict[str, float]:
        """z-score of the ~24 h mean vs the healthy training baseline (needs enough samples)."""
        if len(window) < MIN_DRIFT_SAMPLES:
            return {}
        z = (nan_mean(window) - self._base_mean) / self._base_std
        return {s: round(float(v), 2) for s, v in zip(SENSORS, z) if not math.isnan(v)}

    def _drivers(self, features: np.ndarray, top: int = 3) -> list[dict]:
        short_means = features[self._mean_idx]
        z = (short_means - self._base_mean) / self._base_std
        order = [i for i in np.argsort(-np.abs(np.nan_to_num(z)))[:top] if not math.isnan(z[i])]
        return [{"sensor": SENSORS[i], "value": round(float(short_means[i]), 2), "z": round(float(z[i]), 2)} for i in order]

    # -- ingestion ------------------------------------------------------------
    def ingest(self, items: Sequence[IncomingReading]) -> list[dict]:
        """Process readings in order and return one result per reading.

        Features are computed per reading (cheap), then scored in a single model
        call, which is what makes batch ingestion fast.
        """
        with self._lock:
            pending: list[_Pending] = []
            for item in items:
                state = self._state(item.machine_id)
                if state.last_ts is not None:
                    gap = (item.timestamp - state.last_ts).total_seconds()
                    if gap <= 0 or gap > GAP_RESET_SECONDS:   # restart, out-of-order or repair gap
                        state.window.clear()
                values, invalid = self._to_array(item.readings)
                state.window.append(values)
                state.last_ts = item.timestamp
                window = np.asarray(state.window)
                pending.append(
                    _Pending(item, state, values, invalid, window_features(window), self._drift(window), len(window))
                )

            probs = self.bundle.predict_proba(np.vstack([p.features for p in pending]))
            return [self._finish(p, float(prob)) for p, prob in zip(pending, probs)]

    def _finish(self, p: _Pending, prob: float) -> dict:
        state, item, cfg = p.state, p.item, self.settings
        action = state.policy.update(prob)
        status = "alert" if state.policy.active else ("watch" if prob >= WATCH_THRESHOLD else "ok")
        stamp = item.timestamp.isoformat()
        readings = _clean(p.values)

        alert = None
        if action in ("fire", "resolve"):
            firing = action == "fire"
            drivers = self._drivers(p.features) if firing else []
            detail = ", ".join(f"{d['sensor']} {d['z']:+.1f}σ" for d in drivers)
            alert = Alert(
                machine_id=item.machine_id,
                timestamp=stamp,
                probability=round(prob, 4),
                threshold=cfg.alert_threshold,
                status="firing" if firing else "resolved",
                message=(
                    f"{item.machine_id}: failure probability {prob:.0%} (threshold {cfg.alert_threshold:.0%}), "
                    f"failure predicted within 24 h. Largest deviations: {detail}."
                    if firing
                    else f"{item.machine_id}: failure risk back to {prob:.0%}; alert cleared."
                ),
                drivers=drivers,
            )
            (self.dispatcher.dispatch if firing else self.dispatcher.record)(alert)

        drifting = [s for s, z in p.drift_z.items() if abs(z) > DRIFT_Z_LIMIT]
        state.history.append({"timestamp": stamp, "probability": round(prob, 4), "readings": readings})
        state.latest = {
            "machine_id": item.machine_id,
            "timestamp": stamp,
            "probability": round(prob, 4),
            "status": status,
            "alert_active": state.policy.active,
            "readings": readings,
            "missing_sensors": [s for s, v in readings.items() if v is None],
            "invalid_values": p.invalid,
            "drift_z": p.drift_z,
            "drifting": drifting,
            "window_len": p.window_len,
        }
        return {
            "machine_id": item.machine_id,
            "timestamp": stamp,
            "probability": round(prob, 4),
            "status": status,
            "invalid_values": p.invalid,
            "alert": alert.to_dict() if alert else None,
        }

    # -- queries --------------------------------------------------------------
    def machines(self) -> list[dict]:
        with self._lock:
            return [m.latest for _, m in sorted(self._machines.items()) if m.latest]

    def history(self, machine_id: str, limit: int) -> list[dict] | None:
        with self._lock:
            state = self._machines.get(machine_id)
            return None if state is None else list(state.history)[-limit:]

    def send_test_alert(self) -> dict:
        alert = Alert(
            machine_id="TEST",
            timestamp=datetime.now().astimezone().isoformat(),
            probability=1.0,
            threshold=self.settings.alert_threshold,
            status="test",
            message="Test alert from the predictive maintenance service. Delivery channels are working.",
        )
        self.dispatcher.dispatch(alert)
        return {"sent_to": [n.name for n in self.dispatcher.notifiers] or ["log only"], "alert": alert.to_dict()}
