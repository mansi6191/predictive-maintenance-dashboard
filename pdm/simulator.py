"""Synthetic sensor streams with failure precursors, load confounding, drift and gaps.

Each machine cycles through: healthy -> degrading (sensors drift toward a failure
signature) -> failure -> repair (no readings) -> healthy. The same stateful
`MachineSimulator` produces both the historical training set and the live stream.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from .config import HORIZON_STEPS, SENSOR_BOUNDS, SENSORS, STEP_MINUTES

N = len(SENSORS)
HEALTHY, DEGRADING, REPAIR = "healthy", "degrading", "repair"

# order matches config.SENSORS: temperature, vibration, pressure, rpm, current, oil_quality
_BASE = np.array([62.0, 2.0, 100.0, 1480.0, 20.0, 95.0])
_LOAD_GAIN = np.array([15.0, 1.5, 8.0, 40.0, 12.0, 0.0])
_DEGRADE_GAIN = np.array([25.0, 4.0, -18.0, -80.0, 8.0, -35.0])
_NOISE = np.array([1.0, 0.15, 1.5, 8.0, 0.6, 0.8])
_NOISE_GROWTH = np.array([0.0, 0.5, 0.5, 2.0, 0.3, 0.0])  # noise grows with severity
_LO = np.array([SENSOR_BOUNDS[s][0] for s in SENSORS])
_HI = np.array([SENSOR_BOUNDS[s][1] for s in SENSORS])
_EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)


@dataclass
class SimConfig:
    mean_healthy_steps: int = 4 * 288          # ~4 days between degradation episodes
    min_healthy_steps: int = 288
    degrade_steps: tuple[int, int] = (144, 576)  # 12-48 h from first symptoms to failure
    repair_steps: int = 24                     # 2 h without readings after a failure
    missing_prob: float = 0.02                 # independent missing values
    dropout_prob: float = 0.001                # chance per step of a multi-step sensor outage
    dropout_len: tuple[int, int] = (3, 20)
    random_walk_drift: float = 0.02            # temperature sensor calibration drift (per step)
    drift_per_step: dict[str, float] = field(default_factory=dict)  # extra linear drift


@dataclass(frozen=True)
class Tick:
    step: int
    timestamp: datetime
    values: np.ndarray        # shape (N,), NaN = missing
    failure: bool             # True on the reading at which the machine failed

    def readings(self) -> dict[str, float | None]:
        return {s: (None if np.isnan(v) else round(float(v), 3)) for s, v in zip(SENSORS, self.values)}


class MachineSimulator:
    def __init__(
        self,
        machine_id: str,
        seed: int | Sequence[int] | None = None,
        config: SimConfig | None = None,
        start: datetime | None = None,
    ) -> None:
        self.machine_id = machine_id
        self.cfg = config or SimConfig()
        self.rng = np.random.default_rng(seed)
        self.start = start or _EPOCH
        self._step = 0
        self.load = 0.75
        self.offset = np.zeros(N)
        self.dropout_left = np.zeros(N, dtype=int)
        self.coupling = np.ones(N)
        self._linear_drift = np.array([self.cfg.drift_per_step.get(s, 0.0) for s in SENSORS])
        self.phase = HEALTHY
        self.remaining = self._draw_healthy()
        self.elapsed = 0
        self.duration = 1

    # -- phase control --------------------------------------------------------
    def _draw_healthy(self) -> int:
        spread = max(self.cfg.mean_healthy_steps - self.cfg.min_healthy_steps, 1)
        return self.cfg.min_healthy_steps + int(self.rng.exponential(spread))

    def force_degradation(self, steps: int) -> bool:
        """Start a degradation episode now (used to demo alerts). No-op unless healthy."""
        if self.phase != HEALTHY:
            return False
        self.phase, self.elapsed, self.duration = DEGRADING, 0, max(int(steps), 1)
        self.coupling = self.rng.uniform(0.6, 1.4, size=N)  # failure signature varies per episode
        return True

    # -- sampling -------------------------------------------------------------
    def _sample(self, severity: float) -> np.ndarray:
        rng = self.rng
        self.load = float(np.clip(self.load + 0.05 * (0.75 - self.load) + 0.03 * rng.normal(), 0.4, 1.0))
        self.offset[0] += rng.normal(0.0, self.cfg.random_walk_drift)
        self.offset += self._linear_drift

        ambient = np.zeros(N)
        ambient[0] = 3.0 * np.sin(2 * np.pi * self._step / (24 * 60 / STEP_MINUTES))
        noise = _NOISE * (1.0 + severity * _NOISE_GROWTH) * rng.normal(size=N)
        values = (
            _BASE + _LOAD_GAIN * self.load + ambient
            + severity * _DEGRADE_GAIN * self.coupling + self.offset + noise
        )
        values = np.clip(values, _LO, _HI)

        if rng.random() < self.cfg.dropout_prob:
            self.dropout_left[rng.integers(N)] = rng.integers(self.cfg.dropout_len[0], self.cfg.dropout_len[1] + 1)
        missing = (rng.random(N) < self.cfg.missing_prob) | (self.dropout_left > 0)
        self.dropout_left = np.maximum(self.dropout_left - 1, 0)
        values[missing] = np.nan
        return values

    def step(self) -> Tick | None:
        """Advance one reading. Returns None while the machine is under repair."""
        self._step += 1
        timestamp = self.start + timedelta(minutes=STEP_MINUTES * self._step)

        if self.phase == REPAIR:
            self.remaining -= 1
            if self.remaining <= 0:
                self.phase, self.remaining = HEALTHY, self._draw_healthy()
                self.offset[:] = 0.0  # recalibrated during maintenance
            return None

        severity = (self.elapsed / self.duration) ** 1.5 if self.phase == DEGRADING else 0.0
        values = self._sample(severity)
        failure = False

        if self.phase == DEGRADING:
            self.elapsed += 1
            if self.elapsed >= self.duration:
                failure, self.phase, self.remaining = True, REPAIR, self.cfg.repair_steps
        else:
            self.remaining -= 1
            if self.remaining <= 0:
                self.force_degradation(int(self.rng.integers(*self.cfg.degrade_steps)))
        return Tick(self._step, timestamp, values, failure)


def _label(steps: np.ndarray, failure_steps: np.ndarray) -> np.ndarray:
    """1 where a failure occurs at or within HORIZON_STEPS after the reading."""
    if failure_steps.size == 0:
        return np.zeros(steps.shape, dtype=np.int8)
    idx = np.searchsorted(failure_steps, steps, side="left")
    nxt = failure_steps[np.minimum(idx, failure_steps.size - 1)]
    return ((idx < failure_steps.size) & (nxt - steps <= HORIZON_STEPS)).astype(np.int8)


def generate_dataset(
    n_machines: int = 8, days: int = 90, seed: int = 42, config: SimConfig | None = None
) -> pd.DataFrame:
    """Labelled history: `fail_within_24h` is 1 if the machine fails in the next 24 h.

    The last 24 h of each machine are dropped (right-censored: a failure just past
    the end of the data would otherwise be labelled 0).
    """
    n_steps = days * 24 * 60 // STEP_MINUTES
    frames = []
    for i in range(n_machines):
        sim = MachineSimulator(f"M-{i + 1:02d}", seed=[seed, i], config=config)
        steps, stamps, rows, fails = [], [], [], []
        for _ in range(n_steps):
            tick = sim.step()
            if tick is None:
                continue
            steps.append(tick.step)
            stamps.append(tick.timestamp)
            rows.append(tick.values)
            fails.append(tick.failure)
        steps_arr, fails_arr = np.asarray(steps), np.asarray(fails)
        frame = pd.DataFrame(np.vstack(rows), columns=list(SENSORS))
        frame.insert(0, "timestamp", pd.to_datetime(stamps))
        frame.insert(0, "machine_id", sim.machine_id)
        frame["fail_within_24h"] = _label(steps_arr, steps_arr[fails_arr])
        frame["failure_event"] = fails_arr
        frames.append(frame[steps_arr <= n_steps - HORIZON_STEPS])
    return pd.concat(frames, ignore_index=True)
