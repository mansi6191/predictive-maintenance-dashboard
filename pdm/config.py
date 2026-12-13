"""Shared constants and runtime settings for the predictive-maintenance pipeline."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# --- sensors -----------------------------------------------------------------
SENSORS: tuple[str, ...] = (
    "temperature",
    "vibration",
    "pressure",
    "rpm",
    "current",
    "oil_quality",
)
UNITS: dict[str, str] = {
    "temperature": "°C",
    "vibration": "mm/s",
    "pressure": "psi",
    "rpm": "rpm",
    "current": "A",
    "oil_quality": "%",
}
# Physical plausibility limits. Readings outside them are sensor glitches and are
# treated as missing instead of being fed to the model.
SENSOR_BOUNDS: dict[str, tuple[float, float]] = {
    "temperature": (-20.0, 200.0),
    "vibration": (0.0, 50.0),
    "pressure": (0.0, 300.0),
    "rpm": (0.0, 5000.0),
    "current": (0.0, 200.0),
    "oil_quality": (0.0, 100.0),
}

# --- time axis / windows (all counted in readings) ---------------------------
STEP_MINUTES = 5                                   # one reading every 5 machine-minutes
HORIZON_STEPS = 24 * 60 // STEP_MINUTES            # prediction horizon: 24 h = 288 readings
SHORT_WINDOW = 12                                  # 1 h
LONG_WINDOW = 72                                   # 6 h
DRIFT_WINDOW = 288                                 # 24 h
MIN_DRIFT_SAMPLES = 72
GAP_RESET_SECONDS = 30 * 60                        # a longer gap (e.g. repair) resets the window

# --- status / monitoring thresholds ------------------------------------------
WATCH_THRESHOLD = 0.4                              # dashboard "watch" band (below alert threshold)
DRIFT_Z_LIMIT = 2.0                                # |z| of 24 h mean vs training baseline


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    """Runtime configuration, read from environment variables."""

    model_path: Path = Path("models/model.joblib")
    alert_threshold: float = 0.7
    alert_consecutive: int = 3          # consecutive readings above threshold before firing
    alert_clear_margin: float = 0.15    # alert clears once probability < threshold - margin
    history_size: int = 2000            # points kept per machine for the dashboard
    alerts_log: Path | None = Path("data/alerts.jsonl")

    webhook_url: str | None = None
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_user: str | None = None
    smtp_password: str | None = None
    smtp_starttls: bool = True
    email_from: str = "pdm-alerts@localhost"
    email_to: tuple[str, ...] = ()

    @classmethod
    def from_env(cls) -> "Settings":
        log = os.getenv("ALERTS_LOG", "data/alerts.jsonl")
        recipients = tuple(a.strip() for a in os.getenv("EMAIL_TO", "").split(",") if a.strip())
        return cls(
            model_path=Path(os.getenv("MODEL_PATH", "models/model.joblib")),
            alert_threshold=_env_float("ALERT_THRESHOLD", 0.7),
            alert_consecutive=_env_int("ALERT_CONSECUTIVE", 3),
            alert_clear_margin=_env_float("ALERT_CLEAR_MARGIN", 0.15),
            history_size=_env_int("HISTORY_SIZE", 2000),
            alerts_log=Path(log) if log else None,
            webhook_url=os.getenv("ALERT_WEBHOOK_URL") or None,
            smtp_host=os.getenv("SMTP_HOST") or None,
            smtp_port=_env_int("SMTP_PORT", 587),
            smtp_user=os.getenv("SMTP_USER") or None,
            smtp_password=os.getenv("SMTP_PASSWORD") or None,
            smtp_starttls=os.getenv("SMTP_STARTTLS", "true").lower() != "false",
            email_from=os.getenv("EMAIL_FROM", "pdm-alerts@localhost"),
            email_to=recipients,
        )
