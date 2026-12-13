"""Alert policy (when to fire) and delivery channels (how to notify)."""
from __future__ import annotations

import json
import logging
import math
import smtplib
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from email.message import EmailMessage
from pathlib import Path
from typing import Protocol

import requests

from .config import Settings

log = logging.getLogger(__name__)


class AlertPolicy:
    """Per-machine alert state machine with confirmation and hysteresis.

    Fires after `consecutive` readings at or above `threshold` (suppresses single-reading
    spikes) and stays active until the probability falls below `threshold - clear_margin`,
    so a probability hovering around the threshold produces one alert, not a storm.
    """

    def __init__(self, threshold: float, consecutive: int = 3, clear_margin: float = 0.15) -> None:
        self.threshold, self.consecutive, self.clear_margin = threshold, consecutive, clear_margin
        self.active = False
        self._streak = 0

    def update(self, probability: float) -> str | None:
        """Return "fire", "resolve" or None for the newest probability."""
        if math.isnan(probability):
            return None
        if self.active:
            if probability < self.threshold - self.clear_margin:
                self.active = False
                return "resolve"
            return None
        self._streak = self._streak + 1 if probability >= self.threshold else 0
        if self._streak >= self.consecutive:
            self.active, self._streak = True, 0
            return "fire"
        return None


@dataclass
class Alert:
    machine_id: str
    timestamp: str                      # machine clock (ISO 8601)
    probability: float
    threshold: float
    status: str                         # "firing" | "resolved" | "test"
    message: str
    drivers: list[dict] = field(default_factory=list)   # largest sensor deviations vs baseline

    def to_dict(self) -> dict:
        return asdict(self)


class Notifier(Protocol):
    name: str

    def send(self, alert: Alert) -> None: ...


class WebhookNotifier:
    """POSTs the alert as JSON. The `text` field makes it work with Slack/Teams-style hooks."""

    name = "webhook"

    def __init__(self, url: str, timeout: float = 5.0, retries: int = 3) -> None:
        self.url, self.timeout, self.retries = url, timeout, retries

    def send(self, alert: Alert) -> None:
        payload = {"text": alert.message, **alert.to_dict()}
        for attempt in range(self.retries):
            try:
                requests.post(self.url, json=payload, timeout=self.timeout).raise_for_status()
                return
            except requests.RequestException as exc:
                if attempt == self.retries - 1:
                    raise
                log.warning("webhook attempt %d failed: %s", attempt + 1, exc)
                time.sleep(0.5 * 2**attempt)


class EmailNotifier:
    name = "email"

    def __init__(self, settings: Settings) -> None:
        self.s = settings

    def send(self, alert: Alert) -> None:
        msg = EmailMessage()
        msg["Subject"] = f"[PdM {alert.status.upper()}] {alert.machine_id} failure risk {alert.probability:.0%}"
        msg["From"], msg["To"] = self.s.email_from, ", ".join(self.s.email_to)
        lines = [alert.message, "", f"Machine time: {alert.timestamp}", "Largest deviations from baseline:"]
        lines += [f"  - {d['sensor']}: {d['value']:.2f} ({d['z']:+.1f} sigma)" for d in alert.drivers]
        msg.set_content("\n".join(lines))
        with smtplib.SMTP(self.s.smtp_host, self.s.smtp_port, timeout=10) as smtp:
            if self.s.smtp_starttls:
                smtp.starttls()
            if self.s.smtp_user:
                smtp.login(self.s.smtp_user, self.s.smtp_password or "")
            smtp.send_message(msg)


def build_notifiers(settings: Settings) -> list[Notifier]:
    notifiers: list[Notifier] = []
    if settings.webhook_url:
        notifiers.append(WebhookNotifier(settings.webhook_url))
    if settings.smtp_host and settings.email_to:
        notifiers.append(EmailNotifier(settings))
    return notifiers


class AlertDispatcher:
    """Records every alert, appends it to a JSONL log and sends it on a worker pool.

    Delivery runs off the request thread so a slow webhook or SMTP server never
    delays ingestion; failures are logged, never raised.
    """

    def __init__(self, notifiers: list[Notifier], log_path: Path | None = None, keep: int = 200) -> None:
        self.notifiers = notifiers
        self._log_path = log_path
        self._recent: deque[Alert] = deque(maxlen=keep)
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="alert")

    def record(self, alert: Alert) -> None:
        with self._lock:
            self._recent.append(alert)
            if self._log_path:
                try:
                    self._log_path.parent.mkdir(parents=True, exist_ok=True)
                    with self._log_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(alert.to_dict()) + "\n")
                except OSError as exc:
                    log.error("could not write alert log: %s", exc)

    def dispatch(self, alert: Alert) -> None:
        self.record(alert)
        log.warning("ALERT %s", alert.message)
        for notifier in self.notifiers:
            self._pool.submit(self._safe_send, notifier, alert)

    @staticmethod
    def _safe_send(notifier: Notifier, alert: Alert) -> None:
        try:
            notifier.send(alert)
        except Exception as exc:  # noqa: BLE001 - delivery must never crash the service
            log.error("%s delivery failed for %s: %s", notifier.name, alert.machine_id, exc)

    def recent(self, limit: int = 50) -> list[dict]:
        with self._lock:
            return [a.to_dict() for a in list(self._recent)[::-1][:limit]]

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=False)
