"""Smoke test: the dashboard script renders against a stubbed API without exceptions."""
from __future__ import annotations

from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

DASHBOARD = str(Path(__file__).parents[1] / "pdm" / "dashboard.py")
READINGS = {"temperature": 70.0, "vibration": 2.5, "pressure": 100.0, "rpm": 1500.0, "current": 25.0, "oil_quality": None}


def _fake_get(url, params=None, timeout=None):
    path = url.split("8000", 1)[1] if "8000" in url else url
    machine = {"machine_id": "M-01", "timestamp": "2027-01-01T10:00:00+00:00", "probability": 0.82, "status": "alert",
               "alert_active": True, "readings": READINGS, "missing_sensors": ["oil_quality"], "invalid_values": 0,
               "drift_z": {"temperature": 2.4}, "drifting": ["temperature"], "window_len": 100}
    history = [{"timestamp": f"2027-01-01T0{h}:00:00+00:00", "probability": 0.1 * h, "readings": READINGS} for h in range(1, 9)]
    alert = {"machine_id": "M-01", "timestamp": "2027-01-01T10:00:00+00:00", "probability": 0.82, "threshold": 0.7,
             "status": "firing", "message": "M-01: failure probability 82%", "drivers": []}
    payload = {"/machines": [machine], "/alerts": [alert], "/model": {"alert_threshold": 0.7, "alert_consecutive": 3}}.get(
        path, history if path.endswith("/history") else None)
    resp = mock.Mock()
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


def test_dashboard_renders():
    with mock.patch("requests.get", side_effect=_fake_get):
        at = AppTest.from_file(DASHBOARD, default_timeout=20).run()
    assert not at.exception, at.exception
    assert any("Active alerts" == m.label for m in at.metric)
