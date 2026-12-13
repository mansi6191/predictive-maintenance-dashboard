from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient

from pdm.alerts import AlertPolicy
from pdm.api import create_app
from pdm.config import GAP_RESET_SECONDS, SENSORS
from pdm.features import FEATURE_NAMES, build_features, window_features
from pdm.simulator import MachineSimulator, SimConfig

T0 = datetime(2027, 1, 1, tzinfo=timezone.utc)
GOOD = {"temperature": 70.0, "vibration": 2.5, "pressure": 100.0, "rpm": 1500.0, "current": 25.0, "oil_quality": 93.0}


# --- simulator ---------------------------------------------------------------
def test_dataset_shape_labels_and_missing(dataset):
    assert len(SENSORS) >= 5
    assert dataset["failure_event"].sum() > 0
    assert 0.05 < dataset["fail_within_24h"].mean() < 0.4
    assert 0.005 < dataset[list(SENSORS)].isna().mean().mean() < 0.06
    # every failure row is labelled positive; label never looks past the data end
    assert (dataset.loc[dataset["failure_event"], "fail_within_24h"] == 1).all()


def test_degradation_moves_sensors_in_failure_direction():
    healthy = MachineSimulator("a", seed=1, config=SimConfig(missing_prob=0, dropout_prob=0))
    failing = MachineSimulator("b", seed=1, config=SimConfig(missing_prob=0, dropout_prob=0))
    failing.force_degradation(100)
    h = [healthy.step().values for _ in range(95)]
    f = [failing.step().values for _ in range(95)]
    delta = np.mean(f[-10:], axis=0) - np.mean(h[-10:], axis=0)
    assert delta[0] > 10 and delta[1] > 1 and delta[2] < -5 and delta[5] < -10


# --- features: streaming must equal batch --------------------------------------
def test_batch_and_streaming_features_match(dataset):
    g = dataset[dataset["machine_id"] == "M-02"].reset_index(drop=True).iloc[:3000]
    batch = build_features(g).to_numpy()
    window, last = deque(maxlen=288), None
    values, stamps = g[list(SENSORS)].to_numpy(), g["timestamp"].tolist()
    for i in range(len(g)):
        if last is not None:
            gap = (stamps[i] - last).total_seconds()
            if gap <= 0 or gap > GAP_RESET_SECONDS:
                window.clear()
        window.append(values[i])
        last = stamps[i]
        np.testing.assert_allclose(window_features(np.asarray(window)), batch[i], atol=1e-9, equal_nan=True)
    assert batch.shape[1] == len(FEATURE_NAMES)


def test_all_missing_window_does_not_crash():
    feats = window_features(np.full((5, len(SENSORS)), np.nan))
    assert np.isnan(feats[:-1]).sum() > 0 and feats[-1] == 1.0


# --- alert policy ------------------------------------------------------------
def test_policy_confirms_before_firing_and_uses_hysteresis():
    p = AlertPolicy(0.7, consecutive=3, clear_margin=0.15)
    assert [p.update(x) for x in (0.9, 0.9, 0.2)] == [None, None, None]      # spike reset the streak
    assert [p.update(x) for x in (0.8, 0.8, 0.8)] == [None, None, "fire"]
    assert p.update(0.9) is None and p.update(0.6) is None                     # still active: no storm
    assert p.update(0.5) == "resolve"
    assert p.update(float("nan")) is None


# --- service / API -----------------------------------------------------------
def reading(machine="X", minutes=0, **over):
    return {"machine_id": machine, "timestamp": (T0 + timedelta(minutes=5 * minutes)).isoformat(), "readings": {**GOOD, **over}}


@pytest.fixture
def client(service):
    with TestClient(create_app(service)) as c:
        yield c


def test_ingest_handles_missing_and_glitch_values(client):
    r = client.post("/ingest", json=reading(temperature=None, oil_quality=None, vibration=9999))
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability"] <= 1 and body["invalid_values"] == 1
    state = client.get("/machines").json()[0]
    assert set(state["missing_sensors"]) == {"temperature", "oil_quality", "vibration"}


def test_validation_errors(client):
    assert client.post("/ingest", json={**reading(), "readings": {"bogus": 1}}).status_code == 422
    assert client.post("/ingest", json={**reading(), "machine_id": "bad id!"}).status_code == 422
    assert client.post("/ingest/batch", json={"readings": []}).status_code == 422
    assert client.get("/machines/nope/history").status_code == 404


def test_alert_fires_once_and_resolves(client, bundle, monkeypatch):
    level = {"p": 0.95}
    monkeypatch.setattr(bundle, "predict_proba", lambda X: np.full(len(X), level["p"]))
    fired = []
    for i in range(6):
        fired += client.post("/ingest", json=reading(minutes=i)).json()["alert"] or []
    alerts = client.get("/alerts").json()
    assert len(alerts) == 1 and alerts[0]["status"] == "firing" and alerts[0]["machine_id"] == "X"
    assert client.get("/machines").json()[0]["status"] == "alert"

    level["p"] = 0.1
    resolved = client.post("/ingest", json=reading(minutes=7)).json()["alert"]
    assert resolved["status"] == "resolved"
    assert client.get("/machines").json()[0]["status"] == "ok"


def test_batch_matches_single_ingest_and_history(client):
    batch = {"readings": [reading("A", i) for i in range(5)] + [reading("B", i) for i in range(5)]}
    out = client.post("/ingest/batch", json=batch).json()
    assert out["processed"] == 10
    assert len(client.get("/machines/A/history?limit=3").json()) == 3


def test_repair_gap_resets_window(service):
    from pdm.service import IncomingReading

    for i in range(20):
        service.ingest([IncomingReading("G", T0 + timedelta(minutes=5 * i), GOOD)])
    service.ingest([IncomingReading("G", T0 + timedelta(hours=10), GOOD)])
    assert service.machines()[0]["window_len"] == 1


def test_drift_is_flagged(service):
    from pdm.service import IncomingReading

    shifted = {**GOOD, "temperature": 150.0}
    for i in range(80):
        service.ingest([IncomingReading("D", T0 + timedelta(minutes=5 * i), shifted)])
    assert "temperature" in service.machines()[0]["drifting"]
