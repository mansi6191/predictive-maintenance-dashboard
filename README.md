# Predictive Maintenance Dashboard with Real-Time Alerts

Streaming sensor data → feature engineering → Random Forest (P(failure within 24 h)) → live dashboard + alerts (webhook / email), all containerized.

```
 simulator (pdm.stream)          FastAPI service (pdm.api)                 Streamlit dashboard
 5 machines x 6 sensors  ──POST /ingest/batch──▶  windows → features → model ──▶ /machines /history /alerts ──▶ :8501
 missing data, drift, gaps                          │ alert policy (3 consecutive ≥ 0.7, hysteresis)
                                                    └─▶ webhook / email / alerts.jsonl
 trainer (pdm.train, one-shot) ──▶ models volume ──▶ api
```

| Requirement | Where |
|---|---|
| ≥ 5 sensor streams | 6 sensors: temperature, vibration, pressure, rpm, current, oil_quality (`pdm/config.py`, `pdm/simulator.py`) |
| Streaming ingestion | Simulated generator `pdm/stream.py` → `POST /ingest/batch` (Kafka: see *Using real data*) |
| Binary classifier, 24 h window | Random Forest in `pdm/train.py`, label = failure within next 24 h |
| Real-time dashboard | `pdm/dashboard.py` (Streamlit): live sensors, failure probability, alert state |
| Alerting at threshold (0.7) | `pdm/alerts.py`: webhook and email, plus JSONL log |
| Docker + runbook | `Dockerfile`, `docker-compose.yml`, this file |

## Quick start (Docker)

```bash
cp .env.example .env          # optional: change threshold, add SMTP settings
docker compose up --build
```

First start trains the model (about 2 minutes on 2 cores), then the API, simulator and dashboard come up.

| What | URL / command |
|---|---|
| Dashboard | http://localhost:8501 |
| API docs (Swagger) | http://localhost:8000/docs |
| Alerts as they fire | `docker compose logs -f webhook-sink` |
| Model metrics | `docker compose exec api cat /models/metrics.json` or `GET /model` |

The simulator forces a fault on machine `M-03` about 30 s after start, so an alert shows up within roughly 1–2 minutes. Other machines degrade randomly over a few minutes of wall-clock time.

**Verify alert delivery any time:** `curl -X POST localhost:8000/alerts/test` pushes a test alert through every configured channel.

## Run without Docker

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pdm.train --out models                                  # ~2 min
MODEL_PATH=models/model.joblib uvicorn pdm.api:app --port 8000    # terminal 1
python -m pdm.stream --api http://localhost:8000                  # terminal 2
API_URL=http://localhost:8000 streamlit run pdm/dashboard.py      # terminal 3
python -m pytest                                                  # tests
```

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `ALERT_THRESHOLD` | `0.7` | Probability that triggers an alert |
| `ALERT_CONSECUTIVE` | `3` | Consecutive readings ≥ threshold needed (filters single-reading spikes) |
| `ALERT_CLEAR_MARGIN` | `0.15` | Alert clears when probability < threshold − margin (prevents alert storms) |
| `ALERT_WEBHOOK_URL` | demo sink | JSON POST; includes a `text` field so Slack/Teams-style hooks work |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `EMAIL_FROM`, `EMAIL_TO` | empty | Email alerts; needs `SMTP_HOST` and `EMAIL_TO` |
| `HISTORY_SIZE` | `2000` | Points kept per machine for the dashboard |
| `MODEL_PATH`, `ALERTS_LOG` | `/models/model.joblib`, `/data/alerts.jsonl` | Paths inside the container |

SMS is not built in. Point `ALERT_WEBHOOK_URL` at an SMS gateway (e.g. a Twilio function) or use an email-to-SMS address in `EMAIL_TO`.

## Design notes

- **Labels and evaluation.** `fail_within_24h = 1` if the machine fails in the next 24 h. The last 24 h of each machine are dropped (right-censoring). Train/test is a chronological 70/30 split with a 24 h embargo so training labels cannot leak test-period failures.
- **One feature code path.** `build_features` (pandas, training) and `window_features` (numpy, serving) are tested to match to 1e-9, so there is no train/serve skew.
- **Missing data.** Per-value and multi-step sensor dropouts are NaN-aware in every feature; the model pipeline median-imputes; readings outside physical bounds are treated as missing; a `missing_frac` feature is included.
- **Sensor drift.** Training data includes slow calibration drift on temperature. At runtime the API compares each sensor's 24 h mean to the healthy training baseline and flags |z| > 2 (shown on the dashboard). This is a distribution-shift flag: a degrading machine can trigger it too. It does not auto-recalibrate or retrain.
- **High velocity.** Readings are batched; features are computed per reading and the model is called once per batch. Measured on a 2-core sandbox: ~7,000 readings/s with batches of 500 (~70 ms per request), ~2,900/s at batches of 50. Alert delivery runs on a worker pool so slow webhooks/SMTP never block ingestion.
- **Windows reset on gaps.** A gap over 30 min (repair, outage) or a non-increasing timestamp clears a machine's window, in training and serving alike.
- **Alert quality is measured, not assumed.** `train.py` replays the held-out period through the production alert policy (see `metrics.json → alerting`).

## Operations

- **Retrain:** `docker compose run --rm trainer`, then `docker compose restart api`. The API loads the model at startup. Machine state is in memory and rebuilds from the next readings (about 6 h of machine time for full windows).
- **Alert history:** `docker compose exec api cat /data/alerts.jsonl` (persists in the `alert-data` volume).
- **Reset everything:** `docker compose down -v`.
- **Logs:** `docker compose logs -f api simulator`.

| Symptom | Check |
|---|---|
| Dashboard says "Cannot reach the API" | `docker compose ps`; `docker compose logs api` (model missing → rerun `trainer`) |
| "Waiting for sensor data" | `docker compose logs simulator` |
| No webhook/email | `curl -X POST localhost:8000/alerts/test`; delivery errors appear in `api` logs |
| API fails at start with a model error | Model and image versions differ → retrain with the same image |

## Using real data instead of the simulator

Replace `pdm/stream.py` with a Kafka consumer (e.g. `confluent-kafka`) that batches messages and POSTs them to `/ingest/batch`, or calls `PredictionService.ingest` directly (`pdm/service.py` has no web dependency). Payload per reading:

```json
{"machine_id": "M-01", "timestamp": "2027-01-01T10:00:00Z",
 "readings": {"temperature": 71.2, "vibration": 2.4, "pressure": 101.0, "rpm": 1495, "current": 24.1, "oil_quality": null}}
```

For real data, retrain on your own labelled history (replace `generate_dataset` in `train.py`) and tune the threshold using `metrics.json`.

## Known limitations

- Data is simulated, so the reported metrics describe the simulator, not a real plant.
- Kafka is not included; the source is the simulator (allowed by the brief).
- State is in memory and the API runs as a single worker. Scaling out needs sharding by `machine_id` or an external state store.
- No authentication on the API; put it behind a reverse proxy or API gateway before exposing it. The model file is a pickle: only load files your own training job produced.
- Docker files were validated with `docker compose config` but not built in the authoring environment (no Docker daemon); the app itself was run end to end locally.
