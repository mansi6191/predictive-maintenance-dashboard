"""Live sensor stream: simulated machines posting one batch of readings per tick.

    python -m pdm.stream --api http://localhost:8000 --machines 5 --tick-seconds 1

One tick = 5 minutes of machine time, so a day of machine time passes in 288 ticks.
To demo alerting without waiting for a random failure, `--fault-machine` forces one
machine into a degradation episode after `--fault-after` ticks.

This module is the pluggable "source" of the pipeline: replace it with a Kafka consumer
that calls `POST /ingest/batch` (or `PredictionService.ingest`) to use a real stream.
"""
from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timezone

import requests

from .config import STEP_MINUTES
from .simulator import MachineSimulator, SimConfig

log = logging.getLogger("pdm.stream")

# live demo: failures come every few minutes of wall-clock time instead of every few days
LIVE_CONFIG = SimConfig(mean_healthy_steps=700, min_healthy_steps=300, degrade_steps=(150, 420))


def post_with_retry(session: requests.Session, url: str, payload: dict, max_wait: float = 30.0) -> dict | None:
    """POST with exponential backoff; returns None if the API stays unreachable."""
    delay = 0.5
    while True:
        try:
            resp = session.post(url, json=payload, timeout=10)
            if resp.status_code < 500:
                resp.raise_for_status()   # 4xx = our payload is wrong: retrying will not help
                return resp.json()
            log.warning("API returned %d, retrying", resp.status_code)
        except requests.ConnectionError as exc:
            log.warning("API unreachable (%s), retrying in %.1fs", type(exc).__name__, delay)
        except requests.RequestException as exc:
            log.error("dropping batch: %s", exc)
            return None
        if delay >= max_wait:
            return None
        time.sleep(delay)
        delay = min(delay * 2, max_wait)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--machines", type=int, default=5)
    ap.add_argument("--tick-seconds", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--fault-machine", default="M-03", help="machine id to push into degradation ('' to disable)")
    ap.add_argument("--fault-after", type=int, default=30, help="ticks before the forced degradation starts")
    ap.add_argument("--fault-steps", type=int, default=200, help="ticks from first symptoms to failure")
    ap.add_argument("--max-ticks", type=int, default=0, help="stop after N ticks (0 = run forever)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    start = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    sims = [
        MachineSimulator(f"M-{i + 1:02d}", seed=[args.seed, i], config=LIVE_CONFIG, start=start)
        for i in range(args.machines)
    ]
    url = args.api.rstrip("/") + "/ingest/batch"
    session = requests.Session()
    log.info("streaming %d machines to %s every %.2fs (1 tick = %d min machine time)",
             len(sims), url, args.tick_seconds, STEP_MINUTES)

    tick_no, next_at = 0, time.monotonic()
    while args.max_ticks == 0 or tick_no < args.max_ticks:
        tick_no += 1
        if args.fault_machine and tick_no == args.fault_after:
            for sim in sims:
                if sim.machine_id == args.fault_machine and sim.force_degradation(args.fault_steps):
                    log.warning("forcing degradation on %s (failure in ~%d ticks)", sim.machine_id, args.fault_steps)

        readings = []
        for sim in sims:
            tick = sim.step()
            if tick is not None:   # machines under repair send nothing
                readings.append({"machine_id": sim.machine_id, "timestamp": tick.timestamp.isoformat(), "readings": tick.readings()})
            if tick is not None and tick.failure:
                log.warning("%s FAILED at %s", sim.machine_id, tick.timestamp.isoformat())
        if readings:
            post_with_retry(session, url, {"readings": readings})

        next_at += args.tick_seconds
        time.sleep(max(0.0, next_at - time.monotonic()))


if __name__ == "__main__":
    main()
