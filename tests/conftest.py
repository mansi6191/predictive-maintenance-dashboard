from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from pdm.alerts import AlertDispatcher  # noqa: E402
from pdm.config import Settings  # noqa: E402
from pdm.service import PredictionService  # noqa: E402
from pdm.simulator import generate_dataset  # noqa: E402
from pdm.train import train_model  # noqa: E402


@pytest.fixture(scope="session")
def dataset():
    return generate_dataset(n_machines=3, days=30, seed=3)


@pytest.fixture(scope="session")
def bundle(dataset):
    return train_model(dataset, n_estimators=20)


@pytest.fixture
def service(bundle):
    settings = Settings(alerts_log=None)
    dispatcher = AlertDispatcher([], None)
    yield PredictionService(bundle, settings, dispatcher)
    dispatcher.close()
