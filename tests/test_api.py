"""API tests. They run on an untrained model and random raw rows, so they need no dataset.

Skipped when the API's own packages (api/requirements.txt) are not installed.
"""

import os

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

import config
from api.main import create_app
from api.service import EngineService, plain
from evaluation.card import format_card
from models import build_model
from models.inference import Predictor


def _raw_rows(engine_id, n_cycles, final_rul=0, seed=0):
    """Random raw rows of one engine, with the uncapped 'rul' column the service expects."""
    rng = np.random.default_rng(seed + engine_id)
    rows = pd.DataFrame(rng.uniform(0, 1, (n_cycles, len(config.RAW_COLUMNS))), columns=list(config.RAW_COLUMNS))
    rows["engine_id"] = engine_id
    rows["cycle"] = np.arange(1, n_cycles + 1)
    rows["rul"] = n_cycles - rows["cycle"] + final_rul
    return rows


def _identity_scaler():
    from data.preprocess import MinMaxScaler

    scaler = MinMaxScaler()
    scaler.min_ = np.zeros(config.N_SENSORS)
    scaler.max_ = np.ones(config.N_SENSORS)
    return scaler


# test: engines 1-3 stop before failure, engine 3 is shorter than one window. val: 4-5 run to failure,
# and engine 5 lives long enough for its early RUL to hit the cap.
TEST_ENGINES = {1: 45, 2: 80, 3: 12}
VAL_ENGINES = {4: 60, 5: 200}


@pytest.fixture(scope="module")
def service():
    torch.manual_seed(0)
    predictor = Predictor(build_model("attention").eval(), _identity_scaler(), "attention")
    raw = {
        "test": pd.concat([_raw_rows(eid, n, final_rul=20) for eid, n in TEST_ENGINES.items()]),
        "val": pd.concat([_raw_rows(eid, n) for eid, n in VAL_ENGINES.items()]),
    }
    return EngineService(predictor, raw)


@pytest.fixture(scope="module")
def client(service):
    with TestClient(create_app(service)) as c:
        yield c


def test_status_lists_sensors_and_splits(client):
    body = client.get("/api/status").json()
    assert [s["id"] for s in body["sensors"]] == list(config.SENSORS)
    assert all(s["name"] for s in body["sensors"])
    assert {s["id"]: s["engines"] for s in body["splits"]} == {"test": 3, "val": 2}
    assert body["window"] == config.WINDOW and body["has_attention"] is True
    assert body["uniform_attention"] == pytest.approx(1 / config.N_SENSORS, abs=1e-6)
    assert body["health_exponent"] == config.HEALTH_EXPONENT and body["rul_cap"] == config.RUL_CAP
    assert {s["id"]: s["run_to_failure"] for s in body["splits"]} == {"test": False, "val": True}


def test_fleet_is_sorted_most_urgent_first(client):
    body = client.get("/api/fleet", params={"split": "test"}).json()
    engines = body["engines"]
    assert sorted(e["engine_id"] for e in engines) == sorted(TEST_ENGINES)
    assert [e["rul_pred"] for e in engines] == sorted(e["rul_pred"] for e in engines)
    assert sum(body["counts"].values()) == len(engines)
    assert set(body["counts"]) == set(config.STAGE_NAMES)
    for e in engines:
        assert e["cycle"] == TEST_ENGINES[e["engine_id"]]
        assert e["rul_actual"] == 20 and e["top_sensor"] in config.SENSORS
        assert 0 <= e["life_stage_acc"] <= 1


def test_history_matches_the_predictor_at_every_cycle(client, service):
    body = client.get("/api/engines/val/5").json()
    n = VAL_ENGINES[5]
    assert body["cycles"] == list(range(config.WINDOW, n + 1))
    assert body["recorded_cycles"] == n and body["fails_at"] == n
    assert body["rul_actual"][0] == n - config.WINDOW and body["rul_actual"][-1] == 0
    assert max(body["rul_actual"]) > config.RUL_CAP and max(body["rul_true"]) == config.RUL_CAP
    assert len(body["attention"]) == len(body["cycles"])
    assert np.allclose(np.sum(body["attention"], axis=1), 1.0, atol=1e-2)
    assert len(body["readings"]["cycles"]) == n and set(body["readings"]["sensors"]) == set(config.SENSORS)

    rows = service._rows("val", 5).drop(columns="rul")
    for cycle in (config.WINDOW, 77, n):
        expected = service.predictor.predict(rows, cycle)
        i = body["cycles"].index(cycle)
        assert body["rul_pred"][i] == pytest.approx(expected["rul"], abs=1e-3)
        assert body["health_pred"][i] == pytest.approx(expected["health"], abs=1e-3)
        assert body["stage_pred"][i] == expected["stage"]


def test_short_engine_gets_one_padded_window(client):
    body = client.get("/api/engines/test/3").json()
    assert body["cycles"] == [TEST_ENGINES[3]]
    assert body["fails_at"] == TEST_ENGINES[3] + 20
    card = client.get("/api/engines/test/3/card").json()
    assert card["padded_timesteps"] == config.WINDOW - TEST_ENGINES[3]
    assert card["rul"] == pytest.approx(body["rul_pred"][0], abs=1e-3)


def test_card_matches_the_cli_card(client, service):
    body = client.get("/api/engines/val/4/card", params={"cycle": 40}).json()
    rows = service._rows("val", 4)
    expected = service.predictor.predict(rows.drop(columns="rul"), 40)
    assert body["text"] == format_card(expected, true_rul=20)
    assert body["cycle"] == 40 and body["rul_actual"] == 20 and body["stage_true"] == "CRITICAL"
    assert body["window_cycles"] == list(range(11, 41)) and body["padded_timesteps"] == 0
    matrix = np.asarray(body["attention"]["matrix"])
    assert matrix.shape == (config.WINDOW, config.N_SENSORS)
    assert np.allclose(matrix.sum(axis=1), 1.0, atol=1e-2)
    assert [t["sensor"] for t in body["top_sensors"]] == [s for s, _ in expected["top_sensors"]]

    last = client.get("/api/engines/val/4/card").json()
    assert last["cycle"] == VAL_ENGINES[4] and last["rul_actual"] == 0


def test_unknown_engine_cycle_or_split(client):
    assert client.get("/api/engines/test/999").status_code == 404
    r = client.get("/api/engines/test/1/card", params={"cycle": 500})
    assert r.status_code == 404 and "no cycle 500" in r.json()["detail"]
    assert client.get("/api/fleet", params={"split": "train"}).status_code == 404  # valid name, not loaded here
    assert client.get("/api/fleet", params={"split": "nope"}).status_code == 422
    assert client.get("/api/engines/nope/1").status_code == 422


def test_simulate_breaks_one_sensor(client):
    card = client.get("/api/engines/val/5/card", params={"cycle": 100}).json()
    r = client.post("/api/engines/val/5/simulate", json={"sensor": "s11", "mode": "dead", "cycle": 100})
    body = r.json()
    assert r.status_code == 200
    assert body["clean"]["rul"] == pytest.approx(card["rul"], abs=1e-3)
    assert body["series"]["broken"] == [0.0] * config.WINDOW
    assert len(body["series"]["clean"]) == config.WINDOW
    assert body["rul_change"] == pytest.approx(body["broken"]["rul"] - body["clean"]["rul"], abs=1e-3)
    assert [row["sensor"] for row in body["sweep"]] == list(config.SENSORS)
    picked = next(row for row in body["sweep"] if row["sensor"] == "s11")
    assert picked["rul"] == pytest.approx(body["broken"]["rul"], abs=1e-3)
    assert picked["attention"] == pytest.approx(body["attention"]["clean"], abs=1e-3)

    stuck = client.post("/api/engines/val/5/simulate", json={"sensor": "s2", "mode": "stuck"}).json()
    assert stuck["cycle"] == VAL_ENGINES[5]
    assert len(set(stuck["series"]["broken"])) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"sensor": "s1", "mode": "dead"},  # s1 is a dropped sensor
        {"sensor": "s11", "mode": "melted"},
        {"sensor": "s11"},
        {"sensor": "s11", "mode": "dead", "cycle": 0},
        {"sensor": "s11", "mode": "dead", "extra": 1},
    ],
)
def test_simulate_rejects_bad_input(client, payload):
    assert client.post("/api/engines/val/5/simulate", json=payload).status_code == 422


def _readings(rows):
    return rows[["cycle", *config.SENSORS]].to_dict(orient="records")


def test_predict_from_raw_readings_matches_the_card(client, service):
    rows = service._rows("val", 4)
    card = client.get("/api/engines/val/4/card", params={"cycle": 50}).json()
    r = client.post("/api/predict", json={"readings": _readings(rows), "engine_id": 4, "cycle": 50})
    body = r.json()
    assert r.status_code == 200
    assert body["rul"] == pytest.approx(card["rul"], abs=1e-3)
    assert body["stage_name"] == card["stage_name"] and body["engine_id"] == 4
    assert "rul_actual" not in body and "Actual RUL" not in body["text"]

    # readings in any order, no cycle given: the last cycle is used
    shuffled = client.post("/api/predict", json={"readings": _readings(rows.sample(frac=1, random_state=0))}).json()
    assert shuffled["cycle"] == VAL_ENGINES[4]


def test_predict_rejects_bad_readings(client, service):
    readings = _readings(service._rows("val", 4).head(5))
    assert client.post("/api/predict", json={"readings": []}).status_code == 422
    assert client.post("/api/predict", json={"readings": readings + readings[:1]}).status_code == 422
    missing = [{k: v for k, v in readings[0].items() if k != "s11"}]
    assert client.post("/api/predict", json={"readings": missing}).status_code == 422
    assert client.post("/api/predict", json={"readings": readings, "cycle": 99}).status_code == 404


def test_models_reports_finished_runs(tmp_path):
    from data.preprocess import save_datasets
    from fakes import fake_dataset
    from models.train import split_by_engine, train, write_predictions

    train_batch, val_batch = split_by_engine(fake_dataset(n_engines=6))
    runs_dir, data_dir = tmp_path / "runs", tmp_path / "data"
    for name in ("attention_real", "cnn_real", "cnn_fake"):
        model_name = name.split("_")[0]
        model, _ = train(model_name, {"train": train_batch, "val": val_batch}, str(runs_dir / name), epochs=1, verbose=False)
        write_predictions(model, val_batch, str(runs_dir / name))
    (runs_dir / "ablation").mkdir()
    save_datasets({"val": val_batch}, _identity_scaler(), str(data_dir))

    predictor = Predictor(build_model("attention").eval(), _identity_scaler(), "attention")
    service = EngineService(predictor, {}, {"run": "attention_real"}, str(runs_dir), str(data_dir))
    body = service.models()
    assert body["serving"] == "attention_real"
    assert [r["run"] for r in body["runs"]] == ["cnn_real", "attention_real"]  # model order, fake run skipped
    cnn, attention = body["runs"]
    for run in body["runs"]:
        assert run["test"]["n"] == len(val_batch["X"]) and run["val"]["rul_rmse"] > 0
        assert set(run["val_errors_by_stage"]) == set(config.STAGE_NAMES)
        assert run["history"]["epoch"] == [1]
        assert len(run["test_points"]["rul_pred"]) == run["test"]["n"]
    assert cnn["attention_by_stage"] is None
    assert set(attention["attention_by_stage"]["HEALTHY"]) == set(config.SENSORS)


def test_api_answers_503_until_the_model_exists(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("artifacts/runs/attention_real/best.pt")

    monkeypatch.setattr(EngineService, "load", classmethod(missing))
    with TestClient(create_app()) as c:
        r = c.get("/api/status")
        assert r.status_code == 503
        assert "python -m data.preprocess" in r.json()["detail"] and "best.pt" in r.json()["detail"]
        assert c.get("/").status_code == 200


def test_frontend_is_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    # every file the page asks for is there
    for path in ("/static/styles.css", "/static/app.js", "/static/charts.js"):
        assert path in page.text or path == "/static/charts.js"
        assert client.get(path).status_code == 200
    assert 'from "/static/charts.js"' in client.get("/static/app.js").text
    assert client.get("/docs").status_code == 200


def test_bundled_model_serves_the_whole_test_fleet():
    """The files a host needs are in the repo: the app starts from them and scores all 100 test engines."""
    from api.service import DEFAULT_RUN

    if not os.path.exists(os.path.join(DEFAULT_RUN, "best.pt")):
        pytest.skip("no trained model in artifacts/runs/attention_real")
    with TestClient(create_app()) as c:
        status = c.get("/api/status")
        assert status.status_code == 200, status.text
        assert {s["id"]: s["engines"] for s in status.json()["splits"]} == {"test": 100, "val": 20, "train": 80}
        fleet = c.get("/api/fleet", params={"split": "test"}).json()
        assert sum(fleet["counts"].values()) == 100
        runs = c.get("/api/models").json()["runs"]
        assert status.json()["model"]["run"] in [r["run"] for r in runs]
        assert all(r["val"] is not None for r in runs)


def test_onednn_is_off_so_a_single_window_runs_on_linux(client):
    """A card is a batch of one, which oneDNN's LSTM rejects on Linux. Found in the container, not on a Mac."""
    assert torch.backends.mkldnn.enabled is False
    assert client.get("/api/engines/val/4/card", params={"cycle": 40}).status_code == 200
    body = {"sensor": config.SENSORS[0], "mode": "dead", "cycle": 40}
    assert client.post("/api/engines/val/4/simulate", json=body).status_code == 200


def test_plain_makes_values_json_safe():
    out = plain({"a": np.float32(1.23456789), "b": np.array([1, 2]), "c": float("nan"), 3: np.bool_(True), "d": np.int64(7)})
    assert out == {"a": 1.2346, "b": [1, 2], "c": None, "3": True, "d": 7}
