"""Everything the API serves, computed from the trained model and the raw FD001 files.

    service = EngineService.load()                  # artifacts/runs/attention_real + data/raw
    service.fleet("test")                           # one row per engine, most urgent first
    service.history("val", 12)                      # predictions at every cycle of one engine
    service.card("val", 12, cycle=150)              # the output card, with its attention window
    service.simulate("val", 12, 150, "s11", "dead") # break one sensor, see the prediction move
    service.models()                                # metrics for every finished training run

Engines come in three groups:
    test    100 engines whose record stops before failure (test_FD001.txt)
    val     the 20 run-to-failure engines held out of training
    train   the 80 run-to-failure engines the model was trained on

Every method returns plain Python (lists, dicts, floats), ready for JSON.
"""

import json
import math
import os

import numpy as np
import pandas as pd
import torch

import config
from evaluation.attention import UNIFORM, attention_by_stage, sensor_attention
from evaluation.card import format_card
from evaluation.metrics import errors_by_stage, summarize
from evaluation.sensor_failure import corrupt
from labels import cap_rul, health_score, health_stage
from models.heads import HEALTH_MAX
from models.inference import Predictor, window_from_rows

# oneDNN's LSTM cannot run a batch of one on Linux ("could not create a primitive", seen with
# torch 2.16 on aarch64), and a card is a batch of one. The models are small, so the plain CPU
# path costs nothing. Set once for the process: a per-call switch would race between requests.
torch.backends.mkldnn.enabled = False

DEFAULT_RUN = os.path.join(config.ARTIFACTS_DIR, "runs", "attention_real")
DATA_DIR = os.path.join(config.ARTIFACTS_DIR, "data")
MODES = ("stuck", "noise", "dead")
MODEL_ORDER = ("cnn", "cnn_lstm", "attention")

SPLITS = {
    "test": ("Test fleet", "Engines whose record stops before failure. The model has never seen them."),
    "val": ("Held-out engines", "Run-to-failure engines kept out of training."),
    "train": ("Training engines", "Run-to-failure engines the model was trained on."),
}

# C-MAPSS sensor channels (Saxena et al., 2008)
SENSOR_NAMES = {
    "s1": "Total temperature at fan inlet",
    "s2": "Total temperature at LPC outlet",
    "s3": "Total temperature at HPC outlet",
    "s4": "Total temperature at LPT outlet",
    "s5": "Pressure at fan inlet",
    "s6": "Total pressure in bypass duct",
    "s7": "Total pressure at HPC outlet",
    "s8": "Physical fan speed",
    "s9": "Physical core speed",
    "s10": "Engine pressure ratio",
    "s11": "Static pressure at HPC outlet",
    "s12": "Ratio of fuel flow to Ps30",
    "s13": "Corrected fan speed",
    "s14": "Corrected core speed",
    "s15": "Bypass ratio",
    "s16": "Burner fuel-air ratio",
    "s17": "Bleed enthalpy",
    "s18": "Demanded fan speed",
    "s19": "Demanded corrected fan speed",
    "s20": "HPT coolant bleed",
    "s21": "LPT coolant bleed",
}


class NotFound(LookupError):
    """An engine, cycle or split that does not exist. The API turns it into a 404."""


def plain(obj, digits=4):
    """numpy and pandas values -> JSON-safe Python. Floats are rounded; NaN and inf become None."""
    if isinstance(obj, dict):
        return {str(k): plain(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v, digits) for v in obj]
    if isinstance(obj, np.ndarray):
        return plain(obj.tolist(), digits)
    if isinstance(obj, (pd.Series, pd.Index)):
        return plain(obj.tolist(), digits)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return round(value, digits) if math.isfinite(value) else None
    return obj


class EngineService:
    def __init__(self, predictor, raw, info=None, runs_dir=None, data_dir=DATA_DIR):
        """raw maps a split name to its raw rows: config.RAW_COLUMNS plus an uncapped 'rul' column.

        runs_dir holds the finished training runs that models() reports on.
        data_dir holds the saved validation split, used for their validation metrics.
        """
        unknown = set(raw) - set(SPLITS)
        assert not unknown, f"unknown splits {sorted(unknown)}, expected some of {sorted(SPLITS)}"
        self.predictor = predictor
        self.info = info or {"run": None, "model_name": predictor.model_name}
        self.runs_dir = runs_dir
        self.data_dir = data_dir
        self._engines = {
            split: {int(eid): rows.sort_values("cycle").reset_index(drop=True) for eid, rows in df.groupby("engine_id")}
            for split, df in raw.items()
        }
        self._history = {}
        self._fleet = {}
        self._models = None

    @classmethod
    def load(cls, run_dir=DEFAULT_RUN, data_dir=DATA_DIR, runs_dir=None):
        """Needs `python -m data.preprocess` and a finished training run. Raises FileNotFoundError otherwise."""
        from data.preprocess import MinMaxScaler, add_test_rul, add_train_rul, load_raw, load_test_rul, split_engines
        from models.train import load_checkpoint

        model, ckpt = load_checkpoint(os.path.join(run_dir, "best.pt"))
        with open(os.path.join(data_dir, "scaler.json")) as f:
            scaler = MinMaxScaler.from_dict(json.load(f))

        train = add_train_rul(load_raw("train"))
        train_ids, val_ids = split_engines(train["engine_id"])
        raw = {
            "test": add_test_rul(load_raw("test"), load_test_rul()),
            "val": train[train["engine_id"].isin(val_ids)],
            "train": train[train["engine_id"].isin(train_ids)],
        }
        info = {
            "run": os.path.basename(os.path.normpath(run_dir)),
            "model_name": ckpt["model_name"],
            "epoch": ckpt.get("epoch"),
            "val_rul_rmse": ckpt.get("val_rul_rmse"),
        }
        runs_dir = runs_dir or os.path.dirname(os.path.normpath(run_dir))
        return cls(Predictor(model, scaler, ckpt["model_name"]), raw, info, runs_dir, data_dir)

    # ---- lookups

    def _rows(self, split, engine_id):
        if split not in self._engines:
            raise NotFound(f"no split {split!r}, expected one of {sorted(self._engines)}")
        if engine_id not in self._engines[split]:
            raise NotFound(f"no engine {engine_id} in the {split} engines")
        return self._engines[split][engine_id]

    def _cycle(self, rows, cycle):
        """The requested cycle, or the engine's last one. Raises NotFound for a cycle it never ran."""
        last = int(rows["cycle"].iloc[-1])
        if cycle is None:
            return last
        if cycle not in set(rows["cycle"]):
            raise NotFound(f"engine {int(rows['engine_id'].iloc[0])} has no cycle {cycle}, it ran 1 to {last}")
        return int(cycle)

    # ---- the model

    @torch.no_grad()
    def _forward(self, X):
        """(n, WINDOW, N_SENSORS) scaled input -> clipped predictions as numpy arrays."""
        model = self.predictor.model
        device = next(model.parameters()).device
        out = model(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(device))
        probs = torch.softmax(out["stage_logits"], dim=-1).cpu().numpy()
        return {
            "rul": np.clip(out["rul"].cpu().numpy(), 0, config.RUL_CAP),
            "health": np.clip(out["health"].cpu().numpy(), 0, HEALTH_MAX),
            "stage": probs.argmax(axis=1),
            "stage_probs": probs,
            "attn": out["attn"].cpu().numpy() if out["attn"] is not None else None,
        }

    def _windows(self, rows):
        """Every window of one engine and the cycle each one ends at.

        Full windows only, as in training. An engine shorter than WINDOW gets its single
        padded window, as in data.preprocess.make_last_windows.
        """
        if len(rows) < config.WINDOW:
            return window_from_rows(rows, self.predictor.scaler)[None], rows["cycle"].to_numpy()[-1:]
        values = self.predictor.scaler.transform(rows)[list(config.SENSORS)].to_numpy(dtype=np.float32)
        X = np.lib.stride_tricks.sliding_window_view(values, config.WINDOW, axis=0).transpose(0, 2, 1)
        return X, rows["cycle"].to_numpy()[config.WINDOW - 1 :]

    # ---- endpoints

    def status(self):
        return plain(
            {
                "model": self.info,
                "has_attention": self.predictor.model_name == "attention",
                "window": config.WINDOW,
                "rul_cap": config.RUL_CAP,
                "health_exponent": config.HEALTH_EXPONENT,
                "healthy_above": config.HEALTHY_ABOVE,
                "critical_below": config.CRITICAL_BELOW,
                "stages": list(config.STAGE_NAMES),
                "sensors": [{"id": s, "name": SENSOR_NAMES[s]} for s in config.SENSORS],
                "uniform_attention": UNIFORM,
                "modes": list(MODES),
                "splits": [
                    {
                        "id": split,
                        "label": SPLITS[split][0],
                        "description": SPLITS[split][1],
                        "engines": len(engines),
                        "run_to_failure": split != "test",
                    }
                    for split, engines in self._engines.items()
                ],
            },
            digits=6,
        )

    def history(self, split, engine_id):
        """Predictions and true labels at every windowed cycle of one engine, plus its raw readings."""
        key = (split, engine_id)
        if key not in self._history:
            rows = self._rows(split, engine_id)
            X, cycles = self._windows(rows)
            out = self._forward(X)
            actual = rows.set_index("cycle")["rul"].loc[cycles].to_numpy()
            last = int(rows["cycle"].iloc[-1])
            self._history[key] = plain(
                {
                    "engine_id": engine_id,
                    "split": split,
                    "recorded_cycles": len(rows),
                    "last_cycle": last,
                    "fails_at": last + int(rows["rul"].iloc[-1]),
                    "cycles": cycles,
                    "rul_pred": out["rul"],
                    "health_pred": out["health"],
                    "stage_pred": out["stage"],
                    "rul_true": cap_rul(actual),
                    "rul_actual": actual,
                    "health_true": health_score(actual),
                    "stage_true": health_stage(actual),
                    "attention": sensor_attention(out["attn"]) if out["attn"] is not None else None,
                    "readings": {
                        "cycles": rows["cycle"],
                        "sensors": {s: rows[s] for s in config.SENSORS},
                    },
                }
            )
        return self._history[key]

    def fleet(self, split):
        """One row per engine at its last recorded cycle, most urgent (lowest predicted RUL) first.

        life_rmse and life_stage_acc score the model over the engine's whole record.
        """
        if split not in self._engines:
            raise NotFound(f"no split {split!r}, expected one of {sorted(self._engines)}")
        if split not in self._fleet:
            engines = []
            for engine_id in self._engines[split]:
                h = self.history(split, engine_id)
                error = np.asarray(h["rul_pred"]) - np.asarray(h["rul_true"])
                attn = h["attention"][-1] if h["attention"] is not None else None
                engines.append(
                    {
                        "engine_id": engine_id,
                        "cycle": h["cycles"][-1],
                        "health": h["health_pred"][-1],
                        "stage": config.STAGE_NAMES[h["stage_pred"][-1]],
                        "rul_pred": h["rul_pred"][-1],
                        "rul_true": h["rul_true"][-1],
                        "rul_actual": h["rul_actual"][-1],
                        "stage_true": config.STAGE_NAMES[h["stage_true"][-1]],
                        "top_sensor": config.SENSORS[int(np.argmax(attn))] if attn is not None else None,
                        "windows": len(h["cycles"]),
                        "life_rmse": float(np.sqrt(np.mean(error**2))),
                        "life_stage_acc": float(np.mean(np.asarray(h["stage_pred"]) == np.asarray(h["stage_true"]))),
                    }
                )
            engines.sort(key=lambda e: (e["rul_pred"], e["engine_id"]))
            counts = {name: sum(e["stage"] == name for e in engines) for name in config.STAGE_NAMES}
            label, description = SPLITS[split]
            self._fleet[split] = plain(
                {
                    "split": split,
                    "label": label,
                    "description": description,
                    "run_to_failure": split != "test",
                    "counts": counts,
                    "engines": engines,
                },
                digits=2,
            )
        return self._fleet[split]

    def _card(self, rows, cycle):
        """Predictor output for one engine at one cycle, as JSON-safe values."""
        result = self.predictor.predict(rows, cycle)
        cycles = rows["cycle"][rows["cycle"] <= result["cycle"]].to_numpy()[-config.WINDOW :]
        padded = config.WINDOW - len(cycles)
        attn = result.pop("attn")
        top = result.pop("top_sensors")
        result.update(
            {
                "padded_timesteps": padded,
                "window_cycles": np.concatenate([np.repeat(cycles[:1], padded), cycles]),
                "top_sensors": [{"sensor": s, "attention": w, "vs_uniform": w / UNIFORM} for s, w in top],
                "attention": None
                if attn is None
                else {"sensors": list(config.SENSORS), "matrix": attn, "by_sensor": attn.mean(axis=0)},
            }
        )
        return result, {"attn": attn, "top_sensors": top}

    def card(self, split, engine_id, cycle=None):
        """The output card for one engine at one cycle, with the attention over its 30-cycle window."""
        rows = self._rows(split, engine_id)
        cycle = self._cycle(rows, cycle)
        result, kept = self._card(rows.drop(columns="rul"), cycle)
        actual = int(rows.loc[rows["cycle"] == cycle, "rul"].iloc[0])
        text = format_card({**result, "top_sensors": kept["top_sensors"]}, actual)
        result.update(
            {
                "split": split,
                "rul_true": cap_rul(actual),
                "rul_actual": actual,
                "health_true": health_score(actual),
                "stage_true": config.STAGE_NAMES[int(health_stage(actual))],
                "text": text,
            }
        )
        return plain(result)

    def predict(self, readings, engine_id=0, cycle=None):
        """The card for raw readings sent by a client: a DataFrame with 'cycle' and the 14 sensors."""
        rows = readings.assign(engine_id=engine_id).sort_values("cycle").reset_index(drop=True)
        cycle = self._cycle(rows, cycle)
        result, kept = self._card(rows, cycle)
        result["text"] = format_card({**result, "top_sensors": kept["top_sensors"]})
        return plain(result)

    def simulate(self, split, engine_id, cycle, sensor, mode):
        """Break one sensor in the window ending at `cycle` and compare the prediction before and after.

        `sweep` repeats the same failure for each of the 14 sensors, so the frontend can
        set the change in RUL against each sensor's attention.
        """
        if sensor not in config.SENSORS:
            raise ValueError(f"unknown sensor {sensor!r}, expected one of {list(config.SENSORS)}")
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}, expected one of {list(MODES)}")
        rows = self._rows(split, engine_id)
        cycle = self._cycle(rows, cycle)
        x = window_from_rows(rows.drop(columns="rul"), self.predictor.scaler, cycle)
        broken_x = np.concatenate([corrupt({"X": x[None]}, s, mode)["X"] for s in config.SENSORS])
        clean = self._forward(x[None])
        broken = self._forward(broken_x)

        def one(out, i):
            return {
                "rul": out["rul"][i],
                "health": out["health"][i],
                "stage_name": config.STAGE_NAMES[int(out["stage"][i])],
                "stage_probs": out["stage_probs"][i],
            }

        j = config.SENSORS.index(sensor)
        has_attn = clean["attn"] is not None
        clean_attn = sensor_attention(clean["attn"])[0] if has_attn else None
        broken_attn = sensor_attention(broken["attn"]) if has_attn else None
        return plain(
            {
                "engine_id": engine_id,
                "split": split,
                "cycle": cycle,
                "sensor": sensor,
                "mode": mode,
                "clean": one(clean, 0),
                "broken": one(broken, j),
                "rul_change": broken["rul"][j] - clean["rul"][0],
                "health_change": broken["health"][j] - clean["health"][0],
                "series": {"clean": x[:, j], "broken": broken_x[j, :, j]},
                "attention": {"clean": clean_attn[j], "broken": broken_attn[j, j]} if has_attn else None,
                "sweep": [
                    {
                        "sensor": s,
                        "rul": broken["rul"][i],
                        "rul_change": broken["rul"][i] - clean["rul"][0],
                        "attention": clean_attn[i] if has_attn else None,
                        "attention_after": broken_attn[i, i] if has_attn else None,
                    }
                    for i, s in enumerate(config.SENSORS)
                ],
            }
        )

    def models(self):
        """Test and validation metrics for every finished run in runs_dir, in MODEL_ORDER."""
        if self._models is None:
            self._models = plain({"serving": self.info.get("run"), "runs": self._load_runs()})
        return self._models

    def _load_runs(self):
        from data.preprocess import load_split
        from models.train import load_checkpoint, make_predictions

        if not self.runs_dir or not os.path.isdir(self.runs_dir):
            return []
        try:
            val_batch = load_split("val", self.data_dir)
        except FileNotFoundError:
            val_batch = None

        runs = []
        for name in sorted(os.listdir(self.runs_dir)):
            run_dir = os.path.join(self.runs_dir, name)
            ckpt_path = os.path.join(run_dir, "best.pt")
            pred_path = os.path.join(run_dir, "predictions.csv")
            # Smoke runs on fake data are not results
            if name.endswith("_fake") or not (os.path.exists(ckpt_path) and os.path.exists(pred_path)):
                continue
            model, ckpt = load_checkpoint(ckpt_path)
            test_df = pd.read_csv(pred_path)
            run = {
                "run": name,
                "model_name": ckpt["model_name"],
                "epoch": ckpt.get("epoch"),
                "test": summarize(test_df),
                "test_points": {
                    "engine_id": test_df["engine_id"],
                    "rul_true": test_df["rul_true"],
                    "rul_pred": test_df["rul_pred"],
                    "stage_true": test_df["stage_true"],
                },
                "val": None,
                "val_errors_by_stage": None,
                "attention_by_stage": None,
                "history": None,
            }
            if val_batch is not None:
                val_df, val_attn = make_predictions(model, val_batch)
                run["val"] = summarize(val_df)
                run["val_errors_by_stage"] = errors_by_stage(val_df).to_dict(orient="index")
                if val_attn is not None:
                    run["attention_by_stage"] = attention_by_stage(val_df, val_attn).to_dict(orient="index")
            history_path = os.path.join(run_dir, "history.csv")
            if os.path.exists(history_path):
                history = pd.read_csv(history_path)
                run["history"] = {k: history[k] for k in ("epoch", "train_loss", "val_rul_rmse", "val_stage_acc")}
            runs.append(run)
        order = {name: i for i, name in enumerate(MODEL_ORDER)}
        return sorted(runs, key=lambda r: (order.get(r["model_name"], len(order)), r["run"]))
