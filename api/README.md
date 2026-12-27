# API and demo frontend

A FastAPI service over the trained model, and a small web page that shows what it returns.
Both start with one command, locally or in a container. Nothing here changes the training or evaluation code.

## Run it

From the repo root:

```bash
pip install -r requirements.txt -r api/requirements.txt
uvicorn api.main:app --reload
```

Open http://127.0.0.1:8000. The interactive API docs are at http://127.0.0.1:8000/docs.

The FD001 files and the three trained models are in the repo, so a fresh clone runs
without downloading or training anything. To retrain:

```bash
python -m data.preprocess                              # rebuilds artifacts/data/
python -m models.train --model attention --data real   # the model the API serves
python -m models.train --model cnn --data real         # shown on the Model page
python -m models.train --model cnn_lstm --data real    # shown on the Model page
```

If the model or the data is missing, the page still loads and every `/api` route answers
503 with the command to run.

## Host it

The `Dockerfile` at the repo root builds the whole app. Any host that builds from a
Dockerfile works (Render, Railway, Fly.io, Cloud Run): point it at this repo and it will
listen on the `PORT` the host sets.

```bash
docker build -t engine-health .
docker run -p 8000:8000 engine-health
```

Without Docker, use these two commands as the build and start steps:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt -r api/requirements.txt
uvicorn api.main:app --host 0.0.0.0 --port $PORT
```

Health check path: `/api/status`. The first request to the Fleet and Model pages runs the
model over every engine, so it takes a second or two; after that the results are cached
in memory.

### What is bundled

`.gitignore` keeps data and model outputs out of git. These files are the exception, added
with `git add -f` because the server reads them at start-up:

```
data/raw/train_FD001.txt, test_FD001.txt, RUL_FD001.txt     the dataset
artifacts/data/scaler.json, val.npz                         the scaler and the held-out windows
artifacts/runs/{attention,cnn,cnn_lstm}_real/               best.pt, history.csv, predictions.csv
```

The dataset is NASA's C-MAPSS turbofan degradation set, subset FD001 (Saxena and Goebel,
NASA Prognostics Center of Excellence).

## The pages

| Page | What it shows |
|---|---|
| Fleet | Every engine at its last recorded cycle, most urgent first: stage, health, predicted and actual RUL. Filter by stage, sort by any column. The two run-to-failure groups are scored over each engine's whole life instead. |
| Engine | One engine cycle by cycle: the output card, health and RUL against the truth, the attention on each sensor (per cycle, inside the 30-cycle window, and over the engine's life), the raw sensor readings, and what happens to the prediction when a sensor is stuck, noisy or dead. |
| Model | The three trained models side by side, predicted against actual RUL on the test engines, validation RMSE per epoch, error by stage, and attention by stage. |

## Endpoints

| Route | Returns |
|---|---|
| `GET /api/status` | The served model, sensors, thresholds and engine groups |
| `GET /api/fleet?split=test` | One row per engine at its last cycle (`split` is `test`, `val` or `train`) |
| `GET /api/engines/{split}/{engine_id}` | Predictions, true labels, attention and raw readings at every cycle |
| `GET /api/engines/{split}/{engine_id}/card?cycle=150` | The output card at one cycle, with the 30 x 14 attention matrix |
| `POST /api/engines/{split}/{engine_id}/simulate` | Break one sensor (`{"sensor": "s11", "mode": "dead", "cycle": 150}`) and compare before and after |
| `POST /api/predict` | The card for raw readings you send (`{"readings": [{"cycle": 1, "s2": 642.1, ...}]}`) |
| `GET /api/models` | Test and validation metrics for every finished run in `artifacts/runs/` |

Unknown engines and cycles answer 404, invalid input answers 422, both with a message that says what was expected.

## Layout

```
api/main.py       routes, error handling, serves the frontend
api/service.py    everything the routes return, computed with models/ and evaluation/
api/schemas.py    request bodies
web/index.html    the page
web/app.js        the three views
web/charts.js     the SVG charts (no libraries, no build step)
web/styles.css    light and dark themes
tests/test_api.py API tests on an untrained model, no dataset needed
Dockerfile        the container a host builds
```

## Tests

```bash
python -m pytest tests/test_api.py -q
```
