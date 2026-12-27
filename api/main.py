"""Routes. Run from the repo root:

    uvicorn api.main:app --reload       then open http://127.0.0.1:8000  (API docs at /docs)

Needs `python -m data.preprocess` and `python -m models.train --model attention --data real`
first. Without them the frontend still loads and every /api route answers 503 with the
command to run.

    GET  /api/status                                   model, sensors, thresholds, engine groups
    GET  /api/fleet?split=test                         every engine at its last cycle, most urgent first
    GET  /api/engines/{split}/{engine_id}              predictions over the engine's whole record
    GET  /api/engines/{split}/{engine_id}/card         the output card at one cycle (?cycle=150)
    POST /api/engines/{split}/{engine_id}/simulate     break one sensor, compare before and after
    POST /api/predict                                  the card for raw readings you send
    GET  /api/models                                   metrics for every finished training run
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import PredictRequest, SimulateRequest, Split
from api.service import EngineService, NotFound

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
NOT_READY = (
    "The model or the data is missing. From the repo root run `python -m data.preprocess`, "
    "then `python -m models.train --model attention --data real`, and restart the server."
)


def get_service(request: Request) -> EngineService:
    service = request.app.state.service
    if service is None:
        raise HTTPException(503, detail=f"{NOT_READY} ({request.app.state.load_error})")
    return service


router = APIRouter(prefix="/api")


@router.get("/status")
def status(service: EngineService = Depends(get_service)):
    return service.status()


@router.get("/fleet")
def fleet(split: Split = "test", service: EngineService = Depends(get_service)):
    return service.fleet(split)


@router.get("/engines/{split}/{engine_id}")
def engine(split: Split, engine_id: int, service: EngineService = Depends(get_service)):
    return service.history(split, engine_id)


@router.get("/engines/{split}/{engine_id}/card")
def card(
    split: Split,
    engine_id: int,
    cycle: Optional[int] = Query(default=None, ge=1, description="Defaults to the engine's last cycle"),
    service: EngineService = Depends(get_service),
):
    return service.card(split, engine_id, cycle)


@router.post("/engines/{split}/{engine_id}/simulate")
def simulate(split: Split, engine_id: int, body: SimulateRequest, service: EngineService = Depends(get_service)):
    return service.simulate(split, engine_id, body.cycle, body.sensor.value, body.mode)


@router.post("/predict")
def predict(body: PredictRequest, service: EngineService = Depends(get_service)):
    readings = pd.DataFrame([r.model_dump() for r in body.readings])
    return service.predict(readings, body.engine_id, body.cycle)


@router.get("/models")
def models(service: EngineService = Depends(get_service)):
    return service.models()


def create_app(service=None):
    """Pass a service to skip loading from disk (the tests do)."""

    @asynccontextmanager
    async def lifespan(app):
        if app.state.service is None:
            try:
                app.state.service = EngineService.load()
            except FileNotFoundError as e:
                app.state.load_error = str(e)
        yield

    app = FastAPI(title="Engine Health API", version="1.0.0", description=__doc__, lifespan=lifespan)
    app.state.service = service
    app.state.load_error = None

    @app.exception_handler(NotFound)
    def not_found(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(ValueError)
    def bad_value(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    app.include_router(router)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    return app


app = create_app()
