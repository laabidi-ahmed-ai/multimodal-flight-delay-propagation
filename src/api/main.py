"""The API: the frozen production model for one flight, 2 hours before its departure.

    python -m src.api.bundle                (once: the folder with the models)
    python -m uvicorn src.api.main:app      (then open http://127.0.0.1:8000/docs)

    GET  /health            the service is up
    GET  /model             the model: training period, thresholds, test results, limits
    GET  /examples          the names of the ready-made requests
    GET  /examples/{name}   one of them, to send to /predict
    POST /predict           one flight -> delay, chance of 15+ min, risk, next flight, reasons, text
    POST /predict?llm=true  the same, the reasons of the text worded by an LLM (src/explain/llm.py)

A request that cannot be used gets a 422 answer saying which fact is wrong. The service reads the
bundle only. It calls the internet for llm=true and for nothing else.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api import bundle
from src.api.predictor import Predictor
from src.api.schemas import Prediction, PredictionRequest
from src.api.tables import RequestError


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once, before the first request: check the bundle and load the models. A missing or
    changed file stops the start-up."""
    folder = bundle.bundle_dir()
    app.state.predictor = Predictor(folder)
    app.state.examples = {path.stem: bundle.read_json(path)
                          for path in sorted((folder / "examples").glob("*.json"))}
    yield


app = FastAPI(title="AeroGuard: flight delay prediction", version="1.2.0", lifespan=lifespan,
              description="Departure delay of a US domestic flight and of its aircraft's next "
                          "flight, predicted 2 hours before departure.")


@app.exception_handler(RequestError)
def unusable_fact(_request: Request, error: RequestError) -> JSONResponse:
    """A fact refused by src/api/tables.py, in the same form as the checks of schemas.py."""
    return JSONResponse(status_code=422, content={"detail": [
        {"type": "value_error", "loc": ["body", *error.where], "msg": str(error)}]})


@app.exception_handler(RequestValidationError)
def wrong_request(_request: Request, error: RequestValidationError) -> JSONResponse:
    """The checks of schemas.py, without FastAPI's copy of the input (an image is long)."""
    return JSONResponse(status_code=422, content={"detail": [
        {key: problem[key] for key in ("type", "loc", "msg")} for problem in error.errors()]})


@app.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "model": request.app.state.predictor.card["name"]}


@app.get("/model")
def model(request: Request) -> dict:
    return request.app.state.predictor.card


@app.get("/examples")
def examples(request: Request) -> dict[str, str]:
    return {name: example["about"] for name, example in request.app.state.examples.items()}


@app.get("/examples/{name}")
def example(name: str, request: Request) -> PredictionRequest:
    if name not in request.app.state.examples:
        raise HTTPException(404, f"no example {name!r}: see GET /examples")
    return request.app.state.examples[name]["request"]


@app.post("/predict")
def predict(facts: PredictionRequest, request: Request, llm: Annotated[bool, Query(
        description="Let an LLM word the reasons of the text: the service sends them to Groq, "
                    "without the flight number and the predicted numbers, and needs a key "
                    "(GROQ_API_KEY). The numbers do not change.")] = False
        ) -> Prediction:
    return request.app.state.predictor.predict(facts, use_llm=llm)
