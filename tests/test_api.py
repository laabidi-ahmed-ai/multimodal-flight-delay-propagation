"""Tests of the API (src/api/): one request -> the prediction of the production model.

Hand-made requests and a tiny fake bundle (a few trees and neurons, stand-ins for MiniLM, ResNet18
and Groq), so the CI runs them without data and without download. The tests marked data use the
real bundle: the 79 inputs computed by the service must equal Gold, the predictions the saved
validation ones, and the reasons and the texts of the examples must be the right ones.
"""
import base64
import copy
import io
import json
import shutil
import socket
import struct
import zlib
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import requests
import torch
from fastapi.testclient import TestClient
from PIL import Image

from src.api import bundle, check_examples, examples, main, predictor, tables
from src.api.features import model_inputs
from src.api.schemas import PredictionRequest
from src.api.tables import Reference, silver_tables
from src.explain import briefing, llm, reasons
from src.ingest.utils import load_config
from src.models import boosting, data, embed, fusion, production, rotation
from src.models.tabular import TabularPrep
from src.transform.silver_io import connect

CFG = load_config()
# A renamed airport has two codes (DJT, PBI); XWA has no weather station
AIRPORTS = pd.DataFrame(
    [(10397, "ATL", "ATL", "KATL", True), (12478, "JFK", "JFK", "KJFK", True),
     (10721, "BOS", "BOS", "KBOS", False), (13303, "MIA", "MIA", "KMIA", False),
     (14027, "DJT,PBI", "PBI", "KDJT", False), (16869, "XWA", None, None, False)],
    columns=["airport_id", "codes", "station", "icao", "is_hub"])
AIRPORTS["tz"] = "America/New_York"
AIRPORTS["code_latest"] = AIRPORTS["codes"].str[:3]
AIRPORTS["airportsdata_code"] = AIRPORTS["codes"].str[-3:]
REFERENCE = Reference(rules={key: CFG[key] for key in bundle.RULE_KEYS}, airports=AIRPORTS,
                      routine_minute={"ATL": 52, "JFK": 51, "BOS": 54, "MIA": 53, "PBI": 53})


# ---- a hand-made request: ATL-MIA, 14:30 local = 19:30 UTC, so T_pred = 17:30 UTC ----------------

def png(size=384, value=0, mode="L") -> str:
    """A radar image: no echo except a square of `value` around the airport."""
    pixels = np.zeros((size, size), dtype=np.uint8)
    pixels[size // 2 - 30:size // 2 + 30, size // 2 - 30:size // 2 + 30] = value
    buffer = io.BytesIO()
    Image.fromarray(pixels).convert(mode).save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def leg(origin, destination, time, minutes, departure=None, arrival=None) -> dict:
    return {"origin": origin, "destination": destination, "date": "2026-02-10", "time": time,
            "duration_min": minutes, "departure_delay_min": departure, "arrival_delay_min": arrival}


def metar(icao, clock, wind=10) -> dict:
    return {"time_utc": f"2026-02-10T{clock}Z",
            "text": f"{icao} 10{clock.replace(':', '')}Z 270{wind}KT 10SM BKN040 10/02 A3002"}


def taf(issued, wind=12, kind="routine", temporary=False) -> dict:
    groups = [{"type": "initial", "start_utc": "2026-02-10T12:00Z", "text": "27008KT P6SM SKC"},
              {"type": "from", "start_utc": "2026-02-10T18:00Z",
               "text": f"FM101800 280{wind}KT P6SM BKN030"}]
    if temporary:
        groups.append({"type": "tempo", "start_utc": "2026-02-10T20:00Z",
                       "end_utc": "2026-02-10T23:00Z", "text": "TEMPO 1020/1023 2SM TSRA BKN015CB"})
    return {"issued_utc": f"2026-02-10T{issued}Z", "kind": kind, "groups": groups}


def radar(hour, published=None, value=120) -> dict:
    return {"hour_utc": f"2026-02-10T{hour:02d}:00Z", "png_base64": png(value=value + hour),
            "published_utc": f"2026-02-10T{published or f'{hour - 1}:59'}Z"}


def base_request() -> dict:
    return {
        "flight": {"airline": "DL", "number": 1234, "origin": "ATL", "destination": "MIA",
                   "date": "2026-02-10", "time": "14:30", "duration_min": 110,
                   "distance_miles": 594},
        # BOS-JFK landed; JFK-ATL left at 15:55 UTC (15:30 + 25 min) and is due at 17:50 UTC
        "earlier_flights": [leg("BOS", "JFK", "07:00", 75, -3, -10),
                            leg("JFK", "ATL", "10:30", 140, 25)],
        "airport_state": {"origin_departures_same_hour": 40, "origin_departures_3_hours": 110,
                          "destination_arrivals_same_hour": 20, "origin_departures_last_2h": 80,
                          "origin_late_last_2h": 20},
        "origin_weather": {"metar": [metar("KATL", "15:52"), metar("KATL", "16:52")],
                           "taf": [taf("11:20")], "radar": [radar(h) for h in (15, 16, 17)]},
        "destination_weather": {"metar": [metar("KMIA", "16:53", wind=15)],
                                "taf": [taf("11:25", temporary=True)],
                                "radar": [radar(h) for h in (15, 16, 17)]}}


def silver(request: dict) -> tables.SilverTables:
    return silver_tables(connect(), PredictionRequest.model_validate(request), REFERENCE)


def prepare(request: dict):
    """(Silver tables, model inputs) of a request, without any model."""
    found, state = silver(request), PredictionRequest.model_validate(request).airport_state
    return found, model_inputs(connect(), found, REFERENCE, state)


@lru_cache
def base_inputs():
    return prepare(base_request())[1]


def assert_same_inputs(a, b) -> None:
    columns = [c for c in a.row if c.startswith(("x_", "ts_"))]
    pd.testing.assert_frame_equal(a.row[columns], b.row[columns])
    names = ["id_flight_key", "leg_flight_key"]              # labels, never read by the models
    pd.testing.assert_frame_equal(a.legs.drop(columns=names), b.legs.drop(columns=names))
    assert a.texts == b.texts and a.images.keys() == b.images.keys()
    assert all((a.images[slot] == b.images[slot]).all() for slot in a.images)


# ---- a tiny fake bundle --------------------------------------------------------------------------

class FakeMiniLM:
    """One fixed random vector per sentence."""
    def encode(self, texts):
        return np.stack([np.random.default_rng(zlib.crc32(text.encode())).normal(
            size=embed.TEXT_DIM) for text in texts])


def fake_resnet(images: torch.Tensor) -> torch.Tensor:
    """The mean of each frame, then zeros."""
    return torch.nn.functional.pad(images.mean(dim=(2, 3)), (0, 509))


def write_fake_models(folder: Path) -> None:
    """Models of the real kinds, fitted on 60 noisy copies of the hand-made flight."""
    rng, features = np.random.default_rng(0), list(data.FEATURES)
    inputs = base_inputs()
    rows = pd.concat([inputs.table] * 60, ignore_index=True)
    numbers = [c for c in features if c not in data.CATEGORICAL]
    rows[numbers] += rng.normal(size=(60, len(numbers))).astype("float32")
    (folder / "xgboost").mkdir()
    for name, task in boosting.TASKS.items():
        model = boosting.fit(rows[features], rng.integers(0, 2, 60), task,
                             {**boosting.BASE_PARAMS, "max_depth": 2}, n_rounds=3)
        model.save_model(folder / "xgboost" / f"{name}.ubj")
    bundle.write_json(folder / "xgboost" / "inputs.json", {
        "categories": data.fit_categories(rows),
        "features_per_model": dict.fromkeys(boosting.TASKS, features)})
    tabular, sequence = TabularPrep.fit(rows, features), rotation.SequencePrep.fit(inputs.legs)
    settings = {"arch": "cross_attention", "modalities": fusion.MODALITIES, "no_destination": False,
                "params": {**fusion.DEFAULTS, "token_dim": 8, "tabular_hidden": [8], "hidden": [8],
                           "heads": 2, "layers": 1},
                "constants": {"median_delay_min": 0, "late_rate": 0.2, "next_median_delay_min": 0}}
    bundle.write_json(folder / "fusion" / "settings.json", settings)
    bundle.write_json(folder / "fusion" / "inputs.json", {
        "prep": tabular.to_dict(), "sequence": {"prep": sequence.to_dict()}})
    torch.manual_seed(0)
    torch.save(predictor.fusion_net(settings, tabular, sequence).state_dict(),
               folder / "fusion" / "model.pt")


@pytest.fixture(scope="module")
def fake_bundle(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("bundle")
    write_fake_models(folder)
    AIRPORTS.to_parquet(folder / "airports.parquet")
    for name, content in {
            "rules": REFERENCE.rules, "routine_minutes": REFERENCE.routine_minute,
            "radar_scale": {"mean_dbz": -28.0, "std_dbz": 14.0},
            "model": {"name": "tiny", "weights": {"xgboost": 0.5, "fusion": 0.5},
                      "thresholds": {"watch": 0.15, "alert": 0.30}, "limits": ["a test model"]},
            "examples/storm": {"about": "A hand-made flight.", "request": base_request()}}.items():
        bundle.write_json(folder / f"{name}.json", content)
    bundle.write_manifest(folder, bundle.files_of(folder))
    return folder


def start(folder: Path) -> TestClient:
    """The API started on a bundle, with the stand-ins for the two encoders."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(bundle.FOLDER_VARIABLE, str(folder))
        patch.setattr(predictor, "load_text_encoder", lambda folder: FakeMiniLM())
        patch.setattr(predictor, "load_radar_encoder", lambda folder: fake_resnet)
        return TestClient(main.app).__enter__()          # runs the start-up: the models are loaded


@pytest.fixture(scope="module")
def client(fake_bundle):
    started = start(fake_bundle)
    yield started
    started.__exit__(None, None, None)


# ---- the endpoints -------------------------------------------------------------------------------

def test_api_predict(client):
    response = client.post("/predict", json=base_request())
    assert response.status_code == 200
    answer = response.json()
    assert answer["flight"] == "DL 1234 ATL → MIA"
    assert (answer["departure_utc"], answer["t_pred_utc"]) == ("2026-02-10T19:30:00Z",
                                                               "2026-02-10T17:30:00Z")
    assert 0 <= answer["chance_late_15_min"] <= 1 and answer["risk"] in ("low", "watch", "alert")
    assert isinstance(answer["expected_delay_min"], float)
    assert isinstance(answer["next_flight_delay_min"], float)
    assert answer["missing"] == [] and answer["ignored"] == []
    assert answer["facts"]["previous leg of the aircraft"] == "in the air, left +25 min vs schedule"
    assert answer["facts"]["planned ground time (buffer)"] == "100 min"
    assert "thunderstorm with rain" in answer["facts"]["destination TAF"]


def test_the_other_endpoints(client):
    assert client.get("/health").json() == {"status": "ok", "model": "tiny"}
    assert client.get("/model").json()["thresholds"] == {"watch": 0.15, "alert": 0.30}
    assert client.get("/examples").json() == {"storm": "A hand-made flight."}
    assert client.get("/examples/unknown").status_code == 404
    ready = client.get("/examples/storm").json()                     # can be sent as it is
    assert client.post("/predict", json=ready).json()["flight"] == "DL 1234 ATL → MIA"


def test_the_risk_follows_the_thresholds(client, monkeypatch):
    """The three models have other numbers here: those of the average must be served."""
    service = main.app.state.predictor
    ready = service.prepare(PredictionRequest.model_validate(base_request()))
    monkeypatch.setattr(service, "prepare", lambda request: ready)
    for chance, risk in ((0.149, "low"), (0.15, "watch"), (0.299, "watch"), (0.30, "alert")):
        monkeypatch.setattr(service, "scores", lambda inputs, chance=chance: {
            "xgboost": np.array([50.0, 0.99, 60.0]), "fusion": np.array([-9.0, 0.01, -8.0]),
            "average": np.array([4.0, chance, 2.0])})
        answer = client.post("/predict", json=base_request()).json()
        assert (answer["chance_late_15_min"], answer["risk"]) == (chance, risk)
        assert (answer["expected_delay_min"], answer["next_flight_delay_min"]) == (4.0, 2.0)


def assert_explains_xgboost(explained: dict) -> None:
    """The base and the contributions give the chance of XGBoost, up to their rounding."""
    total = explained["base_log_odds"] + sum(r["contribution"] for r in explained["reasons"])
    assert 1 / (1 + np.exp(-total)) == pytest.approx(explained["chance_xgboost"], abs=0.002)
    assert explained["reasons"] and all(reason["facts"] for reason in explained["reasons"])
    assert all((reason["effect"] == "raises") == (reason["contribution"] > 0)
               for reason in explained["reasons"])


def test_the_answer_gives_the_reasons_of_xgboost(client):
    service = main.app.state.predictor
    explained = client.post("/predict", json=base_request()).json()["explanation"]
    assert_explains_xgboost(explained)
    scores = service.scores(base_inputs())
    assert explained["chance_xgboost"] == pytest.approx(scores["xgboost"][1], abs=1e-4)
    assert explained["chance_fusion"] == pytest.approx(scores["fusion"][1], abs=1e-4)


def facts_given_twice(answer: dict) -> dict[str, tuple[str, str]]:
    """{label: (value in the reasons, value in the facts block)} of the facts in both."""
    return {label: (value, answer["facts"][label])
            for reason in answer["explanation"]["reasons"]
            for label, value in reason["facts"].items() if label in answer["facts"]}


def test_a_fact_has_one_value_in_the_whole_answer(client, monkeypatch):
    """1 late departure of 40 is 2.5 %: read from two number types, it was 2 % and 3 %."""
    # every input raises the chance, so every fact is given as a reason
    monkeypatch.setattr(reasons, "contributions", lambda _model, rows: pd.DataFrame(
        [dict.fromkeys(rows.columns, 1.0) | {reasons.BASE: 0.0}]))
    monkeypatch.setattr(reasons, "MAX_FACTS", 100)
    monkeypatch.setattr(reasons, "MIN_FACT_WEIGHT", 0)
    request = base_request()
    request["airport_state"] |= {"origin_departures_last_2h": 40, "origin_late_last_2h": 1}
    twice = facts_given_twice(client.post("/predict", json=request).json())
    assert len(twice) == 12                                     # all the facts the demo shows
    assert all(reason == block for reason, block in twice.values())
    assert "of 40 departures" in twice["origin: departures already known 15+ min late"][0]


def test_the_answer_warns_when_the_two_models_are_far_apart(client, monkeypatch):
    service = main.app.state.predictor
    for chance, warned in ((0.45, False), (0.60, True)):
        monkeypatch.setattr(service, "scores", lambda inputs, chance=chance: {
            "xgboost": np.array([4.0, 0.30, 2.0]), "fusion": np.array([4.0, chance, 2.0]),
            "average": np.array([4.0, (0.30 + chance) / 2, 2.0])})
        explained = client.post("/predict", json=base_request()).json()["explanation"]
        assert (explained["chance_xgboost"], explained["chance_fusion"]) == (0.30, chance)
        assert (explained["warning"] is not None) == warned
        assert explained["text"].endswith(briefing.DISAGREE) == warned


# ---- the written explanation ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def ready(client):
    """What the service prepares for the hand-made request: the slow part of a prediction."""
    return main.app.state.predictor.prepare(PredictionRequest.model_validate(base_request()))


@pytest.fixture
def explain(client, ready, monkeypatch):
    """explain(address, *numbers of the three models) -> the answer, without preparing the request
    again."""
    service = main.app.state.predictor
    monkeypatch.setattr(service, "prepare", lambda request: ready)

    def ask(address: str = "/predict", minutes=20.0, chance=0.4, next_minutes=2.0) -> dict:
        average = np.array([minutes, chance, next_minutes])
        # other numbers for the two models: a text made from one of them would be wrong
        apart = np.array([30.0, 0.07, 50.0])
        monkeypatch.setattr(service, "scores", lambda inputs: {
            "xgboost": average + apart, "fusion": average - apart, "average": average})
        return client.post(address, json=base_request()).json()
    return ask


@pytest.fixture
def groq(monkeypatch) -> list[dict]:
    """A stand-in for Groq, which words the reasons it receives almost as we do. Returns the
    calls."""
    calls = []

    def post(_address, **call):
        calls.append(call)
        sheet = json.loads(call["json"]["messages"][-1]["content"])
        sentences = {name: text.replace("The main", "Then the main")
                     for name, text in briefing.template(sheet, "watch").items()}
        answer = requests.Response()
        answer.status_code = 200
        answer._content = json.dumps({"choices": [{"message": {
            "content": json.dumps(sentences)}}]}).encode()
        return answer

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setenv(llm.KEY_VARIABLE, "gsk_secret")
    return calls


OUR_FIRST = ("Seen 2 hours before departure, DL 1234 from ATL to MIA has a 40 % chance of leaving "
             "15 or more minutes late, with a typical delay of 20 min. ")
OUR_LAST = (" If its aircraft leaves MIA again within 4 hours, that next flight is expected to "
            "leave about 2 min late.")


def test_the_text_is_ours_and_nothing_is_sent_without_llm(explain, groq):
    for address in ("/predict", "/predict?llm=false"):
        explained = explain(address)["explanation"]
        assert explained["text"].startswith(OUR_FIRST + "The main reason")
        assert explained["text"].endswith(OUR_LAST)
        assert (explained["written_by"], explained["note"]) == ("template", None)
    assert groq == []


def test_the_llm_changes_the_words_and_nothing_else(explain, groq):
    ours, theirs = explain("/predict"), explain("/predict?llm=true")
    assert len(groq) == 1
    explained = theirs["explanation"]
    assert (explained["written_by"], explained["note"]) == ("openai/gpt-oss-120b", None)
    # the prediction and the next flight are ours, and Groq never sees them
    assert explained["text"].startswith(OUR_FIRST + "Then the main reason")
    assert explained["text"].endswith(OUR_LAST)
    sent = json.loads(groq[0]["json"]["messages"][-1]["content"])
    assert list(sent) == ["reason 1", "reason 2"] and "1234" not in json.dumps(groq[0]["json"])
    for field in ("text", "written_by"):
        del ours["explanation"][field], explained[field]
    assert ours == theirs


def test_without_a_key_the_answer_says_that_the_llm_was_not_used(explain):
    explained = explain("/predict?llm=true")["explanation"]
    assert explained["written_by"] == "template" and "GROQ_API_KEY is empty" in explained["note"]


def test_an_error_of_the_llm_part_never_breaks_a_prediction(explain, groq, monkeypatch):
    """Even a mistake in our own code there: the text is optional, the prediction is not."""
    monkeypatch.setattr(llm, "question", lambda sheet, model: {}["a private detail"])
    ours, theirs = explain("/predict"), explain("/predict?llm=true")
    assert theirs["explanation"].pop("note") == "The LLM was not used: unexpected KeyError."
    assert ours["explanation"].pop("note") is None and theirs == ours and groq == []


def test_a_slow_llm_does_not_block_the_other_predictions(explain, monkeypatch):
    seen = []

    def write(sheet, risk):
        # another request is answered while this one waits for its text
        seen.extend([main.app.state.predictor.lock.locked(), explain()["risk"]])
        return briefing.template(sheet, risk), "a slow model", None

    monkeypatch.setattr(llm, "write", write)
    assert explain("/predict?llm=true")["explanation"]["written_by"] == "a slow model"
    assert seen == [False, "alert"]


def test_the_text_and_the_answer_show_the_same_numbers(explain):
    """The text is made from the rounded numbers: 15.46 is 15.5 in the answer, so 16 in the text."""
    answer = explain(minutes=15.46, next_minutes=-0.04)
    assert (answer["expected_delay_min"], answer["next_flight_delay_min"]) == (15.5, 0.0)
    text = answer["explanation"]["text"]
    assert ", with a typical delay of 16 min. " in text
    assert text.endswith("that next flight is expected to leave on time.")


@pytest.mark.parametrize(("chance", "shown", "words"), [
    (0.99999, 0.9999, "an over 99.9 % chance"), (0.00001, 0.0001, "an under 0.1 % chance")])
def test_a_chance_is_never_certain(client, ready, monkeypatch, chance, shown, words):
    """Rounded to 4 decimals, these are 1 and 0. The three chances of the answer follow the rule."""
    service = main.app.state.predictor
    monkeypatch.setattr(service, "prepare", lambda request: ready)
    monkeypatch.setattr(service, "scores", lambda inputs: dict.fromkeys(
        ("xgboost", "fusion", "average"), np.array([20.0, chance, 2.0])))
    answer = client.post("/predict", json=base_request()).json()
    explained = answer["explanation"]
    assert answer["chance_late_15_min"] == shown and words in explained["text"]
    assert explained["chance_xgboost"] == explained["chance_fusion"] == shown


def test_every_source_reaches_the_network(client):
    """Without any one text, image or earlier flight, the network gives another answer."""
    def without(sources: dict, slot: str) -> dict:
        return {name: value for name, value in sources.items() if name != slot}

    inputs, network = base_inputs(), main.app.state.predictor.fusion
    assert list(inputs.texts) == ["o_metar", "o_taf", "d_metar", "d_taf"]
    assert list(inputs.images) == ["o_radar", "d_radar"]
    cases = [inputs, replace(inputs, legs=inputs.legs[:0]),
             *[replace(inputs, texts=without(inputs.texts, slot)) for slot in inputs.texts],
             *[replace(inputs, images=without(inputs.images, slot)) for slot in inputs.images]]
    assert len({tuple(network.scores(inputs.table, case)) for case in cases}) == 8


# ---- requests that cannot be used ----------------------------------------------------------------

def giant_png() -> str:
    """A few bytes that announce an image of 30,000 x 30,000 pixels."""
    def chunk(name: bytes, content: bytes) -> bytes:
        return (struct.pack(">I", len(content)) + name + content
                + struct.pack(">I", zlib.crc32(name + content)))

    size = struct.pack(">IIBBBBB", 30_000, 30_000, 8, 0, 0, 0, 0)
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", size) + chunk(
        b"IDAT", zlib.compress(b"")) + chunk(b"IEND", b"")).decode()


def changed(path: str, value) -> dict:
    """The hand-made request with one value replaced, e.g. changed('flight.origin', 'MIA')."""
    request = base_request()
    *parents, last = [int(p) if p.isdigit() else p for p in path.split(".")]
    place = request
    for parent in parents:
        place = place[parent]
    place[last] = value
    return request


WRONG_FACTS = [
    ("flight.origin", "BOS", "not a departure hub"),
    ("flight.origin", "ZZZ", "unknown airport ZZZ"),
    ("flight.destination", "LHR", "unknown airport LHR"),
    ("flight.destination", "ATL", "same airport"),
    ("flight.time", "25:10", "invalid clock time"),
    ("flight.time", "2:30", "pattern"),
    ("flight.duration_min", 0, "greater than 0"),
    ("flight.distance_miles", float("nan"), "finite"),
    ("flight.tail_number", "N1", "not permitted"),
    ("earlier_flights.0.origin", "LHR", "unknown airport LHR"),
    ("earlier_flights.0.departure_delay_min", None, "without departure_delay_min"),
    ("airport_state.origin_late_last_2h", 81, "above origin_departures_last_2h"),
    ("airport_state.origin_departures_3_hours", 39, "below origin_departures_same_hour"),
    ("earlier_flights.0.arrival_delay_min", -1_441, "greater than or equal to -1440"),
    ("earlier_flights.1.departure_delay_min", 10_081, "less than or equal to 10080"),
    ("airport_state.origin_departures_3_hours", 1_001, "less than or equal to 1000"),
    ("flight.date", "1700-01-01", "greater than or equal to 2023-12-01"),
    ("earlier_flights.0.date", "2300-01-01", "less than or equal to 2099-12-31"),
    ("origin_weather.metar.0.time_utc", "1600-01-01T00:00Z", "greater than or equal to 2023-12-01"),
    ("destination_weather.taf.0.issued_utc", "9999-12-31T00:00Z", "less than 2100-01-01"),
    ("destination_weather.taf.0.groups.0.start_utc", "1600-01-01T00:00Z", "2023-12-01"),
    ("origin_weather.radar.0.published_utc", "0001-01-01T00:00Z", "2023-12-01"),
    ("origin_weather.metar.0.time_utc", "2026-02-10T15:52", "timezone"),
    ("destination_weather.taf.0.groups.2.end_utc", None, "needs end_utc"),
    ("origin_weather.radar.0.hour_utc", "2026-02-10T15:05Z", "whole hour"),
    ("origin_weather.radar.0.hour_utc", "2026-02-10T16:00Z", "two images"),
    ("origin_weather.radar.0.png_base64", png(size=128), "384 x 384"),
    ("origin_weather.radar.0.png_base64", png(mode="RGB"), "mode RGB"),
    ("origin_weather.radar.0.png_base64", png()[:200], "not a readable PNG"),
    ("origin_weather.radar.0.png_base64", "not base64!", "base64"),
    ("origin_weather.radar.0.png_base64", giant_png(), "not a readable PNG"),
]


@pytest.mark.parametrize(("path", "value", "message"), WRONG_FACTS,
                         ids=[f"{path} {message}" for path, _, message in WRONG_FACTS])
def test_a_wrong_fact_gets_a_clear_422(client, path, value, message):
    response = client.post("/predict", content=json.dumps(changed(path, value)),
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    problem = response.json()["detail"][0]
    assert message in problem["msg"]
    assert problem["loc"][:2] == ["body", path.split(".")[0]]         # it says where
    assert "input" not in problem                                     # and does not send it back


@pytest.mark.parametrize(("date", "time", "issue"), [("2026-03-08", "02:30", "dst_nonexistent"),
                                                     ("2026-11-01", "01:30", "dst_ambiguous")])
def test_an_hour_of_a_clock_change_is_never_guessed(client, date, time, issue):
    request = changed("flight.date", date)
    request["flight"]["time"] = time
    response = client.post("/predict", json=request)
    assert response.status_code == 422 and issue in response.json()["detail"][0]["msg"]
    assert response.json()["detail"][0]["loc"] == ["body", "flight", "time"]


def test_a_request_sent_before_t_pred_is_refused(client, monkeypatch):
    """Earlier, a flight of the aircraft that is not due yet would be read as late."""
    monkeypatch.setattr(tables, "utc_now", lambda: pd.Timestamp("2026-02-10T17:29Z"))
    response = client.post("/predict", json=base_request())
    assert response.status_code == 422
    assert "can be predicted from 2026-02-10 17:30 UTC" in response.json()["detail"][0]["msg"]
    monkeypatch.setattr(tables, "utc_now", lambda: pd.Timestamp("2026-02-10T17:30Z"))
    assert silver(base_request()).t_pred == pd.Timestamp("2026-02-10T17:30Z")


def test_an_earlier_flight_given_twice_is_refused(client):
    request = base_request()
    request["earlier_flights"].append(leg("JFK", "ATL", "10:30", 140, 25))
    problem = client.post("/predict", json=request).json()["detail"][0]
    assert problem["loc"] == ["body", "earlier_flights", 2] and "given twice" in problem["msg"]


def test_a_report_must_carry_its_own_station_and_time(client):
    # the report of 20:51, after T_pred, under the time of an earlier one
    request = changed("origin_weather.metar.1.text", "KATL 102051Z 27010KT 1SM +TSRA BKN008CB")
    problem = client.post("/predict", json=request).json()["detail"][0]
    assert problem["loc"] == ["body", "origin_weather", "metar", 1, "time_utc"]
    assert "the report says 102051Z" in problem["msg"]
    # the weather of the two airports swapped
    request = base_request()
    request["origin_weather"], request["destination_weather"] = (request["destination_weather"],
                                                                 request["origin_weather"])
    problem = client.post("/predict", json=request).json()["detail"][0]
    assert "a report of KMIA, the origin is KATL" in problem["msg"]
    # a renamed airport reports under both codes; some real texts have neither code nor time
    for text in ("KPBI 101653Z 27010KT 10SM", "KDJT 101653Z 27010KT 10SM", "27010KT 10SM"):
        request = changed("flight.destination", "PBI")
        request["destination_weather"]["metar"][0]["text"] = text
        assert silver(request).metar["metar"].tolist()[-1] == text


# ---- only what was known at T_pred ---------------------------------------------------------------

def test_nothing_later_than_t_pred_changes_an_input():
    known = base_request()
    known["origin_weather"]["radar"] = [radar(15), radar(16)]
    known["earlier_flights"][1]["departure_delay_min"] = None         # due at 15:30, has not left
    later = copy.deepcopy(known)
    later["origin_weather"]["metar"].append(metar("KATL", "17:21", wind=45))   # limit 17:20
    later["origin_weather"]["taf"].append(taf("17:26", wind=45))                # limit 17:25
    later["origin_weather"]["radar"].append(radar(17, published="17:31"))       # limit 17:30
    later["earlier_flights"][1] |= {"departure_delay_min": 150, "arrival_delay_min": 160}
    later["earlier_flights"] += [leg("MIA", "ATL", "18:00", 110, 200),          # after this flight
                                 leg("ATL", "MIA", "14:30", 110)]                # this flight
    (a, inputs_a), (b, inputs_b) = prepare(known), prepare(later)
    assert_same_inputs(inputs_a, inputs_b)
    assert a.ignored == []
    assert [line.split(" ")[0:2] for line in b.ignored] == [
        ["departure", "delay"], ["arrival", "delay"], ["earlier", "flight"], ["earlier", "flight"],
        ["origin", "METAR"], ["origin", "TAF"], ["origin", "radar"]]


def test_a_source_known_exactly_at_the_limit_is_used():
    request = base_request()
    request["origin_weather"]["metar"].append(metar("KATL", "17:20", wind=33))
    request["origin_weather"]["taf"].append(taf("17:25", wind=34))
    request["origin_weather"]["radar"][2]["published_utc"] = "2026-02-10T17:30Z"
    found, inputs = prepare(request)
    row = inputs.row.iloc[0]
    assert found.ignored == []
    assert (row["x_o_metar_wind_kt"], row["x_o_taf_wind_kt"], row["x_o_radar_n_frames"]) == (33, 34,
                                                                                             3)


def test_a_flight_that_was_due_and_has_not_left_is_late_on_the_ground():
    """The caller has no delay yet; BTS shows one after the fact: both must give the same inputs."""
    waiting = changed("earlier_flights.1.departure_delay_min", None)
    after_the_fact = changed("earlier_flights.1.departure_delay_min", 185)
    (_, a), (_, b) = prepare(waiting), prepare(after_the_fact)
    row = a.row.iloc[0]
    assert row["x_prev_status"] == "late, still on the ground"
    assert row["x_prev_known_min_delay"] == row["x_chain_max_known_delay"] == 120
    assert pd.isna(row["x_prev_dep_delay"]) and a.legs["dep_delay"].tolist()[0] == -3
    assert_same_inputs(a, b)


@pytest.mark.parametrize(("time", "delays", "status"), [
    ("10:30", (-10, -40), "arrived"),                    # due at 17:50 UTC, landed at 17:10
    ("12:40", (None, None), "not due yet"),              # due to leave at 17:40 UTC
    ("05:00", (0, 0), "broken link")])                   # landed at 12:20 UTC: more than 4 h ago
def test_the_status_of_the_previous_flight(time, delays, status):
    request = base_request()
    request["earlier_flights"] = [leg("JFK", "ATL", time, 60 if time > "12" else 140, *delays)]
    assert prepare(request)[1].row["x_prev_status"].iloc[0] == status


@pytest.mark.parametrize(("date", "time"), [("2025-11-02", "01:30"), ("2026-03-08", "02:30")])
def test_an_earlier_flight_in_the_hour_of_a_clock_change_is_left_out(date, time):
    """Its UTC time cannot be known. Gold leaves it out of the aircraft's chain too."""
    request = {**base_request(), "origin_weather": {}, "destination_weather": {}}
    request["flight"]["date"] = date
    request["earlier_flights"] = [leg("JFK", "ATL", "10:30", 140, 25) | {"date": date}]
    without = prepare(request)[1]
    request["earlier_flights"].insert(0, leg("BOS", "JFK", time, 75, 0, 0) | {"date": date})
    found, inputs = prepare(request)
    assert found.ignored == [f"earlier flight BOS-JFK ({date} {time} local): this hour is repeated "
                             "or missing that night (clock change)"]
    assert_same_inputs(inputs, without)


def test_without_earlier_flights(client):
    answer = client.post("/predict", json=changed("earlier_flights", [])).json()
    assert answer["missing"] == ["earlier flights of the aircraft: none given"]


def test_earlier_flights_that_are_all_left_out_are_missing_too(client):
    """The flight sent leaves after this one: the models have no earlier flight."""
    request = changed("earlier_flights", [leg("MIA", "ATL", "18:00", 110)])
    answer = client.post("/predict", json=request).json()
    assert answer["missing"] == [
        "earlier flights of the aircraft: none of those given could be used"]
    assert len(answer["ignored"]) == 1 and "scheduled after this flight" in answer["ignored"][0]


# ---- missing sources and details of the weather --------------------------------------------------

def test_missing_weather_is_what_gold_writes_for_a_missing_source(client):
    request = base_request()
    del request["origin_weather"], request["destination_weather"]
    _, inputs = prepare(request)
    row = inputs.table.iloc[0]
    columns = [c for c in data.FEATURES if fusion.block_of(c)]
    assert len(columns) == 60
    for column in columns:
        want = fusion.missing_value(column)
        assert row[column] == want or (pd.isna(row[column]) and pd.isna(want)), column
    assert inputs.texts == {} and inputs.images == {}
    answer = client.post("/predict", json=request)
    assert answer.status_code == 200 and len(answer.json()["missing"]) == 6


def test_a_side_with_two_radar_images_gives_numbers_but_no_picture():
    request = base_request()
    del request["origin_weather"]["radar"][0]
    _, inputs = prepare(request)
    row = inputs.row.iloc[0]
    assert row["x_o_radar_n_frames"] == 2 and pd.notna(row["x_o_radar_share_ge20"])
    assert list(inputs.images) == ["d_radar"]


def test_a_special_report_is_judged_by_the_saved_minute():
    """A single report always looks usual when the usual minute is computed from the request."""
    for clock, special in (("16:52", False), ("17:05", True)):
        request = base_request()
        request["origin_weather"]["metar"] = [metar("KATL", clock)]
        reports = silver(request).metar.set_index("station")
        assert bool(reports.at["ATL", "is_special"]) == special


def test_of_two_forecasts_of_the_same_minute_the_last_counts():
    request = base_request()
    request["origin_weather"]["taf"] = [taf("16:00", wind=20, kind="amendment"),
                                        taf("16:00", wind=30, kind="amendment")]
    found = silver(request)
    assert found.products.set_index("station").at["ATL", "kind"] == "amendment"
    groups = found.groups[found.groups["station"].eq("ATL")]
    assert groups["wind_kt"].tolist() == [8, 30]            # the two groups of the last one only


@pytest.mark.parametrize("text", ["///// NOT A REPORT", "NIL"])
def test_an_unreadable_report_is_passed_over_and_said(client, text):
    request = base_request()
    request["origin_weather"]["metar"].append(
        {"time_utc": "2026-02-10T17:10Z", "text": f"KATL 101710Z {text}"})
    answer = client.post("/predict", json=request).json()
    assert answer["ignored"] == ["origin METAR: a report could not be read"]
    assert answer["missing"] == []                           # the report of 16:52 is used


@pytest.mark.parametrize("text", ["NIL", "FM101800 28045KT 1/00SM"])     # empty; divides by zero
def test_an_unreadable_forecast_is_passed_over_and_said(text):
    request = base_request()
    newer = taf("16:00", wind=45)
    newer["groups"][1]["text"] = text
    request["origin_weather"]["taf"].append(newer)
    found, inputs = prepare(request)
    assert found.ignored == ["origin TAF of 2026-02-10 16:00 UTC: it could not be read"]
    assert_same_inputs(inputs, base_inputs())                # the forecast of 11:20 is used


def test_the_mark_that_ends_a_bulletin_hides_nothing():
    """'=' stuck to the last word: the storm, the temperature or the maintenance sign was lost."""
    report, group = "origin_weather.metar.1.text", "origin_weather.taf.0.groups.1.text"
    for path, text in ((report, "KATL 101652Z 27010KT 1SM +TSRA"),
                       (report, "KATL 101652Z 27010KT 10SM BKN040 10/02"),
                       (report, "KATL 101652Z 27010KT 10SM 10/02 A3002 RMK AO2 $"),
                       (group, "FM101800 28012KT 1SM BKN008CB +TSRA")):
        plain, marked = silver(changed(path, text)), silver(changed(path, text + "="))
        pd.testing.assert_frame_equal(plain.metar, marked.metar)
        pd.testing.assert_frame_equal(plain.groups, marked.groups)


def test_a_renamed_airport_is_one_airport():
    for code in ("PBI", "DJT"):
        request = changed("flight.destination", code)
        request["destination_weather"]["metar"] = [metar(f"K{code}", "16:53")]
        found = silver(request)
        assert found.flights["DestAirportID"].iloc[-1] == 14027
        assert set(found.metar["station"]) == set(found.radar["airport"]) == {"ATL", "PBI"}


def test_an_airport_without_weather_station():
    found = silver(changed("flight.destination", "XWA"))
    assert set(found.metar["station"]) == set(found.products["station"]) == {"ATL"}
    assert len(found.ignored) == 5 and all("no weather station" in x for x in found.ignored)


def test_an_airline_never_seen_in_training_is_said(client):
    answer = client.post("/predict", json=changed("flight.airline", "ZZ")).json()
    assert answer["missing"] == ["airline ZZ: never seen in training"]


# ---- the bundle ----------------------------------------------------------------------------------

def test_a_changed_or_missing_file_stops_the_start(fake_bundle, tmp_path):
    folder = tmp_path / "bundle"
    shutil.copytree(fake_bundle, folder)
    bundle.check(folder)
    model = folder / "xgboost" / "delay.ubj"
    original = model.read_bytes()
    model.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))                  # one bit
    with pytest.raises(bundle.BundleError, match=r"xgboost/delay\.ubj has changed"):
        start(folder)
    model.unlink()
    with pytest.raises(bundle.BundleError, match=r"xgboost/delay\.ubj is missing"):
        bundle.check(folder)
    (folder / bundle.MANIFEST).unlink()
    with pytest.raises(bundle.BundleError, match="python -m src.api.bundle"):
        bundle.check(folder)


def test_a_file_added_to_the_bundle_stops_the_start(fake_bundle, tmp_path):
    folder = tmp_path / "bundle"
    shutil.copytree(fake_bundle, folder)
    names = set(bundle.check(folder)["files"])
    bundle.write_json(folder / "encoders" / "minilm" / "added_tokens.json", {"wind": 5})
    with pytest.raises(bundle.BundleError, match=r"added_tokens\.json was added"):
        start(folder)
    bundle.write_manifest(folder, names)                     # a new build does not sign it
    with pytest.raises(bundle.BundleError, match=r"added_tokens\.json was added"):
        bundle.check(folder)


def test_a_model_file_that_is_not_the_frozen_one_is_refused(tmp_path):
    def record(name: str) -> dict:
        path = tmp_path / "source" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        return {"path": str(path), "sha256": production.sha256(path)}

    trees = ["inputs.json", *[f"models/{task}.ubj" for task in boosting.TASKS]]
    network = ["model.pt", "settings.json", "inputs.json"]
    freeze = {"models": [{"run": production.XGB_RUN, "model": "xgboost",
                          "files": {name: record(f"x/{name}") for name in trees}},
                         {"run": production.FUSION_RUN, "model": "fusion",
                          "files": {name: record(f"f/{name}") for name in network}}],
              "encoders": {name: record(f"e/{name}/file")
                           for name in ("resnet18", "minilm", "radar_scale")}}
    bundle.copy_models(tmp_path / "ok", freeze)
    assert (tmp_path / "ok" / "fusion" / "model.pt").read_bytes() == b"f/model.pt"
    (tmp_path / "source" / "f" / "model.pt").write_bytes(b"retrained")
    with pytest.raises(bundle.BundleError, match="not the frozen file"):
        bundle.copy_models(tmp_path / "bad", freeze)


def test_the_bundle_folder_is_the_variable_or_the_data_folder(monkeypatch):
    monkeypatch.delenv(bundle.FOLDER_VARIABLE, raising=False)
    assert bundle.bundle_dir() == Path(CFG["data_dir"]) / "serving"
    monkeypatch.setenv(bundle.FOLDER_VARIABLE, "some/folder")
    assert bundle.bundle_dir() == Path("some/folder")


def test_the_examples_are_validation_flights():
    assert data.split_months(CFG, "validation") == examples.MONTHS
    assert all(key[:7] in examples.MONTHS for key, _ in examples.EXAMPLES.values())


# ---- the check of a running API (the CI runs it inside the Docker container) ---------------------

def test_every_example_has_a_known_answer():
    assert check_examples.KNOWN.keys() == examples.EXAMPLES.keys()
    assert check_examples.FIRST_REASON.keys() == examples.EXAMPLES.keys()
    assert all(known.keys() == check_examples.TOLERANCE.keys()
               for known in check_examples.KNOWN.values())


def test_the_check_of_a_running_api_finds_an_answer_too_far(client, monkeypatch):
    def ask(url: str, body: dict | None = None) -> dict:
        path = url.removeprefix(check_examples.ADDRESS)
        return (client.get(path) if body is None else client.post(path, json=body)).json()

    def check(known: dict, first: tuple | None = None) -> None:
        monkeypatch.setattr(check_examples, "KNOWN", {"storm": known})
        monkeypatch.setattr(check_examples, "FIRST_REASON", {"storm": first or right})
        check_examples.main()

    answer = client.post("/predict", json=base_request()).json()
    monkeypatch.setattr("sys.argv", ["check_examples"])
    for explained in ({"text": ""}, {"written_by": "an LLM"}):
        wrong = {**answer, "explanation": {**answer["explanation"], **explained}}
        monkeypatch.setattr(check_examples, "ask", lambda *_, wrong=wrong: wrong)
        with pytest.raises(SystemExit, match="storm: the text is"):
            check({}, check_examples.first_reason(answer))
    monkeypatch.setattr(check_examples, "ask", ask)
    known = {field: answer[field] for field in check_examples.TOLERANCE}
    right = check_examples.first_reason(answer)
    other = "lowers" if right[1] == "raises" else "raises"
    check(known)
    for first in (("traffic jams", right[1]), (right[0], other)):
        with pytest.raises(SystemExit, match="storm: the first reason is"):
            check(known, first)
    for field, tolerance in check_examples.TOLERANCE.items():
        check({**known, field: known[field] + tolerance})                      # at the limit
        with pytest.raises(SystemExit, match=f"storm: {field} is"):
            check({**known, field: known[field] + 1.5 * tolerance})


# ---- the real bundle -----------------------------------------------------------------------------

REAL_BUNDLE = Path(CFG["data_dir"]) / "serving"
# how far from the saved predictions the API may be: minutes, chance, next flight's minutes
NEAR, NEAR_CHANCE, NEAR_NEXT = check_examples.TOLERANCE.values()
# the 5 other inputs are counts of flights given by the caller: here, copied from Gold
COMPUTED = [c for c in data.FEATURES if not c.startswith(("x_traffic_", "x_net_"))]
GROUPS = {          # name: which validation flights (a condition on their Gold row)
    **{f"previous flight {status}": lambda gold, status=status: gold["x_prev_status"].eq(status)
       for status in ("arrived", "in the air", "late, still on the ground", "not due yet",
                      "broken link", "no previous leg")},
    "origin radar incomplete": lambda gold: gold["x_o_radar_n_frames"].lt(3),
    "destination without radar": lambda gold: gold["x_d_radar_n_frames"].eq(0),
    "destination without TAF": lambda gold: ~gold["x_d_taf_covered"],
    "destination without METAR": lambda gold: ~gold["x_d_metar_ok"],
    "seventh flight of a chain or later": lambda gold: gold["x_chain_leg_number"].ge(7),
    "special METAR at the origin": lambda gold: gold["x_o_metar_is_special"].fillna(False),
    # already 1 March in UTC
    "last evening": lambda gold: (gold.index.str.startswith("2026-02-28")
                                  & gold["x_dep_hour_local"].ge(21))}


def same(a, b) -> bool:
    return bool(pd.isna(b)) if pd.isna(a) else bool(pd.notna(b) and a == b)


@pytest.fixture(scope="module")
def real():
    """(requests from history, the real service, Gold rows, saved validation predictions)."""
    if not (REAL_BUNDLE / bundle.MANIFEST).exists():
        pytest.skip("no bundle: build it with python -m src.api.bundle")
    gold = pd.concat([pq.read_table(data.gold_file(CFG, month), filters=[("label_ok", "=", True)],
                                    columns=["id_flight_key", *data.FEATURES]).to_pandas()
                      for month in examples.MONTHS]).set_index("id_flight_key")
    saved = production.model_frame(CFG, production.AVERAGE_RUN).set_index("id_flight_key")
    return examples.History(CFG), predictor.Predictor(REAL_BUNDLE), gold, saved


@pytest.mark.data
@pytest.mark.parametrize("group", GROUPS)
def test_validation_flights_match_gold_and_the_saved_predictions(real, group):
    """2 flights of each group: the 79 inputs computed by the service equal to Gold (the 5 others
    are counts given by the caller), the prediction equal to the saved one up to the rounding
    between GPU and CPU."""
    assert len(COMPUTED) == 79
    history, service, gold, saved = real
    for key in gold.index[GROUPS[group](gold)].to_series().sample(2, random_state=2026):
        _, inputs = service.prepare(history.request(key))
        differ = [column for column in COMPUTED
                  if not same(inputs.row[column].iloc[0], gold.at[key, column])]
        assert differ == [], key
        minutes, chance, next_minutes = service.scores(inputs)["average"]
        want = saved.loc[key]
        assert minutes == pytest.approx(want["pred_delay"], abs=NEAR), key
        assert chance == pytest.approx(want["pred_late15"], abs=NEAR_CHANCE), key
        if pd.notna(want["pred_next_delay"]):
            assert next_minutes == pytest.approx(want["pred_next_delay"], abs=NEAR_NEXT), key


@pytest.fixture(scope="module")
def answers(real) -> dict[str, dict]:
    """{example: the explanation in the answer of the real service}."""
    return {name: real[1].predict(PredictionRequest.model_validate(bundle.read_json(
        REAL_BUNDLE / "examples" / f"{name}.json")["request"])).model_dump()["explanation"]
        for name in examples.EXAMPLES}


# The first one is the style that was asked for
EXAMPLE_TEXTS = {
    "alert":
        "Seen 2 hours before departure, UA 374 from ORD to LAX has a 98 % chance of leaving 15 or "
        "more minutes late, with a typical delay of 140 min. The main reason is its aircraft: it "
        "is still on the ground for its previous flight, at least 120 min late. If its aircraft "
        "leaves LAX again within 4 hours, that next flight is expected to leave about 77 min late.",
    "calm":
        "Seen 2 hours before departure, DL 371 from ATL to LGA has a 5 % chance of leaving 15 or "
        "more minutes late, with a typical departure 3 min early. The main reason is its aircraft: "
        "its previous flight has already landed, 33 min early, after it left 3 min early. The "
        "delays already known at ATL also lower the chance, with 4 % of the 84 departures planned "
        "in the last 2 hours already 15 or more minutes late. If its aircraft leaves LGA again "
        "within 4 hours, that next flight is expected to leave about 3 min early.",
    "no_radar_no_taf":
        "Seen 2 hours before departure, DL 2283 from ATL to VPS has an 8 % chance of leaving 15 or "
        "more minutes late, with a typical departure 5 min early. The main reason is its aircraft: "
        "it is in the air on its previous flight, which left 10 min early. The airline and route "
        "also lower the chance: it is operated by DL, and planned to take 76 min. If its aircraft "
        "leaves VPS again within 4 hours, that next flight is expected to leave about 3 min "
        "early."}


@pytest.mark.data
@pytest.mark.parametrize("name", EXAMPLE_TEXTS)
def test_the_texts_of_the_examples(answers, name):
    explained = answers[name]
    assert explained["text"] == EXAMPLE_TEXTS[name]
    assert (explained["written_by"], explained["note"]) == ("template", None)


@pytest.mark.data
def test_the_reasons_of_the_examples(answers):
    for explained in answers.values():
        assert_explains_xgboost(explained)
        assert explained["warning"] is None
    first = answers["alert"]["reasons"][0]
    assert (first["group"], first["effect"]) == ("the aircraft's previous flights", "raises")
    assert first["facts"]["previous leg of the aircraft"] == (
        "still on the ground, at least 120 min late")
    for name, explained in answers.items():
        assert check_examples.first_reason({"explanation": explained}) == (
            check_examples.FIRST_REASON[name])
    # Atlanta has a TAF but no radar image, Valparaiso neither: said, never read as clear sky
    given = {label: value for reason in answers["no_radar_no_taf"]["reasons"]
             for label, value in reason["facts"].items()
             if label.startswith(("origin radar", "destination radar", "destination TAF"))}
    assert given == dict.fromkeys(("origin radar", "destination radar", "destination TAF"),
                                  "missing")


@pytest.mark.data
def test_a_validation_flight_has_one_value_per_fact(real):
    """Flights whose share of late departures ends in half a percent: rounded twice, it differed."""
    history, service, gold, _saved = real
    share = 100 * gold["x_net_late_share"]
    half = gold.index[np.isclose(share % 1, 0.5, atol=1e-6)].to_series()
    for key in half.sample(6, random_state=2026):
        twice = facts_given_twice(service.predict(history.request(key)).model_dump())
        assert twice and all(reason == block for reason, block in twice.values()), key


@pytest.mark.data
def test_the_real_service_works_without_internet(real, monkeypatch):
    """Start-up and the 3 examples, with every search for an internet address refused."""
    asked, saved = [], real[3]

    def refuse(host, *_args, **_kwargs):
        asked.append(host)
        raise OSError("no internet in this test")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setenv(bundle.FOLDER_VARIABLE, str(REAL_BUNDLE))
    with TestClient(main.app) as service:
        assert service.get("/model").json()["test_results"]["mae_min"] == 17.26
        for name, (key, _) in examples.EXAMPLES.items():
            answer = service.post("/predict", json=service.get(f"/examples/{name}").json()).json()
            assert answer["expected_delay_min"] == pytest.approx(saved.at[key, "pred_delay"],
                                                                 abs=NEAR)
            assert answer["chance_late_15_min"] == pytest.approx(saved.at[key, "pred_late15"],
                                                                 abs=NEAR_CHANCE)
            assert check_examples.differences(answer, check_examples.KNOWN[name]) == []
    assert asked == []
