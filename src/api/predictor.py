"""The production model, loaded once from the bundle: the average of XGBoost and the fusion.

One request goes through: silver_tables (what was known at T_pred) -> model_inputs (the training
code) -> the two models -> the average -> the reasons of XGBoost -> the text -> the answer.
Everything runs on the CPU, one prediction at a time: PyTorch, XGBoost and DuckDB already use
several cores for one flight. Only the sentences of the reasons can come from outside, when the
caller asks for the LLM.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
import xgboost as xgb
from sentence_transformers import SentenceTransformer

from src.api import bundle
from src.api.features import ModelInputs, model_inputs
from src.api.schemas import Explanation, Prediction, PredictionRequest
from src.api.tables import Reference, SilverTables, silver_tables
from src.explain import briefing, llm, reasons
from src.models import boosting, data, demo_data, embed, fusion, neural, rotation
from src.models.tabular import TabularPrep
from src.transform.silver_io import connect

CPU = torch.device("cpu")
WIDTHS = {"metar": embed.TEXT_DIM, "taf": embed.TEXT_DIM,
          "radar": embed.RADAR_DIMS[fusion.RADAR_ENCODER]}       # numbers per embedding
SIDES = {"o": "origin", "d": "destination"}
SLOT_NAMES = {f"{letter}_{source}": f"{side} {source.upper()}" for letter, side in SIDES.items()
              for source in ("metar", "taf")}


# ---- loading -------------------------------------------------------------------------------------

def load_reference(folder: Path) -> Reference:
    return Reference(bundle.read_json(folder / "rules.json"),
                     pd.read_parquet(folder / "airports.parquet"),
                     bundle.read_json(folder / "routine_minutes.json"))


def load_text_encoder(folder: Path) -> SentenceTransformer:
    """MiniLM from the bundle. Its name would make the library ask Hugging Face at every start."""
    return SentenceTransformer(str(folder / "encoders" / "minilm"), device="cpu",
                               local_files_only=True)


def load_radar_encoder(folder: Path) -> torch.nn.Module:
    """ResNet18 without its last layer, as embed.radar_encoder builds it, from the bundle."""
    net = torchvision.models.resnet18()
    net.load_state_dict(torch.load(folder / "encoders" / "resnet18.pth", map_location=CPU))
    net.fc = torch.nn.Identity()
    return net.eval()


class XGBoostModels:
    """The three XGBoost models: minutes, chance of 15+ minutes late, next flight's minutes."""

    def __init__(self, folder: Path):
        self.inputs = bundle.read_json(folder / "inputs.json")
        self.models = {task: xgb.Booster(model_file=str(folder / f"{task}.ubj"))
                       for task in ("delay", "late15", "next_delay")}

    def read(self, rows: pd.DataFrame) -> pd.DataFrame:
        """The rows as the models read them: a text never seen in training becomes empty."""
        return data.apply_categories(rows, self.inputs["categories"])

    def scores(self, rows: pd.DataFrame) -> np.ndarray:
        rows = self.read(rows)
        return np.array([boosting.predict(model, rows[self.inputs["features_per_model"][task]])[0]
                         for task, model in self.models.items()])

    def reasons(self, rows: pd.DataFrame) -> tuple[float, list[dict]]:
        """(base, reasons) of the chance of 15+ minutes late, in log-odds. `rows` = read(...)."""
        table = reasons.contributions(self.models["late15"],
                                      rows[self.inputs["features_per_model"]["late15"]])
        return table[reasons.BASE].iloc[0], reasons.strongest_first(rows.iloc[0], table)


def fusion_net(settings: dict, tabular: TabularPrep, sequence: rotation.SequencePrep
               ) -> fusion.FusionNet:
    """The fusion network with untrained weights. fusion.build_net reads the width of each input
    from arrays and tables: one empty row of each is enough."""
    numbers = np.zeros((1, len(tabular.numeric_names)))
    return fusion.build_net(settings["arch"], fusion.spec_of(settings), fusion.Prepared(
        train=None, evaluate=neural.Arrays(np.zeros(1), np.zeros(1), numbers=numbers), preds=None,
        tables={name: np.zeros((1, width)) for name, width in WIDTHS.items()}, tab_prep=tabular,
        seq_prep=sequence, constants=settings["constants"]), settings["params"])


class FusionModel:
    """The cross-attention fusion, its fitted preprocessing and its two frozen encoders."""

    def __init__(self, folder: Path, text_encoder, radar_encoder, radar_scale: dict):
        settings, inputs = (bundle.read_json(folder / f) for f in ("settings.json", "inputs.json"))
        self.text_encoder, self.radar_encoder = text_encoder, radar_encoder
        self.radar_scale = radar_scale
        self.tabular = TabularPrep.from_dict(inputs["prep"])
        self.sequence = rotation.SequencePrep(**inputs["sequence"]["prep"])
        self.slots = [(slot, table) for slot, table, _ in fusion.spec_of(settings).slots]
        self.net = fusion_net(settings, self.tabular, self.sequence)
        self.net.load_state_dict(torch.load(folder / "model.pt", map_location=CPU))

    def embeddings(self, inputs: ModelInputs) -> dict[str, np.ndarray]:
        """{slot: embedding} of the sentences (MiniLM) and radar frames (ResNet18) of the flight."""
        out = {}
        if inputs.texts:
            vectors = self.text_encoder.encode(list(inputs.texts.values()))
            out.update(zip(inputs.texts, vectors, strict=True))
        if inputs.images:
            frames = np.stack(list(inputs.images.values()))
            vectors, _ = embed.encode_triples_many({"resnet": self.radar_encoder}, frames,
                                                   self.radar_scale, CPU)
            out.update(zip(inputs.images, vectors["resnet"], strict=True))
        return out

    def scores(self, rows: pd.DataFrame, inputs: ModelInputs) -> np.ndarray:
        arrays = fusion.base_arrays(rows, self.tabular)
        arrays.seq_numbers, arrays.seq_codes, arrays.seq_len = self.sequence.arrays(
            rows["id_flight_key"], inputs.legs)
        # Slot j reads row j of its table, or nothing (-1) when it has no source. float16, as in
        # the caches the network was trained on.
        arrays.slot_table = [table for _, table in self.slots]
        arrays.slot_index = np.full((1, len(self.slots)), -1)
        tables = {name: np.zeros((len(self.slots), width), dtype=np.float16)
                  for name, width in WIDTHS.items()}
        embeddings = self.embeddings(inputs)
        for j, (slot, table) in enumerate(self.slots):
            if slot in embeddings:
                tables[table][j] = embeddings[slot]
                arrays.slot_index[0, j] = j
        out = fusion.predict(self.net, arrays, neural.Tables(tables, CPU), CPU)
        return np.array([out["minutes"][0], out["prob"][0], out["next"][0]], dtype="float64")


# ---- the answer in words -------------------------------------------------------------------------

def missing_sources(row: pd.Series, request: PredictionRequest, unseen: dict) -> list[str]:
    """What the models did not have for this flight."""
    out = []
    if row["x_prev_status"] == "no previous leg":      # none was given, or none could be used
        out.append("earlier flights of the aircraft: " + (
            "none of those given could be used" if request.earlier_flights else "none given"))
    for letter, side in SIDES.items():
        if not row[f"x_{letter}_metar_ok"]:
            out.append(f"{side} METAR: no readable report of the last 24 hours")
        if not row[f"x_{letter}_taf_covered"]:
            out.append(f"{side} TAF: none that covers the flight")
        if (n := row[f"x_{letter}_radar_n_frames"]) < 3:
            out.append(f"{side} radar: {n} of the 3 images")
    names = {"x_airline": "airline", "x_dest": "destination"}
    out += [f"{names[column]} {value}: never seen in training" for column, values in unseen.items()
            if column in names for value in values]
    return out


def one_decimal(minutes: float) -> float:
    return round(minutes, 1) + 0.0                # + 0.0 writes 0.0 instead of -0.0


def reports_passed_over(row: pd.Series) -> list[str]:
    """METAR reports known at T_pred that Gold does not use (sql/gold/metar.sql)."""
    reasons = {"failed": "a report could not be read", "fibi": "a report marked FIBI, sent late"}
    return [f"{side} METAR: {reason}" for letter, side in SIDES.items()
            for flag, reason in reasons.items() if row[f"aux_{letter}_metar_skipped_{flag}"]]


class Predictor:
    """Everything the service keeps in memory."""

    def __init__(self, folder: Path):
        bundle.check(folder)
        self.reference = load_reference(folder)
        self.card = bundle.read_json(folder / "model.json")
        self.xgboost = XGBoostModels(folder / "xgboost")
        self.fusion = FusionModel(folder / "fusion", load_text_encoder(folder),
                                  load_radar_encoder(folder),
                                  bundle.read_json(folder / "radar_scale.json"))
        self.con = connect(threads=1)            # the tables have a few rows
        self.lock = threading.Lock()

    def prepare(self, request: PredictionRequest) -> tuple[SilverTables, ModelInputs]:
        tables = silver_tables(self.con, request, self.reference)
        return tables, model_inputs(self.con, tables, self.reference, request.airport_state)

    def scores(self, inputs: ModelInputs) -> dict[str, np.ndarray]:
        """{model: minutes, chance of 15+ minutes late, next flight's minutes}."""
        rows = inputs.table
        out = {"xgboost": self.xgboost.scores(rows), "fusion": self.fusion.scores(rows, inputs)}
        out["average"] = sum(weight * out[name] for name, weight in self.card["weights"].items())
        return out

    def predict(self, request: PredictionRequest, use_llm: bool = False) -> Prediction:
        with self.lock:                          # one DuckDB connection, one set of models
            tables, inputs = self.prepare(request)
            scores = self.scores(inputs)
            read = self.xgboost.read(inputs.table)
            base, why = self.xgboost.reasons(read)
        minutes, chance, next_minutes = scores["average"]
        row, key = inputs.row.iloc[0], inputs.row["id_flight_key"].iloc[0]
        limits = self.card["thresholds"]
        colour = demo_data.risk_colour(chance, {"cheapest_cost": limits["watch"],
                                                "best_f1": limits["alert"]})
        unseen = data.unseen_levels(inputs.row, self.xgboost.inputs["categories"])
        risk = demo_data.RISK_WORD[colour]
        # the text is made from the rounded numbers of the answer: one value for one thing
        delay, next_delay = one_decimal(minutes), one_decimal(next_minutes)
        chance, chance_xgboost, chance_fusion = (briefing.shown_chance(p) for p in (
            chance, scores["xgboost"][1], scores["fusion"][1]))
        warning = reasons.disagreement(chance_xgboost, chance_fusion)
        sheet = briefing.fact_sheet(key, why)
        # after the lock: while the LLM answers, the other predictions go on
        sentences, writer, note = (llm.write(sheet, risk) if use_llm
                                   else (briefing.template(sheet, risk), llm.OUR_TEXT, None))
        written = [briefing.first_sentence(key, chance, risk, delay), *sentences.values(),
                   briefing.last_sentence(key, next_delay)]
        if warning:
            written.append(briefing.DISAGREE)
        return Prediction(
            flight=demo_data.flight_label(key),
            departure_utc=row["id_sched_dep_utc"], t_pred_utc=tables.t_pred,
            expected_delay_min=delay, chance_late_15_min=chance, risk=risk,
            next_flight_delay_min=next_delay, missing=missing_sources(row, request, unseen),
            ignored=tables.ignored + reports_passed_over(row),
            explanation=Explanation(
                text=" ".join(written), written_by=writer, note=note,
                chance_xgboost=chance_xgboost, chance_fusion=chance_fusion, warning=warning,
                base_log_odds=round(base, 3), reasons=why),
            # from the row the reasons use, so that a fact has one value in the whole answer
            facts=dict(demo_data.known_inputs(read.iloc[0]))
            | {SLOT_NAMES[slot]: text for slot, text in inputs.texts.items()})
