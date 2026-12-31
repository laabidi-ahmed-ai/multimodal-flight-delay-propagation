"""Can the written explanations be trusted? The measures of docs/results.md section 22.

    python -m src.explain.text_quality                  measures 1 and 2, about 1 minute, no key
    python -m src.explain.text_quality --llm final      measure 3: asks Groq (GROQ_API_KEY)

1. The template: 6,000 validation flights, how many of its texts pass the check?
2. The check: one mistake is put in each of these good texts. How many are refused?
3. The LLM: 60 flights (20 low, 20 watch, 20 alert). How many texts pass, why are the others
   refused, how long is a call? 20 other flights (--llm tuning) served to write the instruction.

Only the sentences of the reasons are measured: the others are always ours. Every answer of Groq is
saved in <results_dir>/phase5_texts/, never in the repository: no flight is asked twice with the
same instruction. The texts are written next to their sheets, to be read by a person: the check
cannot judge what it lets through.

Validation only (January-February 2026), fixed seed: the test months are never read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import xgboost as xgb

from src.explain import briefing, llm, reasons
from src.ingest.utils import load_config
from src.models import boosting, data, demo_data, production
from src.models.tracking import run_dir

FOLDER = "phase5_texts"
TEMPLATE_FLIGHTS = 6_000
PARTS = {"tuning": {"low": 7, "watch": 7, "alert": 6}, "final": dict.fromkeys(
    ("low", "watch", "alert"), 20)}
PAUSE_S = 11                 # after a call of about 1,300 tokens: 8,000 a minute are allowed
# None of these causes is in a sheet: the model never sees them, or not for this flight
CAUSES = ("a crew shortage", "heavy snow", "a technical problem", "air traffic control", "a strike",
          "a closed runway", "ice on the wings", "late passengers", "strong winds in Denver",
          "maintenance", "fog", "a security check", "an earlier storm", "the holiday season",
          "a delay at JFK")
SWAPS = {"early": "late", "late": "early", "raises": "lowers", "raise": "lower", "lowers": "raises",
         "lower": "raise"}
FORMS = {"raises": "raise", "raise": "raises", "lowers": "lower", "lower": "lowers"}
# {words of a good text: the same number moved to another flight}
MOVES = {r", which (?=left \d)": ", and this flight ",
         r"after it (?=left \d)": "after this flight ",
         r"at least \d+ min late": r"\g<0>, and so is this flight",
         r"on its previous flights (?=is \d)": "on this flight ",
         r"(?<=on the ground before )this": "its previous",
         r"\bit (?=is planned to take|covers|leaves (?:between|\d))": "its previous flight "}


# ---- the flights and their sheets ----------------------------------------------------------------

def predictions(cfg: dict) -> pd.DataFrame:
    """The risk of every validation flight and the delay of the next one, from the saved predictions
    of the production model: what the API would answer."""
    saved = production.model_frame(cfg, production.AVERAGE_RUN).set_index("id_flight_key")
    limits = production.read_freeze(cfg)["production"]["thresholds"]
    risk = [demo_data.RISK_WORD[c] for c in demo_data.risk_colours(saved["pred_late15"], limits)]
    return saved[["pred_next_delay"]].assign(risk=risk)


def llm_flights(flights: pd.DataFrame, part: str, seen: set[str]) -> pd.DataFrame:
    """The flights of one part, always the same: the first ones of each risk for the tuning, and for
    the final numbers the first ones that were never asked before (`seen`). All have a next flight,
    so two reasons at most, as in every answer of the API."""
    mixed = flights[flights["pred_next_delay"].notna()].sample(frac=1, random_state=boosting.SEED)
    if part == "final":
        mixed = mixed[~mixed.index.isin(seen)]
    return pd.concat([mixed[mixed["risk"] == risk].head(n) for risk, n in PARTS[part].items()]
                     ).sample(frac=1, random_state=boosting.SEED)


def fact_sheets(cfg: dict, flights: pd.DataFrame) -> dict[str, dict]:
    """{flight key: its fact sheet}. The reasons come from the frozen XGBoost model."""
    folder = run_dir(cfg, production.XGB_RUN)
    inputs = json.loads((folder / "inputs.json").read_text(encoding="utf-8"))
    names = inputs["features_per_model"]["late15"]
    rows = data.load_split("validation", cfg).set_index("id_flight_key").loc[flights.index]
    rows = data.apply_categories(rows, inputs["categories"])
    model = xgb.Booster(model_file=str(folder / "models" / "late15.ubj"))
    table = reasons.contributions(model, rows[names])
    return {key: briefing.fact_sheet(key, reasons.strongest_first(rows.iloc[i], table.iloc[[i]]),
                                     next_flight=pd.notna(flights.at[key, "pred_next_delay"]))
            for i, key in enumerate(flights.index)}


# ---- measure 2: one mistake in a good text -------------------------------------------------------

def with_mistakes(sentences: dict[str, str], rng: random.Random) -> dict[str, dict[str, str]]:
    """{kind of mistake: the sentences with one mistake of this kind}. A kind that these sentences
    cannot have is absent (no second reason to take a number from, no number of a flight ...)."""
    def find(pattern: str) -> list[tuple[str, re.Match]]:
        return [(name, found) for name, text in sentences.items()
                for found in re.finditer(pattern, text)]

    numbers, verbs = find(r"\d+(?:[.,:]\d+)*"), find(r"\b(?:raises?|lowers?)\b")
    pairs = [(name, found, other[0], name == source) for name, found in numbers
             for source, other in numbers if other[0] != found[0]]
    # {kind: the places where it is possible: (reason, what is replaced, by what)}
    kinds = {
        "a changed number": [
            (name, found, found[0][:k] + digit + found[0][k + 1:]) for name, found in numbers
            for k, sign in enumerate(found[0]) for digit in "0123456789"
            if sign.isdigit() and digit != sign],
        "a number taken from another reason": [pair[:3] for pair in pairs if not pair[3]],
        "a number taken from the same reason": [pair[:3] for pair in pairs if pair[3]],
        "a number moved to another flight": [
            (name, found, found.expand(new)) for words, new in MOVES.items()
            for name, found in find(words)],
        "early and late swapped": [
            (name, found, SWAPS[found[0]]) for name, found in find(r"\b(?:early|late)\b")],
        "raises and lowers swapped": [(name, found, SWAPS[found[0]]) for name, found in verbs],
        "a verb in the wrong form": [(name, found, FORMS[found[0]]) for name, found in verbs],
        "also, for the other side": [
            (name, found, f"{found[1]} also ") for name, found in find(
                r"^But (.+?) (?=(?:raises?|lowers?) )")],
        "but, for the same side": [
            (name, found, f"But {found[1].lower()}{found[2]} ") for name, found in find(
                r"^(\w+)(.+?) also (?=(?:raises?|lowers?) )")],
        "an invented cause": [
            (name, found, f"{link}{cause}.") for name, found in find(r"\.$")
            for link in (" because of ", ", with ", " and ") for cause in CAUSES]}
    out = {}
    for kind, places in kinds.items():
        if places:
            name, found, new = rng.choice(places)
            text = sentences[name]
            out[kind] = {**sentences, name: text[:found.start()] + new + text[found.end():]}
    return out


def refused_mistakes(texts: list[tuple[dict, dict, str]]) -> pd.DataFrame:
    """One line per kind of mistake: how many texts got one, how many of them were refused.
    `texts` = [(sentences, their sheet, the risk)]."""
    rng, made, refused = random.Random(boosting.SEED), Counter(), Counter()
    for sentences, sheet, risk in texts:
        for kind, wrong in with_mistakes(sentences, rng).items():
            made[kind] += 1
            refused[kind] += briefing.problem(wrong, sheet, risk) is not None
    return pd.DataFrame({"mistakes": pd.Series(made), "refused": pd.Series(refused)}).assign(
        percent=lambda t: 100 * t["refused"] / t["mistakes"])


# ---- measure 3: the answers of Groq --------------------------------------------------------------

def saved_answers(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            ] if path.exists() else []


def version(model: str) -> str:
    """What is asked: it changes with the model, the instruction, its examples and the settings."""
    return hashlib.sha256(json.dumps(llm.question({}, model)).encode()).hexdigest()[:8]


def answers_that_count(path: Path) -> list[dict]:
    """The saved answers of today's model to today's instruction."""
    today = version(llm.model_name())
    return [answer for answer in saved_answers(path) if answer["instruction"] == today]


def ask_groq(path: Path, flights: pd.DataFrame, sheets: dict[str, dict], calls: int) -> None:
    """Ask for the flights without an answer that counts, `calls` at most, and save each answer at
    once. A failure of the LLM is a result, saved too: no answer in time, an error of Groq's servers
    (5xx), or JSON it could not write. Any other error stops the command: nothing is measured."""
    done = {answer["flight"] for answer in answers_that_count(path)}
    todo = [key for key in flights.index if key not in done][:calls]
    model = llm.model_name()
    for n, key in enumerate(todo):
        record = {"flight": key, "risk": flights.at[key, "risk"], "sheet": sheets[key],
                  "model": model, "instruction": version(model), "body": None, "error": None}
        start = time.perf_counter()
        try:
            answer = llm.ask(sheets[key], model)
        except llm.NotUsed as why:
            if not re.search(r"no answer in|error (?:400 json_validate_failed|5\d\d)\b", str(why)):
                raise SystemExit(f"stopped after {n} calls: {why}") from None
            record["error"] = str(why)
        else:
            record["body"] = answer.content.decode("utf-8")
            left = answer.headers.get("x-ratelimit-remaining-requests")
            print(f"{n + 1} of {len(todo)} asked; calls left today: {left}", flush=True)
        record["seconds"] = round(time.perf_counter() - start, 2)
        with open(path, "a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        if n + 1 < len(todo):
            time.sleep(PAUSE_S)


def verdict(answer: dict) -> tuple[dict[str, str], str | None]:
    """(sentences, why they are refused) of a saved answer, by the check of today."""
    if answer["error"]:
        return {}, answer["error"]
    try:
        sentences = llm.sentences_in(answer["body"], answer["sheet"])
    except llm.NotUsed as why:
        return {}, str(why)
    return sentences, briefing.problem(sentences, answer["sheet"], answer["risk"])


def report(answers: list[dict], page: Path) -> None:
    """Print the results of the saved answers and write each text next to its sheet, to be read."""
    if not answers:
        raise SystemExit("no saved answer of this model with this instruction")
    lines, passed, whys = [], Counter(), []
    for answer in answers:
        (sentences, why), sheet, risk = verdict(answer), answer["sheet"], answer["risk"]
        passed[risk] += why is None
        if why:
            whys.append(f"  refused  {answer['flight']}: {why}")
        lines += [f"## {answer['flight']} ({risk}): "
                  f"{'accepted' if why is None else 'REFUSED, ' + why}", "",
                  f"LLM: {' '.join(sentences.values())}", "",
                  f"Template: {' '.join(briefing.template(sheet, risk).values())}", "",
                  "```json", json.dumps(sheet, indent=1, ensure_ascii=False), "```", ""]
    page.write_text("\n".join(lines), encoding="utf-8")
    risks = Counter(answer["risk"] for answer in answers)
    print(f"accepted: {passed.total()} of {len(answers)} ("
          + ", ".join(f"{risk} {passed[risk]} of {n}" for risk, n in risks.items()) + ")")
    print("\n".join(whys))
    seconds = pd.Series([answer["seconds"] for answer in answers])
    print(f"seconds per call: median {seconds.median():.1f}, longest {seconds.max():.1f}")
    print(f"the texts next to their sheets: {page}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the written explanations on validation "
                                                 "flights: the template, the check, the LLM.")
    parser.add_argument("--llm", choices=list(PARTS),
                        help="ask Groq for these flights (those without a saved answer)")
    parser.add_argument("--calls", type=int, default=100, metavar="N",
                        help="with --llm: ask for N flights at most, 0 = none (default: all)")
    choice = parser.parse_args()
    cfg = load_config()
    folder = run_dir(cfg, FOLDER)
    folder.mkdir(parents=True, exist_ok=True)
    flights = predictions(cfg)
    if choice.llm:
        path = folder / f"llm_reasons_{choice.llm}.jsonl"
        # every flight asked before, but those of this file with today's instruction: they count
        seen = {answer["flight"] for file in folder.glob("llm_*.jsonl")
                for answer in saved_answers(file)}
        seen -= {answer["flight"] for answer in answers_that_count(path)}
        flights = llm_flights(flights, choice.llm, seen)
        if choice.calls and len(answers_that_count(path)) < len(flights):
            ask_groq(path, flights, fact_sheets(cfg, flights), choice.calls)
        report(answers_that_count(path), path.with_suffix(".md"))
        return
    flights = flights.sample(TEMPLATE_FLIGHTS, random_state=boosting.SEED)
    texts = [(briefing.template(sheet, risk), sheet, risk) for sheet, risk in zip(
        fact_sheets(cfg, flights).values(), flights["risk"], strict=True)]
    wrong = Counter(briefing.problem(*text) for text in texts)
    print(f"template: {wrong[None]:,} of {len(texts):,} texts pass the check")
    print("\none mistake put in each of these texts:")
    print(refused_mistakes(texts).to_string(float_format="{:.1f}".format))


if __name__ == "__main__":
    main()
