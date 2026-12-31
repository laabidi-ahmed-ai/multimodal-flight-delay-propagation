"""Tests of the written explanation (src/explain/briefing.py): the facts a writer may use, our own
sentences, and the check that reads both writers of the reasons.

Hand-made reasons, without data and without model. The LLM is in tests/test_llm.py, the texts of the
three example flights in tests/test_api.py.
"""
import itertools
import random
import re
import time

import numpy as np
import pytest
from test_reasons import CASES, model_rows

from src.explain import briefing, reasons, text_quality
from src.ingest.utils import load_config

NO_LINK = ("it has [no previous flight that connects to this one] ([after a night stop, for "
           "example])")
UNKNOWN_FLIGHTS = "its [previous flights are not known]"
LATE_SHARE = "origin: departures already known 15+ min late"
LEG, LARGEST = "previous leg of the aircraft", "largest delay known on the chain"
# (changes to the hand-made flight of test_reasons.py, a label of reasons.py, its plain words)
IN_PLAIN_WORDS = [
    ({"x_prev_status": "in the air", "x_prev_dep_delay": -4}, LEG,
     "it is in the air on its [previous flight], which [left 4 min early]"),
    ({"x_prev_status": "in the air", "x_prev_dep_delay": 0}, LEG,
     "it is in the air on its [previous flight], which [left on time]"),
    ({"x_prev_status": "arrived", "x_prev_dep_delay": 5, "x_prev_arr_delay": -33}, LEG,
     "its [previous flight] has already [landed], [33 min early], after it [left 5 min late]"),
    ({}, LEG, "it is [still on the ground for its previous flight, at least 120 min late]"),
    ({"x_prev_known_min_delay": 0}, LEG,
     "it is [still on the ground for its previous flight, which is due to leave now]"),
    ({"x_prev_status": "not due yet"}, LEG, "its [previous flight is not due to leave yet]"),
    ({"x_prev_status": "broken link"}, LEG, NO_LINK),
    ({"x_prev_status": "broken link", "x_buffer_min": np.nan}, "no planned ground time", NO_LINK),
    ({"x_prev_status": None}, "earlier flights of the aircraft", UNKNOWN_FLIGHTS),
    ({"x_prev_status": None, "x_buffer_min": np.nan}, "no planned ground time", UNKNOWN_FLIGHTS),
    ({}, LARGEST, "the [largest delay known on its previous flights is 120 min]"),
    ({"x_chain_max_known_delay": -4}, LARGEST, "[no delay is known on its previous flights]"),
    ({"x_chain_max_known_delay": 0}, LARGEST, "[no delay is known on its previous flights]"),
    ({}, "position in the aircraft's chain", "this is [flight 3 in a row] for the aircraft"),
    ({}, "planned ground time (buffer)",
     "with [78 min] planned on the [ground] before this flight"),
    ({}, LATE_SHARE, "with [20 % of the 86 departures planned in the last 2 hours already 15 or "
                     "more minutes late]"),
    # a rounded number: 0 % does not always mean none
    ({"x_net_n_flights": 57, "x_net_late_share": 0.004}, LATE_SHARE,
     "with [0 % of the 57 departures planned in the last 2 hours already 15 or more minutes late]"),
    ({"x_net_n_flights": 1, "x_net_late_share": 0}, LATE_SHARE,
     "with [the only departure planned in the last 2 hours not known to be late]"),
    ({"x_net_n_flights": 1, "x_net_late_share": 1}, LATE_SHARE,
     "with [the only departure planned in the last 2 hours already 15 or more minutes late]"),
    ({"x_net_n_flights": 0, "x_net_late_share": np.nan}, LATE_SHARE,
     "with [no departure planned in the last 2 hours]"),
    ({}, "origin: departures scheduled in the 2 hours before T_pred",
     "with [86 departures planned from ORD in the last 2 hours]"),
    ({"x_net_n_flights": 10}, "origin: departures scheduled in the 2 hours before T_pred",
     "with [10 departures planned from ORD in the last 2 hours]"),
    ({"x_net_n_flights": 0}, "origin: departures scheduled in the 2 hours before T_pred",
     "with [no departures planned from ORD in the last 2 hours]"),
    ({}, "origin: departures scheduled in the hour of this departure",
     "with [50 departures planned from ORD in the same hour]"),
    ({}, "origin: departures scheduled from the hour before this departure to the hour after",
     "with [146 departures planned from ORD in the 3 hours around this one]"),
    ({}, "destination: arrivals scheduled in the hour of this arrival",
     "with [29 arrivals planned at LAX in the hour of its arrival]"),
    ({"x_traffic_dest_arr_1h": 1}, "destination: arrivals scheduled in the hour of this arrival",
     "with [1 arrival planned at LAX in the hour of its arrival]"),
    ({"x_traffic_dest_arr_1h": 0}, "destination: arrivals scheduled in the hour of this arrival",
     "with [no arrivals planned at LAX in the hour of its arrival]"),
    ({}, "departure hour", "it leaves [between 14:00 and 14:59 local time]"),
    ({}, "day of the week", "it leaves [on a Saturday]"),
    ({}, "month", "it leaves [in February]"),
    ({"x_days_to_holiday": 0}, "nearest major holiday", "it leaves [on a major holiday]"),
    ({"x_days_to_holiday": -2}, "nearest major holiday",
     "it leaves [2 days before a major holiday]"),
    ({"x_days_to_holiday": 1}, "nearest major holiday", "it leaves [1 day after a major holiday]"),
    ({}, "nearest major holiday", "it leaves [at least 7 days away from a major holiday]"),
    ({}, "airline", "it is [operated by UA]"),
    ({"x_airline": "ZZ"}, "airline", "it has [an airline that the model does not know]"),
    ({}, "origin airport", "it [leaves from ORD]"),
    ({}, "scheduled duration", "it is [planned to take 277 min]"),
    ({}, "distance", "it [covers 1,744 miles]"),
    ({}, "origin METAR: thunderstorm now", "with [a thunderstorm reported]"),
    ({"x_o_metar_ts_weather": 0}, "origin METAR: thunderstorm now",
     "with [no thunderstorm reported]"),
    ({"x_o_metar_ts_remarks": 1}, "origin METAR: thunderstorm in the remarks",
     "with [a thunderstorm mentioned in the remarks of the last report]"),
    ({}, "destination TAF: thunderstorm forecast at arrival",
     "with [a thunderstorm forecast at arrival time]"),
    ({}, "origin METAR: precipitation now", "with [precipitation reported]"),
    ({"x_o_taf_precip": 0}, "origin TAF: precipitation forecast at departure",
     "with [no precipitation forecast at departure time]"),
    ({}, "origin METAR: wind", "with [a wind of 12 knots and gusts of 25 knots reported]"),
    ({"x_o_taf_gust_max": np.nan}, "origin TAF: wind forecast at departure",
     "with [a wind of 10 knots and no gusts forecast at departure time]"),
    ({}, "origin TAF: wind forecast at departure",
     "with [temporary gusts of up to 30 knots forecast at departure time]"),
    ({"x_o_metar_wind_kt": np.nan}, "origin METAR: wind", "with [the wind not reported]"),
    ({"x_o_metar_vis_sm": 1}, "origin METAR: visibility", "with [a visibility of 1 mile reported]"),
    ({"x_d_taf_vis_min": 6}, "destination TAF: lowest visibility forecast at arrival",
     "with [a lowest visibility of 6 miles or more forecast at arrival time]"),
    ({}, "origin METAR: ceiling", "with [a cloud ceiling of 1,200 ft reported]"),
    ({"x_o_taf_ceiling_min": np.nan}, "origin TAF: lowest ceiling forecast at departure",
     "with [no cloud ceiling forecast at departure time]"),
    (CASES["no origin METAR"], "origin METAR", "with [no weather report available]"),
    (CASES["no destination TAF"], "destination TAF", "with [no weather forecast available]"),
    (CASES["no origin radar"], "origin radar", "with [no radar image available]"),
    (CASES["newest image missing"], "origin radar: newest image",
     "with [the newest radar image missing]"),
    ({}, "origin radar: share of the crop at 40+ dBZ",
     "with [strong radar echoes over 1.23 % of the area around the airport]"),
    ({}, "origin radar: share of the crop at 20+ dBZ",
     "with [radar echoes over 12.50 % of the area around the airport]"),
    ({"x_o_radar_share_ge40": 0.004}, "origin radar: share of the crop at 40+ dBZ",
     "with [no strong radar echo around the airport]"),
    ({"x_o_radar_share_ge20": 0}, "origin radar: share of the crop at 20+ dBZ",
     "with [no radar echo around the airport]"),
    ({"x_o_radar_max_dbz_near": -35}, "origin radar: strongest echo near the airport",
     "with [no radar echo near the airport]")]
# What a traveller would not understand, what says nothing, and the destination, which this model
# does not read
LEFT_OUT = ("age at T_pred", "special report", "station needs maintenance", "kind of forecast",
            "images", "change of the 40+ dBZ share in 2 hours", "strongest echo near the airport",
            "time from the chain's first scheduled departure to this one", "destination airport")
SAYS_NOTHING = {(LARGEST, "nothing known yet"), ("position in the aircraft's chain", "leg 1"),
                ("origin METAR: thunderstorm in the remarks", "no"),
                ("destination METAR: thunderstorm in the remarks", "no")}


def plain(label: str, value: str) -> str | None:
    return next(iter(briefing.plain_facts({label: value}, {"origin": "ORD", "destination": "LAX"})),
                None)


# ---- the facts in plain words --------------------------------------------------------------------

@pytest.mark.parametrize(("changes", "label", "words"), IN_PLAIN_WORDS,
                         ids=[words[:60] for _, _, words in IN_PLAIN_WORDS])
def test_a_fact_in_plain_words(changes, label, words):
    """From the inputs of a flight, through the real labels of reasons.py."""
    value = {fact.label: fact.value for fact in reasons.facts(model_rows(changes).iloc[0])}[label]
    assert plain(label, value) == words


def test_every_phrase_is_used():
    """No dead line in the table: each one is reached by a fact above."""
    seen = [words for _, _, words in IN_PLAIN_WORDS]
    for phrase in briefing.PHRASES.values():
        pattern = re.sub(r"\\{\w+\\}", ".*", re.escape(phrase))
        assert any(re.fullmatch(pattern, words) for words in seen), phrase


@pytest.mark.parametrize("changes", [*CASES.values(), *(row[0] for row in IN_PLAIN_WORDS)])
def test_no_fact_is_lost_by_accident(changes):
    """A label changed in reasons.py would silently leave the texts."""
    for fact in reasons.facts(model_rows(changes).iloc[0]):
        if plain(fact.label, fact.value) is None:
            assert fact.label.endswith(LEFT_OUT) or (fact.label, fact.value) in SAYS_NOTHING, fact


def test_the_meaning_is_inside_the_brackets():
    """Outside, a writer may change the words: no number, no early or late, no negation there."""
    for phrase in [*briefing.PHRASES.values(), *briefing.NAMES.values()]:
        around = briefing.LOCKED.sub(" ", phrase)
        assert not re.search(r"\d|\{\d|\b(?:early|late|on time|no|not)\b", around), phrase
        assert briefing.LOCKED.search(phrase), phrase


@pytest.mark.parametrize(("minutes", "words"), [(-33, "33 min early"), (54.4, "54 min late"),
                                                (0, "on time"), (-0.4, "on time")])
def test_signed_minutes_become_words(minutes, words):
    assert briefing.early_or_late(minutes) == words


# ---- the sheet -----------------------------------------------------------------------------------

def reason(group: str, contribution: float, **facts) -> dict:
    """A reason as reasons.strongest_first gives it."""
    return {"group": group, "effect": "raises" if contribution > 0 else "lowers",
            "contribution": contribution, "facts": facts["facts"]}


def aircraft(contribution: float, leg="in the air, left -4 min vs schedule", largest="+54 min"):
    return reason("the aircraft's previous flights", contribution,
                  facts={LEG: leg, LARGEST: largest})


def ground(contribution: float) -> dict:
    return reason("planned ground time", contribution,
                  facts={"planned ground time (buffer)": "78 min"})


def delays(contribution: float) -> dict:
    return reason("delays already known at the origin", contribution,
                  facts={LATE_SHARE: "20% of 86 departures"})


def weather(contribution: float) -> dict:
    return reason("weather and radar at the destination", contribution, facts={
        "destination TAF: thunderstorm forecast at arrival": "yes",
        "destination METAR: wind": "12 kt, gusts 25 kt",
        "destination METAR: visibility": "2 miles"})


KEY = "2026-02-07|UA|374|ORD|LAX|1440"


def sheet(*why, next_flight=True) -> dict:
    return briefing.fact_sheet(KEY, list(why), next_flight)


def text(*why, risk="low", next_flight=True) -> str:
    """The sentences of the reasons, written by our code."""
    return " ".join(briefing.template(sheet(*why, next_flight=next_flight), risk).values())


STILL_ON_THE_GROUND = aircraft(4.0, "still on the ground, at least 120 min late", "+120 min")


def test_the_whole_sheet():
    """The reasons only: a writer never sees the flight or the prediction."""
    assert sheet(STILL_ON_THE_GROUND, delays(-1.0)) == {
        "reason 1": {"what": "its [aircraft]", "effect": "[raises] the chance", "facts": [
            "it is [still on the ground for its previous flight, at least 120 min late]"]},
        "reason 2": {"link": "on the other hand", "what": "the [delays already known at ORD]",
                     "effect": "[lower] the chance", "facts": [
                         "with [20 % of the 86 departures planned in the last 2 hours already 15 "
                         "or more minutes late]"]}}


def test_the_link_of_each_reason_with_the_one_before():
    def links(*sizes) -> list[str | None]:
        why = [make(size) for make, size in zip((aircraft, delays, ground), sizes, strict=True)]
        return [part.get("link") for part in sheet(*why, next_flight=False).values()]

    assert links(1.0, 0.8, 0.6) == [None, "also", "also"]
    assert links(1.0, 0.8, -0.6) == links(1.0, -0.8, 0.6) == [None, "also", "on the other hand"]
    assert links(1.0, -0.8, -0.6) == [None, "on the other hand", "also"]


@pytest.mark.parametrize(("size", "main", "after_one_name", "after_a_plural"), [
    (1.0, "raises", "raises", "raise"), (-1.0, "lowers", "lowers", "lower")])
def test_the_direction_is_a_locked_word_in_the_right_form(size, main, after_one_name,
                                                          after_a_plural):
    """"The delays also raise", but "the main reason is the delays, which raises"."""
    def effects(*why) -> list[str]:
        return [part["effect"] for part in sheet(*why).values()]

    assert effects(delays(size), weather(0.5 * size)) == [f"[{main}] the chance",
                                                          f"[{after_one_name}] the chance"]
    assert effects(weather(size), delays(0.5 * size)) == [f"[{main}] the chance",
                                                          f"[{after_a_plural}] the chance"]


def test_a_delay_known_twice_is_told_once():
    """The largest delay of the chain is often the one of the previous flight."""
    both = "it is in the air on its previous flight, which left 25 min late"
    assert text(aircraft(-1.0, "in the air, left +25 min vs schedule", "+25 min")).endswith(
        both + ".")
    assert both + ", and the largest delay known on its previous flights is 125 min" in text(
        aircraft(-1.0, "in the air, left +25 min vs schedule", "+125 min"))


def test_a_reason_needs_a_fifth_of_the_strongest():
    assert list(sheet(aircraft(-1.0), ground(0.2))) == ["reason 1", "reason 2"]
    assert list(sheet(aircraft(-1.0), ground(0.19))) == ["reason 1"]


def test_the_other_side_is_told_even_when_it_comes_third():
    """4 sentences: the prediction and the next flight leave room for two reasons."""
    told = sheet(aircraft(-1.0), delays(-0.8), weather(0.5))
    assert [part["what"] for part in told.values()] == ["its [aircraft]", "the [weather at LAX]"]
    assert sheet(aircraft(-1.0), delays(-0.8), ground(-0.5))["reason 2"]["what"] == (
        "the [delays already known at ORD]")


def test_without_a_next_flight_three_reasons_fit():
    """The replay demo does not always know it. The other side then comes last."""
    told = sheet(aircraft(-1.0), weather(0.8), delays(-0.5), next_flight=False)
    assert [part["what"] for part in told.values()] == [
        "its [aircraft]", "the [delays already known at ORD]", "the [weather at LAX]"]
    assert briefing.problem(briefing.template(told, "low"), told, "low") is None


@pytest.mark.parametrize(("leg", "no_ground", "words"), [
    ({LEG: "no valid previous leg (broken link)", LARGEST: "nothing known yet"},
     "the aircraft's last stop is over 4 hours (a night, for example) or under 20 minutes, or its "
     "last flight ends at another airport", "connects"),
    ({"earlier flights of the aircraft": "missing"},
     "the earlier flights of the aircraft are missing", "not known")])
def test_an_unknown_previous_flight_is_not_told_for_two_reasons(leg, no_ground, words):
    """One group raises the chance and the other lowers it: the two sentences would contradict each
    other."""
    told = text(reason("the aircraft's previous flights", 1.0, facts=leg),
                reason("planned ground time", -0.5, facts={"no planned ground time": no_ground}))
    assert told.count(words) == 1 and "ground time" not in told


def test_a_storm_at_both_airports_is_told_for_each():
    """The same words, but not the same fact: with "already said", the second storm was lost."""
    storms = [reason(f"weather and radar at the {side}", size, facts={
        f"{side} METAR: thunderstorm now": "yes"}) for side, size in (("origin", 1.0),
                                                                      ("destination", 0.8))]
    assert text(*storms, risk="alert") == (
        "The main reason is the weather at ORD, with a thunderstorm reported. The weather at LAX "
        "also raises the chance, with a thunderstorm reported.")


NO_REPORT, NO_IMAGE = {"origin METAR": "missing"}, {"origin radar: newest image": "missing"}
WIND = {"origin TAF: wind forecast at departure": "12 kt, no gusts"}


@pytest.mark.parametrize(("facts", "name"), [
    (NO_REPORT, "missing weather data for ORD"), (NO_REPORT | NO_IMAGE,
                                                  "missing weather data for ORD"),
    ({"origin METAR: wind": "not reported"}, "missing weather data for ORD"),
    (NO_REPORT | NO_IMAGE | WIND, "missing weather data for ORD"),       # the wind is not told
    (NO_REPORT | WIND, "weather at ORD"), (WIND, "weather at ORD"),
    ({"origin METAR: thunderstorm now": "no"}, "weather at ORD"),
    ({"origin TAF: age at T_pred": "5.8 h"}, "weather at ORD")])            # no fact is told
def test_missing_data_is_not_called_the_weather(facts, name):
    found = sheet(reason("weather and radar at the origin", 1.0, facts=facts))
    assert found["reason 1"]["what"] == f"the [{name}]"
    ours = briefing.template(found, "alert")
    assert ours["reason 1"].startswith(f"The main reason is the {name}")
    assert briefing.problem(ours, found, "alert") is None


def test_the_phrases_of_missing_data():
    """A new phrase with one of these words would change the name of its reason."""
    assert {phrase for phrase in briefing.PHRASES.values() if briefing.NO_DATA.search(phrase)} == {
        "with [no weather report available]", "with [no weather forecast available]",
        "with [no radar image available]", "with [the newest radar image missing]",
        "with [the {0} not reported]"}


def test_missing_data_cannot_become_the_weather():
    """Nobody may drop the word "missing"."""
    found = sheet(reason("weather and radar at the origin", 1.0, facts=NO_REPORT))
    for name in ("weather at ORD", "weather data for ORD"):
        wrong = {"reason 1": f"The main reason is the {name}, with no weather report available."}
        assert briefing.problem(wrong, found, "alert") is not None


def test_a_reason_without_a_plain_fact_is_told_by_its_name():
    old = reason("weather and radar at the destination", -1.0,
                 facts={"destination TAF: age at T_pred": "5.8 h"})
    assert text(old) == "The main reason is the weather at LAX."
    assert briefing.problem(briefing.template(sheet(old), "low"), sheet(old), "low") is None


def test_without_any_reason_the_sheet_is_empty():
    assert sheet() == {} and briefing.template({}, "low") == {}
    assert briefing.problem({}, {}, "low") is None


# ---- our own sentences ---------------------------------------------------------------------------

@pytest.mark.parametrize(("chance", "risk", "delay", "words"), [
    (0.982, "alert", 140.3, "a 98 % chance of leaving 15 or more minutes late, with a typical "
                            "delay of 140 min"),
    (0.08, "low", -3.4, "an 8 % chance of leaving 15 or more minutes late, with a typical "
                        "departure 3 min early"),
    (0.18, "watch", 0.3, "an 18 % chance of leaving 15 or more minutes late, with a typical "
                         "departure on time"),
    # 45 % of the alerts have a median under 15 minutes: no contradiction, a risk
    (0.31, "alert", 14.4, "a 31 % chance of leaving 15 or more minutes late, even with a typical "
                          "delay of 14 min"),
    (0.52, "alert", 15.2, "a 52 % chance of leaving 15 or more minutes late, with a typical delay "
                          "of 15 min"),
    (1, "alert", 200, "an over 99.9 % chance of leaving 15 or more minutes late, with a typical "
                      "delay of 200 min"),
    (0, "low", -5, "an under 0.1 % chance of leaving 15 or more minutes late, with a typical "
                   "departure 5 min early")])
def test_the_first_sentence(chance, risk, delay, words):
    """It says when the facts were known: the flight may have left since."""
    assert briefing.first_sentence(KEY, chance, risk, delay) == (
        f"Seen 2 hours before departure, UA 374 from ORD to LAX has {words}.")


@pytest.mark.parametrize(("minutes", "words"), [(76.9, "about 77 min late"), (0.4, "on time"),
                                                (-3.4, "about 3 min early")])
def test_the_last_sentence(minutes, words):
    """37 % of the validation flights have no such next flight: nothing is promised."""
    assert briefing.last_sentence(KEY, minutes) == (
        f"If its aircraft leaves LAX again within 4 hours, that next flight is expected to leave "
        f"{words}.")


def test_the_hours_of_our_sentences_are_those_of_the_models():
    """The API runs without config.yaml: a change there must be copied here."""
    cfg = load_config()
    assert cfg["t_pred_hours_before_departure"] == briefing.HOURS_BEFORE
    assert cfg["chain_break_ground_time_hours"] == briefing.CHAIN_BREAK_HOURS


@pytest.mark.parametrize(("chance", "shown"), [(1, 0.9999), (0.99996, 0.9999), (0, 0.0001),
                                               (0.00004, 0.0001), (0.98204, 0.982)])
def test_a_chance_is_never_certain(chance, shown):
    assert briefing.shown_chance(np.float32(chance)) == shown


@pytest.mark.parametrize(("why", "risk", "words"), [
    ((aircraft(-1.0), weather(0.5)), "low",
     "The main reason is its aircraft: it is in the air on its previous flight, which left 4 min "
     "early, and the largest delay known on its previous flights is 54 min. But the weather at LAX "
     "raises the chance, with a thunderstorm forecast at arrival time, and a wind of 12 knots and "
     "gusts of 25 knots reported."),
    # a watch is neither high nor low: the direction is said
    ((ground(-1.0), delays(-0.5)), "watch",
     "The main reason, the planned ground time, lowers the chance, with 78 min planned on the "
     "ground before this flight. The delays already known at ORD also lower the chance, with "),
    # the strongest reason goes against the risk
    ((ground(-1.0), delays(0.9)), "alert",
     "The main reason, the planned ground time, lowers the chance, with 78 min planned on the "
     "ground before this flight. But the delays already known at ORD raise the chance, with ")])
def test_each_reason_says_its_side(why, risk, words):
    assert text(*why, risk=risk).startswith(words)


def test_every_text_of_the_template_passes_the_check():
    groups = (aircraft, ground, delays, weather)
    for makers in itertools.permutations(groups, 3):
        for signs in itertools.product((1, -1), repeat=3):
            why = [make(sign * size) for make, sign, size in zip(makers, signs, (1, 0.7, 0.4),
                                                                 strict=True)]
            for risk, next_flight in itertools.product(("low", "watch", "alert"), (True, False)):
                found = sheet(*why, next_flight=next_flight)
                assert briefing.problem(briefing.template(found, risk), found, risk) is None


# ---- the check -----------------------------------------------------------------------------------

SHEET = sheet(aircraft(-1.0), weather(0.6))
OURS = briefing.template(SHEET, "low")
AIRCRAFT, WEATHER = "reason 1", "reason 2"
IN_THE_AIR = "The main reason is its aircraft: it is in the air on its previous flight, which left "
STORM = "the weather at LAX raises the chance, with a thunderstorm forecast at arrival time"
# rule: (the reason, a good sentence, the same with one mistake, why it is refused)
RULES = {
    "a. a reason tells a fact": (
        AIRCRAFT, IN_THE_AIR + "4 min early.", "The main reason is its aircraft.", "no fact"),
    "a. one sentence for each reason": (
        AIRCRAFT, IN_THE_AIR + "4 min early.",
        "The main reason is its aircraft. It is in the air on its previous flight, which left 4 "
        "min early.", "one sentence"),
    "a. the first reason is the main one": (
        AIRCRAFT, IN_THE_AIR + "4 min early.",
        "Its aircraft lowers the chance: it is in the air on its previous flight, which left 4 min "
        "early.", "the main reason"),
    "a. only the first reason is the main one": (
        WEATHER, f"But {STORM}.", f"The main reason: {STORM}.", "'main'"),
    "b. another number": (
        AIRCRAFT, IN_THE_AIR + "4 min early.", IN_THE_AIR + "5 min early.", "'5'"),
    "b. a number of another reason": (
        AIRCRAFT, IN_THE_AIR + "4 min early.", IN_THE_AIR + "25 min early.", "'25'"),
    "b. a number of another fact of the same reason": (
        AIRCRAFT, IN_THE_AIR + "4 min early.", IN_THE_AIR + "54 min early.", "'54'"),
    "b. another unit": (
        AIRCRAFT, IN_THE_AIR + "4 min early.", IN_THE_AIR + "4 hours early.", "'4'"),
    "b. a number in letters": (
        WEATHER, f"But {STORM}.", f"But {STORM}, and one more.", "'one'"),
    "b. on time is a value too": (
        AIRCRAFT, IN_THE_AIR + "4 min early.", IN_THE_AIR + "4 min early, and it is on time.",
        "'on time'"),
    "b. a number moved to another flight": (
        AIRCRAFT, IN_THE_AIR + "4 min early.",
        "The main reason is its aircraft: it is in the air on its previous flight, and this flight "
        "left 4 min early.", "'4'"),
    "b. a number before its flight": (
        AIRCRAFT, IN_THE_AIR + "4 min early.",
        "The main reason is its aircraft: this flight left 4 min early and its previous flight is "
        "in the air.", "'4'"),
    "b. another flight in the same case": (
        AIRCRAFT, IN_THE_AIR + "4 min early.",
        IN_THE_AIR + "4 min early, and so has this flight.", "another flight"),
    "c. early and late": (
        AIRCRAFT, IN_THE_AIR + "4 min early.", IN_THE_AIR + "4 min late.", "'4'"),
    "c. raises and lowers": (
        WEATHER, f"On the other hand, {STORM}.",
        f"On the other hand, {STORM.replace('raises', 'lowers')}.", "'lowers'"),
    "c. the form of the verb": (
        WEATHER, f"On the other hand, {STORM}.",
        f"On the other hand, {STORM.replace('raises', 'raise')}.", "'raise'"),
    "c. another verb": (
        WEATHER, f"On the other hand, {STORM}.",
        f"On the other hand, {STORM.replace('raises', 'increases')}.", "'increases'"),
    "c. also, for a reason that goes the other way": (
        WEATHER, f"On the other hand, {STORM}.", f"{STORM.replace('raises', 'also raises')}.",
        "'also'"),
    "c. as well, for a reason that goes the other way": (
        WEATHER, f"But {STORM}.", f"{STORM.replace('chance', 'chance as well')}.", "'as well'"),
    "c. a second reason always says its direction": (
        WEATHER, f"But {STORM}.", "Another reason is the weather at LAX, with a thunderstorm "
                                  "forecast at arrival time.", "say 'raises'"),
    "c. a negation": (
        WEATHER, f"However, {STORM}.",
        f"However, {STORM.replace('a thunderstorm', 'no thunderstorm')}.", "'no'"),
    "d. an airport": (WEATHER, f"But {STORM}.", f"But {STORM.replace('LAX', 'ORD')}.", "'weather'"),
    "d. an airport that is not said": (
        WEATHER, f"But {STORM}.", f"But {STORM.replace(' at LAX', '')}.", "'weather'"),
    "d. an airline, even one that looks like a word": (
        AIRCRAFT, IN_THE_AIR + "4 min early.",
        (IN_THE_AIR + "4 min early.").replace("its aircraft", "its AS aircraft"), "'AS'"),
    "d. the weather": (WEATHER, f"But {STORM}.", f"But {STORM}, and snow.", "'snow'"),
    "d. a cause": (
        AIRCRAFT, IN_THE_AIR + "4 min early.", IN_THE_AIR + "4 min early because of its crew.",
        "'crew'"),
    "d. a promise": (WEATHER, f"But {STORM}.", f"But {STORM}: it will be late.", "'will'"),
    "d. a sign of a web page": (WEATHER, f"But {STORM}.", f"_But_ {STORM}.", "plain signs"),
    "d. the reason must be named": (
        WEATHER, f"But {STORM}.", "Another reason raises the chance, with a thunderstorm forecast "
                                  "at arrival time.", "say 'weather at LAX'")}


def checked(name: str, sentence: str, risk: str = "low") -> str | None:
    """The check on our sentences with one of them replaced."""
    return briefing.problem(OURS | {name: sentence}, SHEET, risk)


@pytest.mark.parametrize("rule", RULES)
def test_a_good_and_a_bad_sentence(rule):
    name, good, bad, why = RULES[rule]
    assert checked(name, good) is None
    refused = checked(name, bad)
    assert refused is not None and refused.startswith(f"{name}: ") and why in refused


def refusal(found: dict, sentence: str, risk: str = "alert") -> str | None:
    """The check on a sentence about the only reason of a sheet."""
    return briefing.problem({"reason 1": sentence}, found, risk)


def test_a_direction_may_be_left_out_only_when_the_risk_implies_it():
    """The main reason of an alert raises the chance, that of a low risk lowers it."""
    sentence = IN_THE_AIR + "4 min early."
    assert checked(AIRCRAFT, sentence, risk="low") is None
    for risk in ("watch", "alert"):
        assert "say 'lowers'" in checked(AIRCRAFT, sentence, risk=risk)
    # the second reason goes the way of the risk too, and must still say it
    found = sheet(aircraft(-1.0), delays(-0.6))
    ours = briefing.template(found, "low")
    silent = ours["reason 2"].replace(" also lower the chance", "")
    assert ours["reason 2"] != silent
    assert "say 'lower'" in briefing.problem(ours | {"reason 2": silent}, found, "low")


@pytest.mark.parametrize(("link", "same_way"), [
    *[(link, True) for link in ("Similarly, X", "Likewise, X", "X also", "X, as well,")],
    *[(link, False) for link in (
        "But X", "However, X", "Although X", "Though X", "Whereas X", "Conversely, X",
        "In contrast, X", "Despite this, X", "Nevertheless, X", "On the other hand, X")]])
def test_a_link_with_the_reason_before_must_be_right(link, same_way):
    """The LLM wrote "also" for a reason that goes the other way, and "On the other hand" is as
    wrong for one that goes the same way."""
    for size, right in ((0.6, same_way), (-0.6, not same_way)):
        found = sheet(aircraft(1.0), ground(size))
        verb = "raises" if size > 0 else "lowers"
        said = (f"{link.replace('X', 'the planned ground time')} {verb} the chance, with 78 min "
                "planned on the ground before this flight.")
        refused = briefing.problem(briefing.template(found, "alert") | {"reason 2": said}, found,
                                   "alert")
        assert (refused is None) == right and (right or "wrong link" in refused), said


def test_a_number_stays_with_its_flight():
    """Each of these two sentences gives this flight a delay of the previous one."""
    late = sheet(aircraft(1.0, "in the air, left +45 min vs schedule", "+45 min"))
    start = "The main reason is its aircraft: it is in the air on its previous flight, "
    assert refusal(late, start + "which left 45 min late.") is None
    assert refusal(late, start + "which had already left 45 min late.") is None
    assert "'45'" in refusal(late, start + "and this flight left 45 min late.")
    ground_late = sheet(STILL_ON_THE_GROUND)
    start = ("The main reason is its aircraft: it is still on the ground for its previous flight, "
             "at least 120 min late")
    assert refusal(ground_late, start + ".") is None
    assert "another flight" in refusal(ground_late, start + ", and so is this flight.")


def test_a_fact_cannot_be_given_to_the_aircraft():
    """The words of the name ("ground", "delays"), or "so is", would tell another fact."""
    for why, sentence, more in (
            (ground(1.0), "The main reason is the planned ground time, with 78 min planned on the "
                          "ground before this flight", ", and its aircraft is still on the ground"),
            (delays(1.0), "The main reason is the delays already known at ORD, with 20 % of the 86 "
                          "departures planned in the last 2 hours already 15 or more minutes late",
             ", and its aircraft already has delays"),
            (delays(1.0), "The main reason is the delays already known at ORD, with 20 % of the 86 "
                          "departures planned in the last 2 hours already 15 or more minutes late",
             ", and so is its aircraft"),
            (delays(1.0), "The main reason is the delays already known at ORD, with 20 % of the 86 "
                          "departures planned in the last 2 hours already 15 or more minutes late",
             ", and it is too")):
        assert refusal(sheet(why), sentence + ".") is None
        assert refusal(sheet(why), sentence + more + ".") is not None


def test_the_aircraft_may_own_its_flight():
    assert checked(AIRCRAFT, "The main reason is the aircraft's previous flight, which left 4 min "
                             "early.") is None


def test_a_landed_flight_told_with_or_without_commas():
    """An LLM drops the commas of "landed, 33 min early, after": the fact is the same. Its two
    delays cannot be exchanged."""
    landed = sheet(aircraft(-1.0, "arrived, -33 min vs schedule (left +5 min)", "+5 min"))
    start = "The main reason is its aircraft: its previous flight "
    for words, good in (("has already landed, 33 min early, after it left 5 min late.", True),
                        ("has already landed 33 min early after it left 5 min late.", True),
                        ("has already landed 5 min late after it left 33 min early.", False),
                        ("left 5 min late and has already landed 33 min early.", False),
                        ("has already landed, 33 min early, after this flight left 5 min late.",
                         False)):
        assert (refusal(landed, start + words, "low") is None) == good, words


@pytest.mark.parametrize("names", [[], [AIRCRAFT], [WEATHER, AIRCRAFT],
                                   [AIRCRAFT, WEATHER, "reason 3"]])
def test_there_is_one_sentence_for_each_reason_in_the_order_of_the_sheet(names):
    wrong = briefing.problem({name: OURS.get(name, "x") for name in names}, SHEET, "low")
    assert wrong is not None and "one sentence for each reason" in wrong


def test_the_ordinary_words_are_harmless():
    assert not briefing.ORDINARY & {
        "no", "not", "never", "will", "late", "early", "over", "under", "more", "less", "nearly",
        "about", "after", "before", "up", "one", "two", "half", "another", "other", "time", "crew",
        "snow", "strike", "flight", "aircraft", "main", "so", "too"}


def test_a_strange_text_is_refused_at_once():
    """40 apostrophes in a row took 2 seconds, and every other request waited."""
    start = time.perf_counter()
    assert "400 characters" in checked(AIRCRAFT, "'" * 10_000)
    assert checked(AIRCRAFT, IN_THE_AIR + "4 min early" + " " * 400 + ".") is not None
    for sign in ("'", " '", "a'", ", ", "it ", "1.", "-"):
        for before in ("", "its previous flight", "previous flight, which "):
            assert checked(AIRCRAFT, (before + sign * 400)[:400]) is not None
            # the patterns alone, without the limit of 400 characters
            for fact in SHEET[AIRCRAFT]["facts"]:
                assert not briefing.finder(fact).search(before + sign * 10_000)
    assert time.perf_counter() - start < 2


# ---- the mistakes of measure 2 -------------------------------------------------------------------

def test_each_kind_of_mistake_changes_one_sentence_and_is_refused():
    for seed in range(200):
        found = text_quality.with_mistakes(OURS, random.Random(seed))
        assert set(found) == {
            "a changed number", "a number taken from another reason",
            "a number taken from the same reason", "a number moved to another flight",
            "early and late swapped", "raises and lowers swapped", "a verb in the wrong form",
            "also, for the other side", "an invented cause"}
        for kind, wrong in found.items():
            assert sum(OURS[name] != wrong[name] for name in OURS) == 1, kind
            assert briefing.problem(wrong, SHEET, "low") is not None, (kind, wrong)
    counted = text_quality.refused_mistakes([(OURS, SHEET, "low")] * 5)
    assert counted["mistakes"].eq(5).all() and counted["percent"].eq(100).all()


def test_a_wrong_contrast_is_a_mistake_too():
    found = sheet(aircraft(-1.0), delays(-0.6))
    ours = briefing.template(found, "low")
    wrong = text_quality.with_mistakes(ours, random.Random(0))["but, for the same side"]
    assert ours["reason 2"].startswith("The delays already known at ORD also lower the chance, ")
    assert wrong["reason 2"].startswith("But the delays already known at ORD lower the chance, ")
    assert "'But' is a wrong link" in briefing.problem(wrong, found, "low")


@pytest.mark.parametrize(("why", "good", "bad"), [
    (aircraft(1.0, "in the air, left +45 min vs schedule", "+45 min"), ", which left",
     ", and this flight left"),
    (aircraft(1.0, "arrived, +33 min vs schedule (left +45 min)", "+45 min"), "after it left",
     "after this flight left"),
    (STILL_ON_THE_GROUND, "120 min late", "120 min late, and so is this flight"),
    (aircraft(1.0, "not due yet"), "on its previous flights is", "on this flight is"),
    (ground(1.0), "before this flight", "before its previous flight"),
    (reason("airline and route", 1.0, facts={"distance": "1,744 miles"}), "it covers",
     "its previous flight covers")])
def test_a_number_can_move_to_another_flight(why, good, bad):
    """The mistake is the one described, for every fact that ties a number to a flight."""
    found = sheet(why)
    ours = briefing.template(found, "alert")
    wrong = text_quality.with_mistakes(ours, random.Random(0))["a number moved to another flight"]
    assert wrong["reason 1"] == ours["reason 1"].replace(good, bad) != ours["reason 1"]
    assert briefing.problem(wrong, found, "alert") is not None


def test_a_mistake_that_a_text_cannot_have_is_not_counted():
    found = sheet(reason("the aircraft's previous flights", 1.0, facts={
        LEG: "no valid previous leg (broken link)"}))
    ours = briefing.template(found, "alert")
    assert list(text_quality.with_mistakes(ours, random.Random(0))) == ["an invented cause"]
