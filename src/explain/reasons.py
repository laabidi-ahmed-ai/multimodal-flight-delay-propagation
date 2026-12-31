"""Why the chance of 15+ minutes late is high or low: the reasons of one prediction.

They explain XGBoost (its late15 model), one half of the production average. The fusion, the other
half, is not explained. XGBoost computes the contribution of each input itself (pred_contribs=True:
the SHAP values of its trees), so no other package is needed:

    log-odds of the flight = base (the average training flight) + one contribution per input

Nobody can read 81 contributions. Every input is in one of the 8 GROUPS, and the contribution of a
group is the sum of those of its inputs. Next to it come the facts that push the same way, written
from the values the model read. The temperature and the kind of precipitation, for example, are
only in the sentences read by the fusion: they are never given as a reason.

A reason is what moved the model, not a proven cause of a delay. A source that was not there is one
fact, "missing": the model reacts to its absence, which says nothing about the weather.
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass

import pandas as pd
import xgboost as xgb

from src.features.rotation import MIN_GROUND_MIN
from src.models import data, demo_data
from src.transform.crop_radar import NO_ECHO_DBZ

BASE = "base"                # the last column of contributions()
MAX_FACTS = 3                # facts given with each group ...
MIN_FACT_WEIGHT = 0.2        # ... if they weigh at least this share of its strongest one
MODELS_APART = 0.2           # a larger gap between the two chances gets a warning
CHAIN_BREAK_HOURS = 4        # config.yaml chain_break_ground_time_hours, as the models were trained
SIDES = {"o": ("origin", "departure"), "d": ("destination", "arrival")}
MISSING = "missing"
UNSEEN = "never seen in training"          # the model reads it as an empty value

GROUPS: dict[str, tuple[str, ...]] = {
    "the aircraft's previous flights": (
        "x_has_prev", "x_prev_status", "x_prev_dep_delay", "x_prev_arr_delay",
        "x_prev_known_min_delay", "x_chain_leg_number", "x_chain_hours",
        "x_chain_max_known_delay"),
    "planned ground time": ("x_buffer_min",),
    "delays already known at the origin": ("x_net_late_share",),
    # x_net_n_flights counts scheduled departures: its contribution follows the hour of the day,
    # not the delays
    "traffic": ("x_net_n_flights", "x_traffic_origin_dep_1h", "x_traffic_origin_dep_3h",
                "x_traffic_dest_arr_1h"),
    "weather and radar at the origin": tuple(c for c in data.FEATURES if c.startswith("x_o_")),
    "weather and radar at the destination": tuple(c for c in data.FEATURES
                                                  if c.startswith("x_d_")),
    "date and time": ("x_dep_hour_local", "x_weekday", "x_month", "x_days_to_holiday",
                      "x_is_holiday"),
    "airline and route": ("x_airline", "x_origin", "x_dest", "x_crs_elapsed_min", "x_distance"),
}
GROUP_OF = {name: group for group, names in GROUPS.items() for name in names}


# ---- contributions -------------------------------------------------------------------------------

def contributions(model: xgb.Booster, rows: pd.DataFrame) -> pd.DataFrame:
    """One line per flight: what each input of the model adds to its raw prediction (log-odds for
    late15), then the base. The sum of a line is the raw prediction. `rows` = the inputs of the
    model, in its order, with the training categories (data.apply_categories)."""
    table = model.predict(xgb.DMatrix(rows, enable_categorical=True), pred_contribs=True)
    return pd.DataFrame(table.astype("float64"), columns=[*rows.columns, BASE], index=rows.index)


def group_totals(table: pd.DataFrame) -> pd.DataFrame:
    """One line per flight, one column per group: the sum of the contributions of its inputs."""
    return pd.DataFrame({group: table[[name for name in names if name in table]].sum(axis=1)
                         for group, names in GROUPS.items()})


# ---- the facts, in words -------------------------------------------------------------------------

@dataclass(frozen=True)
class Fact:
    """Something the model read, in words, and the inputs that hold it."""
    label: str
    value: str
    inputs: tuple[str, ...]


def words(value, template: str, empty: str) -> str:
    """A number in words: 800 -> '800 ft'; `empty` when there is no value."""
    return empty if pd.isna(value) else template.format(value)


def yes_no(flag) -> str:
    return words(flag, "yes" if flag else "no", "unknown")


def level(value) -> str:
    """A text input. Its value is empty when training never had it (data.apply_categories)."""
    return words(value, "{}", UNSEEN)


def wind(speed, gust) -> str:
    return words(speed, "{:.0f} kt, " + words(gust, "gusts {:.0f} kt", "no gusts"), "not reported")


def forecast_wind(speed, gust, strongest) -> str:
    """The wind of the main forecast, with its own gust. `strongest` is the largest gust of every
    forecast in force: when it is larger, it comes from a temporary one (TEMPO or PROB)."""
    main = wind(speed, gust)
    if pd.isna(strongest) or strongest <= gust:
        return main
    return f"{main}; gusts up to {strongest:.0f} kt in a temporary forecast"


def ground_time(row: pd.Series, known: dict[str, str]) -> tuple[str, str]:
    """(label, value) of the planned ground time, or why the model has none."""
    label = "planned ground time (buffer)"
    if pd.notna(row["x_buffer_min"]):
        return label, known[label]
    if row["x_prev_status"] == "broken link":
        # the model reads one status for all these cases: it cannot tell them apart
        return ("no planned ground time",
                f"the aircraft's last stop is over {CHAIN_BREAK_HOURS} hours (a night, for example)"
                f" or under {MIN_GROUND_MIN} minutes, or its last flight ends at another airport")
    return "no planned ground time", f"the earlier flights of the aircraft are {MISSING}"


def holiday(days: float) -> str:
    """The signed distance to the nearest major holiday, which stops at 7 days."""
    if abs(days) >= 7:
        return "7 days away or more"
    if days == 0:
        return "today"
    count = f"{abs(days):.0f} day{'s' if abs(days) > 1 else ''}"
    return f"in {count}" if days < 0 else f"{count} ago"


def rotation_facts(row: pd.Series, known: dict[str, str]) -> list[Fact]:
    """The earlier flights of the aircraft. Without any, the other inputs say "leg 1, 0 h", which
    is not a fact."""
    names = GROUPS["the aircraft's previous flights"]
    if pd.isna(row["x_prev_status"]) or row["x_prev_status"] == "no previous leg":
        return [Fact("earlier flights of the aircraft", MISSING, names)]
    return [Fact(label, known[label], inputs) for label, inputs in (
                ("previous leg of the aircraft", names[:5]),
                ("position in the aircraft's chain", ("x_chain_leg_number",)),
                ("largest delay known on the chain", ("x_chain_max_known_delay",)))
            ] + [Fact("time from the chain's first scheduled departure to this one",
                      f"{row['x_chain_hours']:.1f} h", ("x_chain_hours",))]


def flight_facts(row: pd.Series, known: dict[str, str]) -> list[Fact]:
    """The ground time, the state of the airports, the date and the route."""
    late, hour = "origin: departures already known 15+ min late", f"{row['x_dep_hour_local']:02.0f}"
    lines = [
        (*ground_time(row, known), "x_buffer_min"),
        (late, known[late], "x_net_late_share"),
        *[(label, words(row[name], "{:.0f}", "unknown"), name) for label, name in (
            ("origin: departures scheduled in the 2 hours before T_pred", "x_net_n_flights"),
            ("origin: departures scheduled in the hour of this departure",
             "x_traffic_origin_dep_1h"),
            ("origin: departures scheduled from the hour before this departure to the hour after",
             "x_traffic_origin_dep_3h"),
            ("destination: arrivals scheduled in the hour of this arrival",
             "x_traffic_dest_arr_1h"))],
        ("departure hour", f"{hour}:00 to {hour}:59, local time", "x_dep_hour_local"),
        ("day of the week", calendar.day_name[int(row["x_weekday"])], "x_weekday"),
        ("month", calendar.month_name[int(row["x_month"])], "x_month"),
        ("nearest major holiday", holiday(row["x_days_to_holiday"]),
         "x_days_to_holiday", "x_is_holiday"),
        ("airline", level(row["x_airline"]), "x_airline"),
        ("origin airport", level(row["x_origin"]), "x_origin"),
        ("destination airport", level(row["x_dest"]), "x_dest"),
        ("scheduled duration", words(row["x_crs_elapsed_min"], "{:.0f} min", "unknown"),
         "x_crs_elapsed_min"),
        ("distance", words(row["x_distance"], "{:,.0f} miles", "unknown"), "x_distance")]
    return [Fact(label, value, tuple(inputs)) for label, value, *inputs in lines]


def metar_lines(v: dict, _moment: str) -> list[tuple]:
    """(what, value in words, inputs) of a weather report. Nothing when there is no report."""
    if not v["ok"]:
        return []
    return [
        ("thunderstorm now", yes_no(v["ts_weather"]), "ts_weather"),
        ("thunderstorm in the remarks", yes_no(v["ts_remarks"]), "ts_remarks"),
        ("precipitation now", yes_no(v["precip"]), "precip"),
        ("wind", wind(v["wind_kt"], v["gust_kt"]), "wind_kt", "gust_kt"),
        ("visibility", words(v["vis_sm"], "{:g} miles", "not reported"), "vis_sm"),
        ("ceiling", words(v["ceiling_ft"], "{:,.0f} ft", "none"), "ceiling_ft"),
        ("special report", yes_no(v["is_special"]), "is_special"),
        ("station needs maintenance", yes_no(v["maintenance"]), "maintenance"),
        ("age at T_pred", words(v["age_min"], "{:.0f} min", "unknown"), "ok", "age_min")]


def taf_lines(v: dict, moment: str) -> list[tuple]:
    """The same for a forecast, at the scheduled departure (origin) or arrival (destination)."""
    if not v["covered"]:
        return []
    # "P6SM" (more than 6 miles) is read as 6, the highest value of a US forecast
    visibility = "{:g} miles or more" if v["vis_min"] >= 6 else "{:g} miles"
    return [
        (f"thunderstorm forecast at {moment}", yes_no(v["ts"]), "ts", "ts_temp_only",
         "ts_max_prob"),
        (f"precipitation forecast at {moment}", yes_no(v["precip"]), "precip"),
        (f"wind forecast at {moment}", forecast_wind(v["wind_kt"], v["gust_kt"], v["gust_max"]),
         "wind_kt", "gust_kt", "gust_max"),
        (f"lowest visibility forecast at {moment}", words(v["vis_min"], visibility, "not given"),
         "vis_sm", "vis_min"),
        (f"lowest ceiling forecast at {moment}", words(v["ceiling_min"], "{:,.0f} ft", "none"),
         "ceiling_ft", "ceiling_min"),
        ("kind of forecast", level(v["kind"]), "kind"),
        ("age at T_pred", words(v["age_h"], "{:.1f} h", "unknown"), "covered", "age_h")]


def radar_lines(v: dict, _moment: str) -> list[tuple]:
    """The same for the radar images. Every number but the trend comes from the newest one."""
    if not v["n_frames"]:
        return []
    if pd.isna(v["share_ge40"]):
        return [("newest image", MISSING, *v)]
    echo = "none" if v["max_dbz_near"] == NO_ECHO_DBZ else "{:.0f} dBZ"
    strongest = round(v["max_dbz_near"], 0) + 0.0                 # + 0.0: never "-0 dBZ" ...
    change = round(v["trend_ge40"], 2) + 0.0                      # ... or "-0.00 points"
    return [
        ("share of the crop at 40+ dBZ", f"{v['share_ge40']:.2f} %", "share_ge40"),
        ("share of the crop at 20+ dBZ", f"{v['share_ge20']:.2f} %", "share_ge20"),
        ("strongest echo near the airport", words(strongest, echo, "unknown"), "max_dbz_near"),
        ("change of the 40+ dBZ share in 2 hours",
         words(change, "{:+.2f} points", "unknown (the oldest image is missing)"), "trend_ge40"),
        ("images", f"{v['n_frames']:.0f} of 3", "n_frames")]


def weather_facts(row: pd.Series, letter: str) -> list[Fact]:
    """The weather of one airport (letter o or d). A source without data is one fact, "missing":
    its empty inputs must never read as "no storm"."""
    side, moment = SIDES[letter]
    out = []
    for source, lines_of in (("METAR", metar_lines), ("TAF", taf_lines), ("radar", radar_lines)):
        prefix = f"x_{letter}_{source.lower()}_"
        values = {name.removeprefix(prefix): row[name] for name in data.FEATURES
                  if name.startswith(prefix)}
        lines = lines_of(values, moment) or [(None, MISSING, *values)]
        out += [Fact(f"{side} {source}" + (f": {what}" if what else ""), value,
                     tuple(prefix + name for name in names)) for what, value, *names in lines]
    return out


def facts(row: pd.Series) -> list[Fact]:
    """Every fact of one flight, from the row the model read. Each input is behind exactly one of
    them. The words of the replay demo (demo_data.known_inputs) are kept where they exist."""
    known = dict(demo_data.known_inputs(row))
    return [*rotation_facts(row, known), *flight_facts(row, known), *weather_facts(row, "o"),
            *weather_facts(row, "d")]


# ---- the reasons ---------------------------------------------------------------------------------

def strongest_first(row: pd.Series, table: pd.DataFrame) -> list[dict]:
    """The reasons of one flight: the groups that moved its chance, strongest first.

    `row` = the inputs the model read, `table` = its line of contributions(). Each reason has its
    group, raises / lowers (against the average training flight), its contribution and its main
    facts, strongest first. A fact that pulls the other way, or weighs almost nothing next to the
    strongest one, is left out: it would read as a false reason.
    """
    weight = table.iloc[0].to_dict()
    found = {group: [] for group in GROUPS}             # {group: [(what it adds, fact)]}
    for fact in facts(row):
        adds = sum(weight.get(name, 0.0) for name in fact.inputs)
        found[GROUP_OF[fact.inputs[0]]].append((adds, fact))
    # each input is behind one fact, so the facts of a group add up to its contribution
    totals = {group: sum(adds for adds, _ in pairs) for group, pairs in found.items()}
    out = []
    for group in sorted(totals, key=lambda group: abs(totals[group]), reverse=True):
        total = totals[group]
        if round(total, 3) == 0:                        # this group did not move the model
            continue
        same_way = sorted(((abs(adds), fact) for adds, fact in found[group] if adds * total > 0),
                          key=lambda pair: pair[0], reverse=True)
        out.append({"group": group, "effect": "raises" if total > 0 else "lowers",
                    "contribution": round(total, 3),
                    "facts": {fact.label: fact.value for size, fact in same_way[:MAX_FACTS]
                              if size >= MIN_FACT_WEIGHT * same_way[0][0]}})
    return out


def disagreement(xgboost: float, fusion: float) -> str | None:
    """A warning when the two models see a different risk: the reasons explain only the first."""
    if abs(xgboost - fusion) <= MODELS_APART:
        return None
    return (f"The two models disagree on this flight: XGBoost says {demo_data.chance_text(xgboost)}"
            f", the fusion {demo_data.chance_text(fusion)}. The reasons explain XGBoost only.")
