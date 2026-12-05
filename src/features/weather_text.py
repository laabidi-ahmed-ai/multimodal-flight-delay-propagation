"""METAR / TAF as text for the Phase 3 text model.

Text forms of the same report / forecast:
- raw: the coded text as published (for a TAF, the groups in force at the target time, base
  group first);
- decoded: one plain-English sentence per report / group from a fixed template: the Silver
  parsed fields plus, read from the code, the present-weather groups and the METAR temperature
  (Silver keeps one precipitation flag and no temperature; docs/project_plan.md §23). Remarks
  (except the thunderstorm hint) and pressure are not decoded;
- raw_stripped: the raw text without station id and times, because the tabular inputs already
  know where and when (remarks stay, so a remark can still hold a time).
The parsed numbers themselves are the Gold x_ columns.

NaN meanings: gust NaN = no gust and ceiling NaN = no ceiling (said in the sentence); wind /
visibility NaN = not reported (left out). In a TEMPO / PROB group NaN means "as in the base
group" and is left out. No file is read here.
"""
from __future__ import annotations

import math
import re

# ---- present-weather groups ("-TSRA", "+SN", "VCSH", "FZFG", "BR" ...) -------------------------

INTENSITY = {"-": "light", "+": "heavy", "VC": "in the vicinity"}
DESCRIPTOR = {"MI": "shallow", "PR": "partial", "BC": "patches of", "DR": "low drifting",
              "BL": "blowing", "SH": "showers", "TS": "thunderstorm", "FZ": "freezing"}
PHENOMENON = {"DZ": "drizzle", "RA": "rain", "SN": "snow", "SG": "snow grains",
              "IC": "ice crystals", "PL": "ice pellets", "GR": "hail", "GS": "small hail",
              "UP": "unknown precipitation", "BR": "mist", "FG": "fog", "FU": "smoke",
              "VA": "volcanic ash", "DU": "dust", "SA": "sand", "HZ": "haze", "PY": "spray",
              "PO": "dust whirls", "SQ": "squalls", "FC": "funnel cloud", "SS": "sandstorm",
              "DS": "duststorm"}
_PHEN = "|".join(PHENOMENON)
WEATHER_GROUP = re.compile(rf"^(?P<int>-|\+|VC)?(?P<desc>MI|PR|BC|DR|BL|SH|TS|FZ)?"
                           rf"(?P<phen>(?:{_PHEN})*)$")


def weather_words(group: str) -> str | None:
    """One present-weather group -> words ('-TSRA' -> 'light thunderstorm with rain',
    'FZFG' -> 'freezing fog', 'VCSH' -> 'showers in the vicinity', 'NSW' -> 'no significant
    weather'). None when the token is not a weather group (e.g. 'FEW040', 'A3002', 'RMK')."""
    if group == "NSW":
        return "no significant weather"
    match = WEATHER_GROUP.match(group)
    if not match or not (match["desc"] or match["phen"]):
        return None
    phen = [PHENOMENON[match["phen"][i:i + 2]] for i in range(0, len(match["phen"]), 2)]
    desc, intensity = match["desc"], match["int"]
    if desc == "TS":
        core = "thunderstorm" + (" with " + " and ".join(phen) if phen else "")
    elif desc == "SH":
        core = (" and ".join(phen) + " showers") if phen else "showers"
    elif desc:
        core = DESCRIPTOR[desc] + (" " + " and ".join(phen) if phen else "")
    else:
        core = " and ".join(phen)
    if intensity == "VC":
        return core + " in the vicinity"
    return (INTENSITY[intensity] + " " + core) if intensity else core


def weather_groups(text: str) -> list[str]:
    """The words of every present-weather group in the main body of a coded text (a METAR's
    remarks after 'RMK' are not read: they repeat or comment the body)."""
    body = text.split(" RMK", 1)[0]
    out = []
    for token in body.split():
        words = weather_words(token)
        if words:
            out.append(words)
    return out


TEMPERATURE_GROUP = re.compile(r"(?:^|\s)(M?\d{2})/(M?\d{2})?(?=\s|$)")


def metar_temperature(text: str) -> float | None:
    """Air temperature (deg C) of the temperature / dew point group of a METAR's main body
    ('01/M01' -> 1.0, 'M05/M08' -> -5.0, 'M02/' -> -2.0); None when there is no such group.
    M = minus. The remarks (after 'RMK') are not read."""
    match = TEMPERATURE_GROUP.search(text.split(" RMK", 1)[0])
    if not match:
        return None
    value = match.group(1)
    return -float(value[1:]) if value.startswith("M") else float(value)


# ---- numbers -> words ---------------------------------------------------------------------------

def _given(value) -> bool:
    return value is not None and not (isinstance(value, float) and math.isnan(value))


def _number(value: float) -> str:
    """12.0 -> '12', 0.25 -> '0.25', 1200.0 -> '1,200'."""
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:g}"


def _wind(speed, gust, direction=None, variable=False) -> str | None:
    if not _given(speed):
        return None
    if speed == 0:
        return "calm wind"
    where = ("variable " if variable else
             f"from {_number(direction)} degrees " if _given(direction) else "")
    text = f"wind {where}at {_number(speed)} knots"
    return text + (f", gusting {_number(gust)} knots" if _given(gust) else "")


def _visibility(vis, plus=False) -> str | None:
    if not _given(vis):
        return None
    return f"visibility {'more than ' if plus else ''}{_number(vis)} miles"


def _ceiling(ceiling, say_none: bool) -> str | None:
    if _given(ceiling):
        return f"ceiling {_number(ceiling)} feet"
    return "no ceiling" if say_none else None


def _sentence(parts: list[str | None]) -> str:
    words = [p for p in parts if p]
    if not words:
        return ""
    text = ", ".join(words)
    return text[0].upper() + text[1:] + "."


# ---- METAR --------------------------------------------------------------------------------------

def metar_sentence(report: dict) -> str:
    """The decoded sentence of one METAR from its Silver fields (wind_kt, gust_kt, vis_sm,
    ceiling_ft, ts_in_weather, ts_in_remarks, precip, is_special, maintenance), the weather
    groups and the temperature of its text (`metar`)."""
    text = report.get("metar") or ""
    weather = weather_groups(text)
    temperature = metar_temperature(text)
    parts = [_wind(report.get("wind_kt"), report.get("gust_kt")),
             _visibility(report.get("vis_sm")),
             _ceiling(report.get("ceiling_ft"), say_none=True),
             None if temperature is None else f"temperature {_number(temperature)} degrees C"]
    sentences = [_sentence(parts)]
    if weather:
        sentences.append(_sentence(["weather: " + "; ".join(weather)]))
    elif report.get("precip"):
        sentences.append("Precipitation.")
    if report.get("ts_in_weather") and not any("thunderstorm" in w for w in weather):
        sentences.append("Thunderstorm at the airport.")
    if report.get("ts_in_remarks"):
        sentences.append("Thunderstorm mentioned in the remarks.")
    if report.get("is_special"):
        sentences.append("Special report.")
    if report.get("maintenance"):
        sentences.append("Station needs maintenance.")
    return " ".join(s for s in sentences if s)


# ---- TAF ----------------------------------------------------------------------------------------

def _taf_lead(group: dict) -> str:
    if group.get("is_base"):
        return "Forecast"
    if group.get("is_tempo"):
        return "Temporarily"
    prob = group.get("prob")
    return f"{_number(prob)} percent chance" if _given(prob) else "Possibly"


def taf_group_sentence(group: dict) -> str:
    """One TAF group -> 'Forecast: wind from 90 degrees at 5 knots, visibility more than 6
    miles, no ceiling.' Base groups say 'no ceiling' when none is given; TEMPO / PROB groups
    leave out what they do not change (NaN = as in the base group)."""
    base = bool(group.get("is_base"))
    weather = weather_groups(group.get("raw") or "")
    parts = [_wind(group.get("wind_kt"), group.get("gust_kt"), group.get("wind_dir"),
                   bool(group.get("wind_vrb"))),
             _visibility(group.get("vis_sm"), bool(group.get("vis_plus"))),
             _ceiling(group.get("ceiling_ft"), say_none=base)]
    if weather:
        parts.append("; ".join(weather))
    elif group.get("ts"):
        parts.append("thunderstorm")
    elif group.get("precip"):
        parts.append("precipitation")
    body = ", ".join(p for p in parts if p) or "no change given"
    return f"{_taf_lead(group)}: {body}."


def taf_sentence(groups: list[dict]) -> str:
    """The decoded text of the groups in force (already in order: base first)."""
    return " ".join(taf_group_sentence(g) for g in groups)


def taf_raw(groups: list[dict]) -> str:
    """The coded text of the groups in force, in the same order."""
    return " ".join((g.get("raw") or "").strip() for g in groups).strip()


# ---- raw text without station and times (raw_stripped) ------------------------------------------

METAR_STATION_TIME = r"^(?:(?P<kind>METAR|SPECI)\s+)?[A-Z0-9]{3,4}\s+\d{6}Z(?:\s+|$)"
TAF_FROM_TIME = r"\bFM\d{6}\b"
TAF_VALIDITY = r"\b\d{4}/\d{4}\b"


def strip_metar(texts):
    """Raw METAR text(s) without the station id and the DDHHMMZ group: 'KCVG 062006Z 26005KT
    ...' -> '26005KT ...', 'SPECI KABI 212101Z 00000KT' -> 'SPECI 00000KT'. Accepts a str or a
    pandas Series of str (vectorised)."""
    import pandas as pd

    series = pd.Series([texts]) if isinstance(texts, str) else texts
    out = (series.str.replace(METAR_STATION_TIME, lambda m: f"{m['kind']} " if m["kind"] else "",
                              regex=True)
           .str.replace(r"\s+", " ", regex=True).str.strip())
    return out.iloc[0] if isinstance(texts, str) else out


def strip_taf(texts):
    """Raw TAF group text(s) without times: 'FM090300 19004KT ... PROB30 0903/0907 2SM -TSRA'
    -> 'FM 19004KT ... PROB30 2SM -TSRA'. Accepts a str or a pandas Series of str."""
    import pandas as pd

    series = pd.Series([texts]) if isinstance(texts, str) else texts
    out = (series.str.replace(TAF_FROM_TIME, "FM", regex=True)
           .str.replace(TAF_VALIDITY, "", regex=True)
           .str.replace(r"\s+", " ", regex=True).str.strip())
    return out.iloc[0] if isinstance(texts, str) else out


def raw_stripped(texts, unit_type: str):
    """strip_metar for 'metar' units, strip_taf for 'taf' units."""
    if unit_type == "metar":
        return strip_metar(texts)
    if unit_type == "taf":
        return strip_taf(texts)
    raise ValueError(f"unknown unit type {unit_type!r}")
