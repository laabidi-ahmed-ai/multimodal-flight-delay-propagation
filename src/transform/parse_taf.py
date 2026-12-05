"""TAF structure and the leakage-safe TAF join.

Facts about the IEM TAF files:
- One row per forecast group; all rows of one TAF share its `product_id`; `valid` = issue time.
- Base groups (ftype "Observation" = the first group, "Forecast" = an FM group) have no end in
  the file; a base group lasts until the next one starts. The last base group is trusted until
  issue time + 24 h (TAF_HORIZON_H); a later target is "not covered" (some TAFs run 30 h:
  cutting at 24 h is the safe side).
- TEMPO / PROB groups are recognised by `ftype` (the word TEMPO is missing from part of the raw
  texts); their period is [fx_valid, fx_valid_end). IEM misreads an end hour written "24", so a
  few groups end before they start: Silver rebuilds their end from the raw DDHH/DDHH text
  (rebuild_group_end, flag period_rebuilt).

Pure functions: no file is read here (src.transform.load.read_taf reads the rows).
"""
from __future__ import annotations

import re

import pandas as pd

from src.transform.to_utc import as_utc

BASE_TYPES = ("Observation", "Forecast")
TAF_HORIZON_H = 24          # how long after its issue time a TAF is trusted (see above)
NAN = float("nan")

# A weather group with a thunderstorm: optional intensity (- or +) or VC (vicinity), then TS,
# then optional precipitation codes. (?<!\S) and (?!\S) = the group is a whole word, so
# "OVC025CB" (a cloud TYPE) or "TEMPO" never match. Examples: TS, VCTS, -TSRA, +TSRAGR.
TS_WEATHER_GROUP = re.compile(r"(?<!\S)(?:[-+]|VC)?TS(?:DZ|RA|SN|SG|IC|PL|GR|GS|UP)*(?!\S)")


def taf_kind(product_id: str) -> str:
    """routine / amendment / correction / delayed, read from the end of the product_id
    ('...-TAFATL' = routine, '-AAA' amendment, '-CCA' correction, '-RRA' sent late)."""
    parts = str(product_id).split("-")    # [..., 'TAFATL'] or [..., 'TAFATL', 'AAA']
    suffix = parts[4] if len(parts) == 5 else ""
    kinds = {"": "routine", "AA": "amendment", "CC": "correction", "RR": "delayed"}
    return kinds.get(suffix[:2], "other")


def latest_taf_at_or_before(taf_rows: pd.DataFrame, when, margin_min: float = 0):
    """All rows of the TAF with the latest issue time `valid` <= when - margin_min, or None.

    A later amendment or correction replaces an earlier TAF, so the latest issue time wins.
    If two TAFs share that issue time, the highest product_id wins (its suffix: a correction
    -CCA comes after the TAF it corrects). `margin_min`: config availability_margin_minutes.taf.
    """
    cutoff = as_utc(when) - pd.Timedelta(minutes=margin_min)
    known = taf_rows[taf_rows["valid"] <= cutoff]
    if known.empty:
        return None
    latest_id = known.sort_values(["valid", "product_id"])["product_id"].iloc[-1]
    return known[known["product_id"] == latest_id]


def taf_groups_in_order(groups: pd.DataFrame, horizon_h: float = TAF_HORIZON_H) -> pd.DataFrame:
    """The groups of ONE TAF in time order, with the period [from, until) each one covers.

    Columns: issued, from, until, ftype, is_base, raw. Base groups end where the next base group
    starts; the last one ends at issue time + horizon_h. TEMPO / PROB keep [fx_valid, fx_valid_end).
    """
    if groups["product_id"].nunique() > 1:
        raise ValueError("taf_groups_in_order expects the rows of ONE TAF (one product_id)")
    g = groups.copy()
    g["is_base"] = g["ftype"].isin(BASE_TYPES)
    # By start time; at the same start time the base group first (True before False).
    g = g.sort_values(["fx_valid", "is_base"], ascending=[True, False], kind="stable")
    issued = g["valid"].max()                         # one issue time per TAF
    base = g[g["is_base"]]
    # shift(-1) = "the value of the row below" = start of the next base group;
    # the last base group gets issue time + horizon instead (its end is not in the file).
    g.loc[base.index, "fx_valid_end"] = (base["fx_valid"].shift(-1)
                                         .fillna(issued + pd.Timedelta(hours=horizon_h)))
    g = g.rename(columns={"valid": "issued", "fx_valid": "from", "fx_valid_end": "until"})
    return g[["issued", "from", "until", "ftype", "is_base", "raw"]].reset_index(drop=True)


def taf_groups_at(groups: pd.DataFrame, target, horizon_h: float = TAF_HORIZON_H) -> pd.DataFrame:
    """Groups in force at `target`: the base group with from <= target < until, plus every
    TEMPO / PROB group whose period contains target (in time order).

    `groups` comes from taf_groups_in_order. Returns an EMPTY table when the TAF does not cover
    the target: before its issue time, at or after issue + horizon_h, or no base group found.
    """
    target = as_utc(target)
    if groups.empty:
        return groups
    issued = groups["issued"].iloc[0]
    if not (issued <= target < issued + pd.Timedelta(hours=horizon_h)):
        return groups.iloc[0:0]                       # "not covered"
    # A target exactly at an FM time belongs to the NEW group: from <= target < until.
    inside = (groups["from"] <= target) & (target < groups["until"])
    if not (inside & groups["is_base"]).any():
        return groups.iloc[0:0]
    return groups[inside]


def taf_has_ts(raw) -> bool:
    """True if a weather group of this TAF text contains a thunderstorm (TS, VCTS, -TSRA...).

    Only weather groups count: 'CB' after a cloud layer (BKN040CB) is a cloud type, not a group.
    """
    if not isinstance(raw, str):
        return False
    return TS_WEATHER_GROUP.search(raw) is not None


# ---- Silver helpers: rebuild a broken period, read the numbers of one group -----------------

# The period of a TEMPO / PROB group, written DDHH/DDHH (day, hour of start / of end).
PERIOD = re.compile(r"(?<!\S)(\d{2})(\d{2})/(\d{2})(\d{2})(?!\S)")
MAX_TAF_HOURS = 30          # no TAF covers more than 30 h: a longer period cannot be right


def _day_hour(month_start: pd.Timestamp, day: int, hour: int):
    """Timestamp of 'day DD, hour HH' in the month that starts at `month_start`.
    Hour 24 = 00:00 of the next day. NaT if that day does not exist in that month."""
    if not (1 <= day <= month_start.days_in_month and 0 <= hour <= 24):
        return pd.NaT
    return month_start + pd.Timedelta(days=day - 1, hours=hour)


def rebuild_group_end(raw, start):
    """End of a TEMPO / PROB group rebuilt from its own DDHH/DDHH text, or NaT if impossible.

    Why: IEM misreads an end hour written "24" on day 30/31 (PROB30 3020/3024 gets an end on
    the 17th of the month, BEFORE its start), so the group would never match any time.
    `start` = the group's fx_valid (IEM reads the start correctly; we check it against the text).
    Rules: hour 24 = 00:00 of the next day; an end day smaller than the start day is in the
    NEXT month (3121/0103 = 31st 21:00 -> 1st 03:00). NaT when the text has no period, the
    start in the text differs from `start`, a day does not exist, or the period is not
    between 0 and 30 hours long.
    """
    match = PERIOD.search(raw) if isinstance(raw, str) else None
    if match is None or start is None or pd.isna(start):
        return pd.NaT
    start = as_utc(start)
    s_day, s_hour, e_day, e_hour = (int(x) for x in match.groups())
    this_month = start.normalize().replace(day=1)              # 00:00 on the 1st, UTC
    if _day_hour(this_month, s_day, s_hour) != start:          # text and fx_valid disagree
        return pd.NaT
    end_month = this_month if e_day >= s_day else this_month + pd.DateOffset(months=1)
    end = _day_hour(end_month, e_day, e_hour)
    if pd.isna(end) or not (pd.Timedelta(0) < end - start <= pd.Timedelta(hours=MAX_TAF_HOURS)):
        return pd.NaT
    return end


# One whitespace-separated token of a TAF group, read with fullmatch (the WHOLE token):
WIND_TOKEN = re.compile(r"(\d{3}|VRB)(\d{2,3})(?:G(\d{2,3}))?KT")    # 24015G25KT, VRB03KT
VIS_TOKEN = re.compile(r"([PM]?)(\d+)(?:/(\d+))?SM")                 # P6SM, 3SM, 1/2SM
CLOUD_TOKEN = re.compile(r"(BKN|OVC|VV)(\d{3})(?:CB|TCU)?")          # BKN004, VV002, OVC030CB
# A precipitation weather group AT the airport: optional intensity, optional descriptor(s),
# at least one precipitation code (VCSH = showers in the vicinity has none: not counted).
PRECIP_TOKEN = re.compile(r"[-+]?(?:MI|PR|BC|DR|BL|SH|TS|FZ)*(?:DZ|RA|SN|SG|IC|PL|GR|GS|UP)"
                          r"(?:DZ|RA|SN|SG|IC|PL|GR|GS|UP|BR|FG|FU|VA|DU|SA|HZ|PY)*")
PROB_IN_FTYPE = re.compile(r"Probability (\d{2})")
PROB_TOKEN = re.compile(r"PROB(\d{2})")


def _wind(tokens: list[str]) -> dict:
    """Wind of the first wind token. VRB -> direction NaN + wind_vrb True. No gust -> NaN."""
    for tok in tokens:
        m = WIND_TOKEN.fullmatch(tok)
        if m:
            direction, speed, gust = m.groups()
            return {"wind_dir": NAN if direction == "VRB" else float(direction),
                    "wind_vrb": direction == "VRB",
                    "wind_kt": float(speed),
                    "gust_kt": float(gust) if gust else NAN}
    return {"wind_dir": NAN, "wind_vrb": False, "wind_kt": NAN, "gust_kt": NAN}


def _visibility(tokens: list[str]) -> dict:
    """Visibility in statute miles: P6SM -> 6.0 + vis_plus, 1/2SM -> 0.5, '1 1/2SM' -> 1.5
    (the whole number is the token just before the fraction)."""
    for i, tok in enumerate(tokens):
        m = VIS_TOKEN.fullmatch(tok)
        if not m or m.group(3) == "0":
            continue
        sign, num, den = m.groups()
        miles = int(num) / int(den) if den else float(num)
        if den and i > 0 and tokens[i - 1].isdigit():         # "1 1/2SM" = 1 + 1/2
            miles += int(tokens[i - 1])
        return {"vis_sm": miles, "vis_plus": sign == "P"}
    return {"vis_sm": NAN, "vis_plus": False}


def _ceiling(tokens: list[str]) -> float:
    """Lowest BKN / OVC / VV layer in feet (the text gives hundreds of feet); NaN = no ceiling."""
    heights = [int(m.group(2)) * 100 for tok in tokens if (m := CLOUD_TOKEN.fullmatch(tok))]
    return float(min(heights)) if heights else NAN


def _probability(tokens: list[str], ftype) -> float:
    """30 / 40 for a PROB group (from ftype, else from a PROB30 token), 100 for a base group
    (it is THE forecast), NaN for a TEMPO group without PROB (no probability is given)."""
    for text in ([ftype] if isinstance(ftype, str) else []):
        m = PROB_IN_FTYPE.fullmatch(text)
        if m:
            return float(m.group(1))
    for tok in tokens:
        m = PROB_TOKEN.fullmatch(tok)
        if m:
            return float(m.group(1))
    return 100.0 if ftype in BASE_TYPES else NAN


def parse_taf_group(raw, ftype=None) -> dict:
    """Numbers and flags of ONE TAF group (one row of the IEM file). Never raises.

    `ftype` = the IEM group type (needed for prob / is_tempo: the word TEMPO is missing from
    part of the raw texts). NaN means "not written in this group": for a TEMPO / PROB group
    that does not mention the wind or the visibility, they stay as in the base group
    (Gold combines them); gust_kt / ceiling_ft NaN = no gust / no ceiling in the group.
    """
    tokens = raw.split() if isinstance(raw, str) else []
    return {
        **_wind(tokens),
        **_visibility(tokens),
        "ceiling_ft": _ceiling(tokens),
        "ts": taf_has_ts(raw),
        "precip": any(PRECIP_TOKEN.fullmatch(tok) for tok in tokens),
        "prob": _probability(tokens, ftype),
        "is_tempo": ftype == "Temporary" or "TEMPO" in tokens,
    }
