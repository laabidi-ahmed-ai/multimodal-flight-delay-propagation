"""From a request to small tables shaped like Silver, with only what was known at T_pred.

No rule of the training data is written a second time. The request becomes raw BTS, METAR, TAF and
radar rows; the functions that built Silver turn them into Silver rows (UTC times, flags, one
report per time, numbers read from the texts, forecast periods). src/api/features.py then calls
the functions that built Gold.

T_pred = scheduled departure - 2 h. A request sent before that moment is refused. What was not known
then, minus the margin of its source (config.yaml availability_margin_minutes), never enters a
table: it goes to `ignored`, like a report or a forecast that cannot be read.
"""
from __future__ import annotations

import base64
import io
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from PIL import Image

from src.api.schemas import AirportWeather, Metar, PredictionRequest, Schedule, Taf
from src.features.rotation import (
    LATE_ON_GROUND,
    NO_DELAY_DATA,
    previous_leg_status_at_t_pred,
)
from src.transform import load, silver_flights, silver_metar, silver_taf, to_utc
from src.transform.crop_radar import crop_features, crop_key, radar_frame_hours
from src.transform.parse_taf import BASE_TYPES, parse_taf_group, taf_kind
from src.transform.to_utc import UTC_DTYPE, as_utc

TAIL = "AIRCRAFT"          # every flight of a request is flown by one aircraft: any name works
# the words of the request -> the group types of the IEM files
GROUP_TYPE = {"initial": "Observation", "from": "Forecast", "tempo": "Temporary",
              "prob30": "Probability 30", "prob40": "Probability 40"}
# the end of an IEM product id tells its kind (parse_taf.taf_kind)
KIND_SUFFIX = {"routine": "", "amendment": "-AAA", "correction": "-CCA", "delayed": "-RRA"}
# the station of a report, then its day, hour and minute: 'KORD 071751Z'
METAR_HEADER = re.compile(r"\b([A-Z][A-Z0-9]{3})\s+(\d{6})Z\b")

# Column types of the tables. They are given because an empty table (a missing source) must have
# the same types as a full one: DuckDB reads them.
BTS_TYPES = {**dict.fromkeys(silver_flights.FLIGHT_COLS, "float64"),
             **dict.fromkeys(["Reporting_Airline", "Tail_Number", "Origin", "Dest",
                              "CancellationCode", *load.BTS_TIME_COLS], "str"),
             "FlightDate": "datetime64[us]", "Flight_Number_Reporting_Airline": "Int64",
             "OriginAirportID": "int64", "DestAirportID": "int64", "src_row": "int64"}
RAW_METAR_TYPES = {"station": "str", "iem_id": "str", "valid": UTC_DTYPE, "metar": "str",
                   "file_row": "int64"}
METAR_TYPES = {"station": "str", "valid": UTC_DTYPE, "metar": "str", "parse_ok": "bool",
               **dict.fromkeys(["wind_kt", "gust_kt", "vis_sm", "ceiling_ft"], "float64"),
               **dict.fromkeys(["ts_in_weather", "ts_in_remarks", "precip"], "boolean"),
               "is_special": "bool", "maintenance": "bool"}
RAW_TAF_TYPES = {**dict.fromkeys(["station", "icao", "iem_station", "product_id", "ftype", "raw"],
                                 "str"),
                 "issued": UTC_DTYPE, "fx_valid": UTC_DTYPE, "fx_valid_end": UTC_DTYPE,
                 "is_base": "bool", "file_row": "int64"}
PRODUCT_TYPES = {"station": "str", "issued": UTC_DTYPE, "product_id": "str", "kind": "str"}
GROUP_TYPES = {**dict.fromkeys(["station", "product_id", "ftype", "raw"], "str"),
               **dict.fromkeys(["issued", "g_from", "g_until"], UTC_DTYPE),
               **dict.fromkeys(["is_base", "beyond_horizon", "period_bad", "wind_vrb", "vis_plus",
                                "ts", "precip", "is_tempo"], "bool"),
               **dict.fromkeys(["wind_dir", "wind_kt", "gust_kt", "vis_sm", "ceiling_ft", "prob"],
                               "float64"), "file_row": "int64"}
RADAR_TYPES = {"crop_key": "str", "airport": "str", "hour_utc": UTC_DTYPE,
               "published_utc": UTC_DTYPE, "share_ge20": "float64", "share_ge40": "float64",
               "max_dbz_near": "float64"}


class RequestError(ValueError):
    """A fact that cannot be used (a 422 answer). `where` = its place in the request."""

    def __init__(self, where: tuple, message: str):
        super().__init__(message)
        self.where = where


@dataclass
class Reference:
    """What the tables need besides the request, read from the bundle (src/api/bundle.py)."""
    rules: dict                       # the config.yaml values the training data was built with
    airports: pd.DataFrame            # silver/airports.parquet
    routine_minute: dict[str, int]    # usual minute of each station's METAR


@dataclass
class SilverTables:
    t_pred: pd.Timestamp
    flights: pd.DataFrame             # the earlier flights, then the flight itself (last row)
    metar: pd.DataFrame
    products: pd.DataFrame            # TAFs
    groups: pd.DataFrame              # their forecast groups
    radar: pd.DataFrame               # a few numbers per radar image
    crops: dict[str, np.ndarray]      # the images themselves, by crop key
    ignored: list[str]                # what was sent but not used, and why


@dataclass
class Side:
    """One end of the flight: its weather station and what the request says about its weather."""
    name: str                         # "origin" or "destination"
    station: str | None               # stations.csv code; None = no weather in the training data
    report_codes: set[str]            # station codes its METARs may carry (KPBI or KDJT)
    weather: AirportWeather


def utc_now() -> pd.Timestamp:
    """The clock of the service, in a function of its own so that the tests can replace it."""
    return pd.Timestamp.now(tz="UTC")


def typed(rows, types: dict[str, str]) -> pd.DataFrame:
    """Rows (or a table) -> a table with exactly these columns and types, even without any row."""
    out = pd.DataFrame(rows, columns=list(types))
    for column in [name for name, kind in types.items() if kind == UTC_DTYPE]:
        out[column] = pd.to_datetime(out[column], utc=True)     # all missing = no time zone yet
    return out.astype(types)


# ---- flights -------------------------------------------------------------------------------------

def find_airport(code: str, airports: pd.DataFrame, where: tuple) -> dict:
    """The airport's row. A renamed airport is found by each of its codes (DJT, PBI)."""
    found = airports[airports["codes"].str.split(",").map(lambda codes: code in codes)]
    if found.empty:
        raise RequestError(where, f"unknown airport {code}: only the {len(airports)} US airports "
                                  "of the BTS data are known (leave international flights out)")
    return found.iloc[0].to_dict()


def bts_row(leg: Schedule, ref: Reference, where: tuple) -> dict:
    """One flight of the request as a raw BTS row (local clock time as 'HHMM' text)."""
    origin = find_airport(leg.origin, ref.airports, (*where, "origin"))
    dest = find_airport(leg.destination, ref.airports, (*where, "destination"))
    hhmm = leg.time.replace(":", "")
    try:
        to_utc.local_clock(leg.date, hhmm)                        # 25:10 is not a time
    except ValueError as error:
        raise RequestError((*where, "time"), str(error)) from error
    return {"FlightDate": leg.date, "Tail_Number": TAIL, "CRSDepTime": hhmm,
            "CRSElapsedTime": leg.duration_min, "Origin": leg.origin, "Dest": leg.destination,
            "OriginAirportID": origin["airport_id"], "DestAirportID": dest["airport_id"],
            "Cancelled": 0.0, "Diverted": 0.0}


def flight_table(con, request: PredictionRequest, ref: Reference) -> pd.DataFrame:
    """Silver rows of the earlier flights and, last, of the flight."""
    flight = request.flight
    if not find_airport(flight.origin, ref.airports, ("flight", "origin"))["is_hub"]:
        hubs = ", ".join(sorted(ref.airports.loc[ref.airports["is_hub"], "code_latest"]))
        raise RequestError(("flight", "origin"), f"{flight.origin} is not a departure hub of the "
                                                 f"models ({hubs})")
    rows, seen = [], set()
    for i, leg in enumerate(request.earlier_flights):
        row = bts_row(leg, ref, ("earlier_flights", i))
        same = (row["OriginAirportID"], row["DestAirportID"], leg.date, leg.time)
        if same in seen:                # the copy would cut the aircraft's chain in two
            raise RequestError(("earlier_flights", i), f"the flight {leg.origin}-{leg.destination} "
                                                       f"of {leg.date} {leg.time} is given twice")
        seen.add(same)
        rows.append({**row, "Reporting_Airline": "earlier", "Flight_Number_Reporting_Airline": i,
                     "DepDelay": leg.departure_delay_min, "ArrDelay": leg.arrival_delay_min})
    rows.append({**bts_row(flight, ref, ("flight",)), "Reporting_Airline": flight.airline,
                 "Flight_Number_Reporting_Airline": flight.number,
                 "Distance": flight.distance_miles})
    raw = typed([{**row, "src_row": i} for i, row in enumerate(rows)], BTS_TYPES)
    raw = silver_flights.add_utc_columns(raw, silver_flights.zones_by_airport_id(ref.airports))
    out = silver_flights.finalize(con, raw, ref.airports, silver_flights.splits_table(ref.rules))
    if (issue := out["dep_time_issue"].iloc[-1]) != "ok":
        raise RequestError(("flight", "time"), f"{flight.date} {flight.time} at {flight.origin} is "
                                               f"{issue}: an hour of a clock change, never guessed")
    out["row_order"] = out["src_row"]
    # Gold makes one row per hub departure: here, the flight only
    out["is_hub_departure"] = out["src_row"].eq(len(out) - 1)
    return out


def keep_known(flights: pd.DataFrame, t_pred: pd.Timestamp, ignored: list[str]) -> pd.DataFrame:
    """The flights with only the delays known at T_pred (previous_leg_status_at_t_pred, the
    training rule).

    A flight that was due but has not left has no delay yet. Left empty, it would read "no delay
    data", a status the models never saw in training. It gets a departure one minute after T_pred:
    the SQL then reads "late, still on the ground" and never shows that made-up value.
    """
    out, flight = flights.copy(), flights.iloc[-1]
    schedule = ["OriginAirportID", "DestAirportID", "sched_dep_utc"]
    for i in flights.index[:-1]:
        leg = flights.loc[i]
        clock = f"{leg['FlightDate']:%Y-%m-%d} {leg['CRSDepTime'][:2]}:{leg['CRSDepTime'][2:]}"
        name = f"{leg['Origin']}-{leg['Dest']} ({clock} local)"
        reason = None
        if pd.isna(leg["sched_dep_utc"]):                       # Gold leaves such a flight out too
            reason = "this hour is repeated or missing that night (clock change)"
        elif leg[schedule].equals(flight[schedule]):
            reason = "it is this flight"
        elif leg["sched_dep_utc"] > flight["sched_dep_utc"]:
            reason = "scheduled after this flight"
        if reason:
            ignored.append(f"earlier flight {name}: {reason}")
            out = out.drop(index=i)
            continue
        given = {"DepDelay": leg["y_DepDelay"], "ArrDelay": leg["aux_ArrDelay"]}
        known = previous_leg_status_at_t_pred({**leg, **given}, t_pred)
        if pd.notna(given["DepDelay"]) and "dep_delay_min" not in known:
            ignored.append(f"departure delay of {name}: it left after T_pred")
        if pd.notna(given["ArrDelay"]) and "arr_delay_min" not in known:
            ignored.append(f"arrival delay of {name}: it landed after T_pred")
        left = known.get("dep_delay_min", np.nan)
        if known["status"] in (LATE_ON_GROUND, NO_DELAY_DATA):
            left = (t_pred - leg["sched_dep_utc"]).total_seconds() / 60 + 1
        out.loc[i, ["y_DepDelay", "aux_ArrDelay"]] = [left, known.get("arr_delay_min", np.nan)]
    return out.reset_index(drop=True)


# ---- weather and radar ---------------------------------------------------------------------------

def flight_sides(request: PredictionRequest, ref: Reference) -> list[Side]:
    out = []
    for name, code, weather in (("origin", request.flight.origin, request.origin_weather),
                                ("destination", request.flight.destination,
                                 request.destination_weather)):
        airport = find_airport(code, ref.airports, ("flight", name))
        station = airport["station"] if isinstance(airport["station"], str) else None
        # an airport that was renamed has two codes: PBI and DJT, so KPBI and KDJT
        report_codes = {airport["icao"], *("K" + c for c in airport["codes"].split(","))}
        out.append(Side(name, station, report_codes, weather))
    return out


def is_known(side: Side, what: str, when, limit: pd.Timestamp, ignored: list[str]) -> bool:
    """True when a report or an image was known at `limit`; otherwise False + a line in ignored."""
    label = f"{side.name} {what} {as_utc(when):%Y-%m-%d %H:%M} UTC"
    if side.station is None:
        ignored.append(f"{label}: this airport has no weather station in the training data")
        return False
    if as_utc(when) > limit:
        ignored.append(f"{label}: after {limit:%H:%M} UTC, the limit at T_pred")
        return False
    return True


def check_header(report: Metar, side: Side, where: tuple) -> None:
    """The station and the time written in a report must be those given with it. With a wrong
    label, a report of the future or of the other airport would be used without a word. A text
    without them is accepted: some real reports have none."""
    header = METAR_HEADER.search(report.text)
    if header is None:
        return
    station, written = header.groups()
    if station not in side.report_codes:
        expected = " or ".join(sorted(side.report_codes))
        raise RequestError((*where, "text"),
                           f"this is a report of {station}, the {side.name} is {expected}")
    given = as_utc(report.time_utc)
    if written != f"{given:%d%H%M}":
        raise RequestError((*where, "time_utc"), f"the report says {written}Z, time_utc says "
                                                 f"{given:%Y-%m-%d %H:%M} UTC")


def metar_table(con, sides: list[Side], ref: Reference, limit: pd.Timestamp,
                ignored: list[str]) -> pd.DataFrame:
    """Silver METAR rows of both airports: flagged, one per time, numbers read from the text.

    is_special (a report outside the usual minute) uses the minute saved for the station: the
    reports of one request are too few to find it. A report that says NIL is empty: it counts as
    unreadable, so Gold uses the one before it.
    """
    rows = []
    for side in sides:
        for i, report in enumerate(side.weather.metar):
            if side.station:
                check_header(report, side, (f"{side.name}_weather", "metar", i))
            if is_known(side, "METAR of", report.time_utc, limit, ignored):
                rows.append({"station": side.station, "iem_id": side.station,
                             "metar": report.text, "valid": as_utc(report.time_utc).floor("min")})
    if not rows:
        return typed([], METAR_TYPES)
    raw = typed([{**row, "file_row": i} for i, row in enumerate(rows)], RAW_METAR_TYPES)
    ranked = silver_metar.flag_and_dedupe(con, raw)
    kept = ranked[ranked["keep"]].reset_index(drop=True)
    kept = pd.concat([kept, silver_metar.parse_reports(kept["metar"])], axis=1)
    empty = kept["metar"].map(lambda text: "NIL" in text.split())
    kept["parse_ok"] = kept["parse_ok"] & ~empty
    kept["is_special"] = kept["valid"].dt.minute.ne(kept["station"].map(ref.routine_minute))
    return typed(kept, METAR_TYPES)


def is_readable(taf: Taf) -> bool:
    """False for an empty forecast ("NIL": a first or FM group without wind and visibility) and for
    a text that stops the training parser ("1/00SM" divides by zero)."""
    for group in taf.groups:
        ftype = GROUP_TYPE[group.type]
        try:
            read = parse_taf_group(group.text, ftype)
        except Exception:               # any error at all: this forecast cannot be used
            return False
        if ftype in BASE_TYPES and np.isnan(read["wind_kt"]) and np.isnan(read["vis_sm"]):
            return False
    return True


def taf_tables(con, sides: list[Side], limit: pd.Timestamp, ignored: list[str]
               ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Silver TAF tables of both airports: (forecasts, their groups with the period of each). An
    unreadable forecast is left out, so Gold uses the one before it.

    The product ids are made up in the form of the IEM ones. Silver keeps the highest id when two
    forecasts were issued at the same minute: here, the last one of the list.
    """
    rows = []
    for side in sides:
        for i, taf in enumerate(side.weather.taf):
            if not is_known(side, "TAF of", taf.issued_utc, limit, ignored):
                continue
            issued = as_utc(taf.issued_utc).floor("min")
            if not is_readable(taf):
                ignored.append(f"{side.name} TAF of {issued:%Y-%m-%d %H:%M} UTC: it could not be "
                               "read")
                continue
            product_id = f"{issued:%Y%m%d%H%M}-API-{i:03d}-TAF{side.station}{KIND_SUFFIX[taf.kind]}"
            rows += [{"station": side.station, "icao": side.station, "iem_station": side.station,
                      "issued": issued, "product_id": product_id, "ftype": GROUP_TYPE[group.type],
                      "is_base": GROUP_TYPE[group.type] in BASE_TYPES, "raw": group.text,
                      "fx_valid": as_utc(group.start_utc),
                      "fx_valid_end": as_utc(group.end_utc) if group.end_utc else pd.NaT}
                     for group in taf.groups]
    if not rows:
        return typed([], PRODUCT_TYPES), typed([], GROUP_TYPES)
    raw = typed([{**row, "file_row": i} for i, row in enumerate(rows)], RAW_TAF_TYPES)
    products, groups = silver_taf.products_and_groups(con, silver_taf.fix_periods(raw))
    products = products[products["keep"]]
    products = products.assign(kind=products["product_id"].map(taf_kind))
    groups = pd.concat([groups, silver_taf.parse_groups(groups)], axis=1)
    return typed(products, PRODUCT_TYPES), typed(groups, GROUP_TYPES)


def read_png(text: str, size: int) -> np.ndarray:
    """The raw values of a radar image (uint8). ValueError when it is not a size x size PNG with
    one value per pixel (grey or palette): the colours of an RGB image are not the raw values."""
    try:
        image = Image.open(io.BytesIO(base64.b64decode(text, validate=True)), formats=["PNG"])
        if image.size != (size, size) or image.mode not in ("L", "P"):
            raise ValueError(f"expected {size} x {size} pixels with one raw value each, got "
                             f"{image.size[0]} x {image.size[1]} in mode {image.mode}")
        return np.asarray(image, dtype=np.uint8)
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:     # Pillow's errors
        raise ValueError("not a readable PNG image") from error


def radar_table(sides: list[Side], ref: Reference, t_pred: pd.Timestamp, ignored: list[str]
                ) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Silver radar rows of both airports and the images by crop key."""
    margin = ref.rules["availability_margin_minutes"]["radar"]
    limit = t_pred - pd.Timedelta(minutes=margin)
    hours = radar_frame_hours(t_pred, ref.rules["radar"]["frames_before_t_pred"], margin)
    rows, crops = [], {}
    for side in sides:
        for i, image in enumerate(side.weather.radar):
            where = (f"{side.name}_weather", "radar", i, "png_base64")
            try:
                pixels = read_png(image.png_base64, ref.rules["radar"]["crop_px"])
            except ValueError as error:
                raise RequestError(where, str(error)) from error
            hour = as_utc(image.hour_utc)
            if not is_known(side, "radar image published", image.published_utc, limit, ignored):
                continue
            if hour not in hours:
                ignored.append(f"{side.name} radar image of {hour:%Y-%m-%d %H:%M} UTC: the models "
                               f"read those of {', '.join(f'{h:%H:%M}' for h in hours)} UTC")
                continue
            key = crop_key(side.station, hour)
            if key in crops:
                raise RequestError(where[:3], f"two images for {hour:%Y-%m-%d %H:%M} UTC")
            crops[key] = pixels
            rows.append({"crop_key": key, "airport": side.station, "hour_utc": hour,
                         "published_utc": as_utc(image.published_utc), **crop_features(pixels)})
    return typed(rows, RADAR_TYPES), crops


# ---- the whole request ---------------------------------------------------------------------------

def silver_tables(con, request: PredictionRequest, ref: Reference) -> SilverTables:
    """Every table of one request. RequestError when a fact cannot be used."""
    ignored: list[str] = []
    flights = flight_table(con, request, ref)
    t_pred = to_utc.t_pred(flights["sched_dep_utc"].iloc[-1],
                           ref.rules["t_pred_hours_before_departure"])
    if utc_now() < t_pred:              # an earlier flight not due yet would be read as late
        raise RequestError(("flight",), f"too early: this flight can be predicted from "
                                        f"{t_pred:%Y-%m-%d %H:%M} UTC")
    flights = keep_known(flights, t_pred, ignored)
    margins = ref.rules["availability_margin_minutes"]
    sides = flight_sides(request, ref)
    metar = metar_table(con, sides, ref, t_pred - pd.Timedelta(minutes=margins["metar"]), ignored)
    products, groups = taf_tables(con, sides, t_pred - pd.Timedelta(minutes=margins["taf"]),
                                  ignored)
    radar, crops = radar_table(sides, ref, t_pred, ignored)
    return SilverTables(t_pred, flights, metar, products, groups, radar, crops, ignored)
