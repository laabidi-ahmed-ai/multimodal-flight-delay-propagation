"""pandera schemas of the Silver tables: the contract every Silver file must respect.

Each build step validates its table just before writing it (lazy=True: every problem is
listed at once). strict=True: a column that is not listed here is an error, so nothing enters
Silver without a decision. Checked: types, allowed values / ranges, non-null keys, unique keys,
UTC timestamps, and a few rules between columns.
"""
from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

from src.features.rotation import MIN_GROUND_MIN


def validate(schema: pa.DataFrameSchema, df: pd.DataFrame, what: str) -> pd.DataFrame:
    """Validate `df` (every problem at once). On failure, raise a SHORT message: how many rows
    break each check + 10 examples (pandera's own message lists every failing row)."""
    try:
        return schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as err:
        cases = err.failure_cases
        per_check = cases.groupby(["column", "check"], dropna=False).size()
        raise ValueError(f"{what}: schema failed\n{per_check.to_string()}\n"
                         f"first cases:\n{cases.head(10).to_string()}") from None


# ---- reusable column types --------------------------------------------------------------


def _is_utc(s: pd.Series) -> bool:
    return isinstance(s.dtype, pd.DatetimeTZDtype) and str(s.dtype.tz) == "UTC"


def _is_naive_datetime(s: pd.Series) -> bool:
    return pd.api.types.is_datetime64_dtype(s.dtype) and not isinstance(s.dtype,
                                                                        pd.DatetimeTZDtype)


def utc(nullable: bool = False) -> pa.Column:
    """A timestamp column in UTC (any resolution)."""
    return pa.Column(checks=pa.Check(_is_utc, element_wise=False, error="not a UTC timestamp"),
                     nullable=nullable)


def local_day(nullable: bool = False) -> pa.Column:
    """A date without time zone (BTS FlightDate = the LOCAL date of departure)."""
    return pa.Column(checks=pa.Check(_is_naive_datetime, element_wise=False,
                                     error="not a datetime without time zone"),
                     nullable=nullable)


def text(nullable: bool = False, **kwargs) -> pa.Column:
    return pa.Column(str, nullable=nullable, **kwargs)


def one_of(values: list, nullable: bool = False) -> pa.Column:
    return pa.Column(checks=pa.Check.isin(values), nullable=nullable)


def number(low: float | None = None, high: float | None = None,
           nullable: bool = True) -> pa.Column:
    """A float column, optionally within [low, high]. NaN allowed by default (= not given)."""
    checks = []
    if low is not None:
        checks.append(pa.Check.ge(low))
    if high is not None:
        checks.append(pa.Check.le(high))
    return pa.Column(float, checks=checks, nullable=nullable)


def integer(low: int | None = None, high: int | None = None, **kwargs) -> pa.Column:
    checks = [pa.Check.ge(low)] if low is not None else []
    checks += [pa.Check.le(high)] if high is not None else []
    return pa.Column(int, checks=checks, **kwargs)


def flag() -> pa.Column:
    return pa.Column(bool)


def maybe_flag() -> pa.Column:
    """Nullable yes/no (NA = unknown, e.g. a METAR that could not be parsed)."""
    return pa.Column("boolean", nullable=True)


def any_value() -> pa.Column:
    """Analysis-only column kept as BTS gives it (no rule: it is never a model input)."""
    return pa.Column(nullable=True)


def _unique_when_present(s: pd.Series) -> bool:
    return s.dropna().is_unique


# ---- airports -------------------------------------------------------------------------

AIRPORTS = pa.DataFrameSchema(
    {
        "airport_id": integer(unique=True),
        "codes": text(),
        "code_latest": text(),
        "airportsdata_code": text(),
        "tz": text(nullable=True),     # missing -> the flights get dep_time_issue no_time_zone
        "station": pa.Column(str, nullable=True,
                             checks=pa.Check(_unique_when_present, element_wise=False)),
        "icao": text(nullable=True),
        "lat": number(-90, 90),
        "lon": number(-180, 180),
        "has_weather_station": flag(),
        "is_hub": flag(),
        "n_known_codes": integer(1, 1),
        "first_date": local_day(),
        "last_date": local_day(),
        "n_rows": integer(1),
    },
    strict=True,
    checks=[pa.Check(lambda df: df["has_weather_station"] == df["station"].notna(),
                     error="has_weather_station must be True exactly when station is known")],
)

# ---- flights ----------------------------------------------------------------------------

DEP_TIME_ISSUES = ["ok", "invalid", "no_time_zone", "dst_ambiguous", "dst_nonexistent"]
TIME_QUALITY = ["invalid", "no_time_zone", "dst_ambiguous", "dst_nonexistent",
                "invalid_duration", "sched_inconsistent", "sched_not_checkable", "ok"]
AUX_COLS = ["aux_ArrDelay", "aux_ArrDel15", "aux_DepTime", "aux_ArrTime", "aux_TaxiOut",
            "aux_WheelsOff", "aux_CarrierDelay", "aux_WeatherDelay", "aux_NASDelay",
            "aux_SecurityDelay", "aux_LateAircraftDelay", "aux_CancellationCode"]


def _tail_is_clean(s: pd.Series) -> pd.Series:
    """No lower-case letter, no space around, not empty (missing is allowed)."""
    present = s.dropna()
    return present.eq(present.str.strip().str.upper()) & present.ne("")


FLIGHTS = pa.DataFrameSchema(
    {
        "flight_key": text(unique=True),
        "FlightDate": local_day(),
        "Reporting_Airline": text(),
        # nullable: BTS has a flown row without a flight number
        "Flight_Number_Reporting_Airline": pa.Column("Int64", pa.Check.ge(0), nullable=True),
        "tail": pa.Column(str, nullable=True, checks=pa.Check(_tail_is_clean)),
        "tail_raw": text(nullable=True),
        "Origin": text(),
        "Dest": text(),
        "OriginAirportID": integer(),
        "DestAirportID": integer(),
        "CRSDepTime": text(nullable=True),
        "CRSArrTime": text(nullable=True),
        "CRSElapsedTime": number(),
        "Distance": number(0),
        "Cancelled": pa.Column(float, pa.Check.isin([0.0, 1.0])),
        "Diverted": pa.Column(float, pa.Check.isin([0.0, 1.0])),
        "sched_dep_utc": utc(nullable=True),
        "sched_arr_utc": utc(nullable=True),
        "dep_time_issue": one_of(DEP_TIME_ISSUES),
        "duration_issue": one_of(["ok", "invalid_duration"]),
        "sched_inconsistent": one_of(["ok", "inconsistent", "not_checkable"]),
        "time_quality": one_of(TIME_QUALITY),
        "is_hub_departure": flag(),
        "split": one_of(["train", "validation", "test"]),
        "y_DepDelay": number(),
        "y_DepDel15": pa.Column(float, pa.Check.isin([0.0, 1.0]), nullable=True),
        **{col: any_value() for col in AUX_COLS},
        "src_row": integer(0, unique=True),
    },
    strict=True,
    checks=[
        pa.Check(lambda df: df["sched_dep_utc"].isna() == df["dep_time_issue"].ne("ok"),
                 error="sched_dep_utc must be missing exactly when dep_time_issue is not ok"),
        pa.Check(lambda df: df["sched_arr_utc"].isna()
                 == (df["sched_dep_utc"].isna() | df["duration_issue"].ne("ok")),
                 error="sched_arr_utc must be missing exactly when departure or duration is bad"),
        pa.Check(lambda df: ~(df["sched_arr_utc"] <= df["sched_dep_utc"]),
                 error="scheduled arrival must be after scheduled departure"),
        pa.Check(lambda df: df["time_quality"].ne("ok") | df["sched_inconsistent"].eq("ok"),
                 error="time_quality ok requires sched_inconsistent ok"),
    ],
)

# ---- METAR ------------------------------------------------------------------------------

METAR_NUMBERS = ["wind_kt", "gust_kt", "vis_sm", "ceiling_ft"]
METAR = pa.DataFrameSchema(
    {
        "station": text(),
        "iem_id": text(),
        "valid": utc(),
        "metar": text(),
        "is_cor": flag(),
        "maintenance": flag(),
        "is_special": flag(),
        "is_madishf": flag(),
        "routine_minute": integer(0, 59),
        "n_same_time": integer(1),
        **{col: number(0) for col in METAR_NUMBERS},
        "ts_in_weather": maybe_flag(),
        "ts_in_remarks": maybe_flag(),
        "thunderstorm": maybe_flag(),
        "precip": maybe_flag(),
        "parse_ok": flag(),
    },
    strict=True,
    unique=["station", "valid"],
    checks=[pa.Check(lambda df: df["parse_ok"] | df[METAR_NUMBERS].isna().all(axis=1),
                     error="a report that could not be parsed must have no numbers")],
)

# ---- TAF --------------------------------------------------------------------------------

TAF_PRODUCTS = pa.DataFrameSchema(
    {
        "station": text(),
        "icao": text(),
        "iem_station": text(),
        "issued": utc(),
        "product_id": text(),
        "kind": one_of(["routine", "amendment", "correction", "delayed", "other"]),
        "n_groups": integer(1),
        "n_products_at_issue": integer(1),
    },
    strict=True,
    unique=["station", "issued"],       # and (station, product_id), checked in combine_parts
)

TAF_FTYPES = ["Observation", "Forecast", "Temporary", "Probability 30", "Probability 40"]
TAF_GROUPS = pa.DataFrameSchema(
    {
        "station": text(),
        "icao": text(),
        "iem_station": text(),
        "product_id": text(),
        "issued": utc(),
        "ftype": one_of(TAF_FTYPES),
        "is_base": flag(),
        "raw": text(),
        "g_from": utc(),
        "g_until": utc(nullable=True),          # a TEMPO / PROB group without an end
        "beyond_horizon": flag(),               # starts >= issue + 24 h: never used
        "fx_valid_end_iem": utc(nullable=True),
        "period_rebuilt": flag(),
        "period_bad": flag(),
        "file_row": integer(0),
        "wind_dir": number(0, 360),
        "wind_vrb": flag(),
        "wind_kt": number(0),
        "gust_kt": number(0),
        "vis_sm": number(0),
        "vis_plus": flag(),
        "ceiling_ft": number(0),
        "ts": flag(),
        "precip": flag(),
        "prob": pa.Column(float, pa.Check.isin([30.0, 40.0, 100.0]), nullable=True),
        "is_tempo": flag(),
    },
    strict=True,
    unique=["station", "product_id", "file_row"],
    checks=[
        pa.Check(lambda df: df["period_bad"] | df["beyond_horizon"]
                 | ~(df["g_until"] < df["g_from"]),
                 error="a group must not end before it starts (unless period_bad or "
                       "beyond_horizon)"),
        pa.Check(lambda df: df["is_base"].eq(df["ftype"].isin(["Observation", "Forecast"])),
                 error="is_base must follow ftype"),
    ],
)

# ---- radar ------------------------------------------------------------------------------

RADAR = pa.DataFrameSchema(
    {
        "crop_key": text(unique=True),
        "airport": text(),
        "hour_utc": utc(),
        "share_ge20": number(0, 100),
        "share_ge40": number(0, 100),
        "share_ge50": number(0, 100),
        "max_dbz": number(-35, 75),
        "max_dbz_near": number(-35, 75),
        "n_255": integer(0, 384 * 384),
        # when IEM wrote the national image (raw/radar_publish_times.parquet); NaT = unknown
        "published_utc": utc(nullable=True),
    },
    strict=True,
    checks=[pa.Check(lambda df: df["share_ge50"].le(df["share_ge40"])
                     & df["share_ge40"].le(df["share_ge20"])
                     | df["share_ge20"].isna(),
                     error="shares must decrease with the threshold")],
)

# ---- Gold ---------------------------------------------------------------------------------
#
# One spec drives both the column types (gold.set_gold_types casts every column before
# writing) and the pandera schema: (name, kind, rule). Kinds:
#   text / text?   str (? = may be missing)       int / int?    int64 / Int64
#   float?         float64 (NaN = missing)         bool / bool?  boolean (nullable type)
#   utc?           UTC timestamp                   day           local date (no zone)
#   any            analysis-only BTS column kept as it is
# rule: (low, high) range, a list of allowed values, or "unique".

GOLD_PREFIXES = ("id_", "x_", "ts_", "y_", "aux_")
LABEL_FILTERS = ("label_ok", "next_label_ok")
PREV_STATUSES = ["arrived", "in the air", "late, still on the ground", "not due yet",
                 "no delay data", "broken link", "no previous leg"]
PREV_REASONS = ["no_tail", "no_departure_time", "no_previous_leg", "airport_mismatch",
                "ground_too_long", "ground_too_short", "ground_unknown"]
METAR_STATUSES = ["ok", "no_t_pred", "no_weather_station", "no_report", "too_old"]
TAF_STATUSES = ["ok", "no_t_pred", "no_weather_station", "no_taf_station", "no_target_time",
                "no_taf_issued_before", "beyond_24h", "no_base_group"]
# a crop exists but its national image was written after T_pred - margin.radar: not used
RADAR_PUBLISHED_LATE = "published after T_pred"
RADAR_STATUSES = ["ok", "airport outside radar", "image missing on server", "not in file",
                  RADAR_PUBLISHED_LATE]
TAF_KINDS = ["routine", "amendment", "correction", "delayed", "other"]


def _gold_side_columns(side: str) -> list[tuple]:
    """The METAR / TAF / radar input columns of one side (o = origin, d = destination)."""
    s = f"x_{side}_"
    return [
        (s + "metar_ok", "bool", None), (s + "metar_age_min", "float?", (0, None)),
        (s + "metar_wind_kt", "float?", (0, None)), (s + "metar_gust_kt", "float?", (0, None)),
        (s + "metar_vis_sm", "float?", (0, None)), (s + "metar_ceiling_ft", "float?", (0, None)),
        (s + "metar_ts_weather", "bool?", None), (s + "metar_ts_remarks", "bool?", None),
        (s + "metar_precip", "bool?", None), (s + "metar_is_special", "bool?", None),
        (s + "metar_maintenance", "bool?", None),
        (s + "taf_covered", "bool", None), (s + "taf_age_h", "float?", (0, 24)),
        (s + "taf_kind", "text?", TAF_KINDS),
        (s + "taf_wind_kt", "float?", (0, None)), (s + "taf_gust_kt", "float?", (0, None)),
        (s + "taf_vis_sm", "float?", (0, None)), (s + "taf_ceiling_ft", "float?", (0, None)),
        (s + "taf_ts", "bool?", None), (s + "taf_ts_temp_only", "bool?", None),
        (s + "taf_ts_max_prob", "float?", [0.0, 30.0, 40.0, 100.0]),
        (s + "taf_vis_min", "float?", (0, None)), (s + "taf_ceiling_min", "float?", (0, None)),
        (s + "taf_gust_max", "float?", (0, None)), (s + "taf_precip", "bool?", None),
        (s + "radar_share_ge20", "float?", (0, 100)),
        (s + "radar_share_ge40", "float?", (0, 100)),
        (s + "radar_max_dbz_near", "float?", (-35, 75)),
        (s + "radar_trend_ge40", "float?", (-100, 100)), (s + "radar_n_frames", "int", (0, 3)),
    ]


GOLD_COLUMNS: list[tuple] = [
    ("id_flight_key", "text", "unique"), ("id_date", "day", None),
    ("id_airline", "text", None), ("id_flight_number", "int?", (0, None)),
    ("id_origin", "text", None), ("id_dest", "text", None),
    ("id_origin_airport_id", "int", None), ("id_dest_airport_id", "int", None),
    ("id_tail", "text?", None), ("id_sched_dep_utc", "utc?", None),
    ("id_sched_arr_utc", "utc?", None), ("id_t_pred", "utc?", None),
    ("id_split", "text", ["train", "validation", "test"]), ("id_prev_flight_key", "text?", None),
    *[(f"id_{side}_crop_key_lag{lag}", "text?", None) for side in "od" for lag in (2, 1, 0)],
    ("x_airline", "text", None), ("x_origin", "text", None), ("x_dest", "text", None),
    ("x_dep_hour_local", "int", (0, 23)), ("x_weekday", "int", (0, 6)),
    ("x_month", "int", (1, 12)), ("x_crs_elapsed_min", "float?", None),
    ("x_distance", "float?", (0, None)), ("x_days_to_holiday", "int", (-7, 7)),
    ("x_is_holiday", "bool", None),
    ("x_traffic_origin_dep_1h", "int?", (1, None)),
    ("x_traffic_origin_dep_3h", "int?", (1, None)),
    ("x_traffic_dest_arr_1h", "int?", (1, None)),
    # x_buffer_min: valid links only; a broken link's reason / buffer = aux_ (aircraft swaps)
    ("x_has_prev", "bool", None), ("x_buffer_min", "float?", None),
    ("x_prev_status", "text", PREV_STATUSES),
    ("x_prev_dep_delay", "float?", None), ("x_prev_arr_delay", "float?", None),
    ("x_prev_known_min_delay", "float?", (0, None)), ("x_chain_leg_number", "int?", (1, None)),
    ("x_chain_hours", "float?", (0, None)), ("x_chain_max_known_delay", "float?", None),
    ("x_net_n_flights", "int?", (0, None)), ("x_net_late_share", "float?", (0, 1)),
    *_gold_side_columns("o"), *_gold_side_columns("d"),
    *[(f"ts_{name}", "utc?", None) for name in
      ["prev", "chain", "network", "o_metar", "d_metar", "o_taf", "d_taf", "o_radar", "d_radar"]],
    ("y_dep_delay", "float?", None), ("y_dep_del15", "float?", [0.0, 1.0]),
    ("y_next_dep_delay", "float?", None), ("y_next_dep_del15", "float?", [0.0, 1.0]),
    ("label_ok", "bool", None), ("next_label_ok", "bool", None),
    ("aux_time_quality", "text", TIME_QUALITY), ("aux_cancelled", "float?", [0.0, 1.0]),
    ("aux_diverted", "float?", [0.0, 1.0]), ("aux_label_issue", "text?", None),
    ("aux_next_label_issue", "text?", None), ("aux_next_flight_key", "text?", None),
    ("aux_prev_link_valid_full", "bool", None),
    ("aux_prev_break_reason_full", "text?", PREV_REASONS + ["prev_cancelled", "prev_diverted"]),
    ("aux_prev_status_full", "text", PREV_STATUSES),
    ("aux_prev_break_reason_sched", "text?", PREV_REASONS),
    ("aux_buffer_min_sched", "float?", None),
    *[(col, "any", None) for col in AUX_COLS],
    ("aux_net_n_known_late", "int?", (0, None)),
    *[(f"aux_{side}_metar_status", "text", METAR_STATUSES) for side in "od"],
    *[(f"aux_{side}_metar_backfill", "bool", None) for side in "od"],
    *[(f"aux_{side}_metar_skipped_failed", "bool", None) for side in "od"],
    *[(f"aux_{side}_metar_skipped_fibi", "bool", None) for side in "od"],
    *[(f"aux_{side}_metar_extra_age_min", "float?", (0, None)) for side in "od"],
    *[(f"aux_{side}_taf_status", "text", TAF_STATUSES) for side in "od"],
    *[(f"aux_{side}_taf_product_id", "text?", None) for side in "od"],
    *[(f"aux_{side}_radar_status_lag{lag}", "text?", RADAR_STATUSES)
      for side in "od" for lag in (0, 1, 2)],
    ("aux_origin_storm_day", "bool", None), ("aux_event_day", "text?", None),
]
GOLD_DTYPES = {"text": "str", "text?": "str", "int": "int64", "int?": "Int64",
               "float?": "float64", "bool": "boolean", "bool?": "boolean"}
# the availability margin that applies to each ts_ column (rotation / network: none)
TS_SOURCE = {"ts_o_metar": "metar", "ts_d_metar": "metar", "ts_o_taf": "taf", "ts_d_taf": "taf",
             "ts_o_radar": "radar", "ts_d_radar": "radar"}


def _gold_column(kind: str, rule) -> pa.Column:
    """The pandera column of one spec line."""
    if kind == "utc?":
        return utc(nullable=True)
    if kind == "day":
        return local_day()
    if kind == "any":
        return any_value()
    checks = []
    if isinstance(rule, tuple):
        low, high = rule
        checks += [pa.Check.ge(low)] if low is not None else []
        checks += [pa.Check.le(high)] if high is not None else []
    elif isinstance(rule, list):
        checks.append(pa.Check.isin(rule))
    return pa.Column(GOLD_DTYPES[kind], checks=checks, nullable=kind.endswith("?"),
                     unique=rule == "unique")


def ts_before_t_pred(df: pd.DataFrame, margins: dict) -> pd.Series:
    """True on rows where every ts_ value is <= id_t_pred - the margin of its source
    (Golden rule 2). A ts_ without a T_pred is a leak too (nothing may be known then)."""
    ok = pd.Series(True, index=df.index)
    for col in [c for c in df.columns if c.startswith("ts_")]:
        margin = pd.Timedelta(minutes=margins.get(TS_SOURCE.get(col, ""), 0))
        ok &= df[col].isna() | (df[col] <= df["id_t_pred"] - margin).fillna(False)
    return ok


def _all_prefixed(df: pd.DataFrame) -> bool:
    return all(c.startswith(GOLD_PREFIXES) or c in LABEL_FILTERS for c in df.columns)


def chain_threshold_check(chain_hours: float,
                          min_ground_min: float = MIN_GROUND_MIN) -> pa.Check:
    """On a link valid for the inputs, the scheduled ground time (x_buffer_min) lies in
    [min_ground_min, chain_hours x 60] minutes: the link rules of legs.sql, checked again on the
    final rows. With the threshold of THIS build (build_gold --chain-hours overrides config),
    a Gold copy built with another threshold proves it really used it."""
    high = 60 * chain_hours
    return pa.Check(lambda df: ~df["x_has_prev"]
                    | df["x_buffer_min"].between(min_ground_min, high),
                    error=f"x_buffer_min of a valid link outside [{min_ground_min:g} min, "
                          f"{chain_hours:g} h] (chain threshold of this build)")


def gold_schema(margins: dict, chain_hours: float | None = None) -> pa.DataFrameSchema:
    """The Gold contract. `margins` = config availability_margin_minutes (minutes per source);
    `chain_hours` = the chain threshold the rows were built with (config
    chain_break_ground_time_hours, or the build_gold --chain-hours override): when given, the
    ground time of every valid link is checked against it (chain_threshold_check)."""
    status = "x_prev_status"
    extra = [chain_threshold_check(chain_hours)] if chain_hours is not None else []
    return pa.DataFrameSchema(
        {name: _gold_column(kind, rule) for name, kind, rule in GOLD_COLUMNS},
        strict=True,
        checks=[
            pa.Check(_all_prefixed, element_wise=False,
                     error="every Gold column must start with id_ / x_ / ts_ / y_ / aux_"),
            pa.Check(lambda df: ts_before_t_pred(df, margins),
                     error="an input timestamp is after T_pred - margin (leakage)"),
            pa.Check(lambda df: df["x_prev_dep_delay"].isna()
                     | df[status].isin(["arrived", "in the air"]),
                     error="previous departure delay given while not known at T_pred"),
            pa.Check(lambda df: df["x_prev_arr_delay"].isna() | df[status].eq("arrived"),
                     error="previous arrival delay given while not known at T_pred"),
            pa.Check(lambda df: df["x_prev_known_min_delay"].isna()
                     | df[status].eq("late, still on the ground"),
                     error="known minimum delay given for another status"),
            pa.Check(lambda df: df["x_has_prev"]
                     == ~df[status].isin(["broken link", "no previous leg"]),
                     error="x_has_prev must agree with x_prev_status"),
            # aircraft-swap details (break reason, buffer of a broken link) are never inputs
            pa.Check(lambda df: df["x_has_prev"] == df["aux_prev_break_reason_sched"].isna(),
                     error="aux_prev_break_reason_sched must be empty exactly on valid links"),
            pa.Check(lambda df: df["x_has_prev"] | df["x_buffer_min"].isna(),
                     error="x_buffer_min given on a broken link (aircraft-swap detail)"),
            pa.Check(lambda df: ~df["x_has_prev"]
                     | df["x_buffer_min"].eq(df["aux_buffer_min_sched"]),
                     error="x_buffer_min must be the scheduled ground time on a valid link"),
            pa.Check(lambda df: df["label_ok"] == (df["aux_cancelled"].eq(0)
                                                  & df["aux_diverted"].eq(0)
                                                  & df["id_t_pred"].notna()
                                                  & df["y_dep_delay"].notna()),
                     error="label_ok = not cancelled, not diverted, with a T_pred and a delay"),
            pa.Check(lambda df: df["next_label_ok"] | df["y_next_dep_delay"].isna(),
                     error="a next-leg label is given while next_label_ok is False"),
            pa.Check(lambda df: ~df["next_label_ok"] | df["label_ok"],
                     error="next_label_ok needs label_ok"),
            *extra,
        ],
    )
