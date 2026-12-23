"""Write docs/data_quality_report.md from the Silver / Gold files and their logs.

Usage (from the repo root, inside the venv):
    python -m src.transform.quality_report

Never edit the report by hand: rerun this command after every rebuild. Every number comes from
<data_dir>/silver, <data_dir>/gold and their JSON logs. The only hand-written facts are the
causes of the three event days (checked in the news, sources listed in EVENT_NOTES).
Reads only; writes one text file under docs/ (no data inside the repo).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.ingest.radar_publish_times import summary as publish_summary
from src.ingest.utils import REPO_ROOT, load_config
from src.transform import load
from src.transform.schemas import GOLD_COLUMNS
from src.transform.silver_io import connect, silver_dir

REPORT = REPO_ROOT / "docs" / "data_quality_report.md"
CANCEL_DAY_PCT = 10.0       # a day is listed when >= 10 % of the hub departures were cancelled
METAR_GAP_DAYS = 7          # a METAR station silent for more than 7 days is listed
SPLIT_ORDER = {"train": 0, "validation": 1, "test": 2}   # order of the splits everywhere
CANCEL_CODES = {"A": "carrier", "B": "weather", "C": "air traffic system (NAS)", "D": "security"}

# Causes checked in news sources before being written here.
EVENT_NOTES = {
    "it_outage_2024": (
        "Global IT outage of 19 July 2024 (faulty CrowdStrike update on Windows computers). "
        "Most airlines recovered in a day; Delta cancelled thousands of flights until ~25 July.",
        ["https://news.delta.com/tags/july-2024-operation",
         "https://www.cbsnews.com/news/delta-crowdstrike-outage-flight-status"]),
    "shutdown_faa_cuts_2025": (
        "FAA order to cut flights at 40 busy airports during the 2025 government shutdown "
        "(4 % from Friday 7 November, rising to 10 % on 14 November).",
        ["https://www.npr.org/2025/11/07/nx-s1-5601586/flight-cuts-government-shutdown",
         "https://www.axios.com/2025/11/05/flights-delays-airports-cancellations-faa"]),
    "winter_storm_2026_01": (
        "Large winter storm from the Southern Rockies to New England; more than 11,000 US "
        "flights cancelled on Sunday 25 January 2026. In the VALIDATION period.",
        ["https://www.cbsnews.com/news/flight-cancellations-today-sunday-most-since-covid-"
         "pandemic-winter-storm/",
         "https://www.wcax.com/2026/01/25/us-airlines-airports-brace-brutal-travel-day-amid-"
         "massive-winter-storm/"]),
}
# What a missing value MEANS for some inputs (it is not always "unknown").
NAN_MEANING = [
    ("gust", "no gust reported / forecast (not missing)"),
    ("ceiling", "no ceiling (sky not covered more than half): not missing"),
    ("x_prev_dep_delay", "not known at T_pred (by design) or no valid previous leg"),
    ("x_prev_arr_delay", "not known at T_pred (by design) or no valid previous leg"),
    ("x_prev_known_min_delay", "only for 'late, still on the ground'"),
    ("x_buffer_min", "broken link or no previous leg (a broken link's buffer is an aircraft-swap "
                     "detail: analysis only, section 11)"),
    ("x_chain_max_known_delay", "first leg of its chain, or nothing known yet"),
    ("x_net_late_share", "no departure scheduled in the 2 h before T_pred (night)"),
    ("radar_trend", "newest or oldest frame missing or written after T_pred"),
    ("_taf_", "not covered (no TAF station / beyond 24 h): see x_*_taf_covered"),
    ("_metar_", "no usable METAR: see x_*_metar_ok"),
    ("radar", "no usable image (missing, or written after T_pred): see x_*_radar_n_frames"),
]


# ---- small helpers -----------------------------------------------------------------------------

def fmt(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int) or (hasattr(value, "is_integer") and isinstance(value, float)
                                  and value.is_integer() and abs(value) >= 1000):
        return f"{int(value):,}"
    if isinstance(value, float):
        return f"{value:,.2f}"
    if hasattr(value, "item"):
        return fmt(value.item())
    return str(value)


def md_table(df: pd.DataFrame) -> str:
    """A pandas table as a Markdown table (no extra package needed)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |"
              for row in df.itertuples(index=False)]
    return "\n".join(lines)


def read_logs(folder: Path, prefix: str) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(folder.glob(f"{prefix}_*.json"))]


def pct(part, whole) -> float:
    return round(100 * part / whole, 2) if whole else float("nan")


# ---- sections ------------------------------------------------------------------------------------

def funnel(cfg: dict, gold_logs: dict) -> str:
    logs = read_logs(silver_dir(cfg) / "_logs", "flights")
    rows = []
    for log in logs:
        month = log["month"]
        g = gold_logs.get(month)
        rows.append({"month": month, "BTS raw rows": log["rows_in"],
                     "Silver rows": log["rows_out"], "hub departures": log["hub_departures"],
                     "Gold rows": g["rows_out"] if g else None,
                     "Gold": "built" if g else "not built yet"})
    df = pd.DataFrame(rows)
    total = {"month": "**total**", "BTS raw rows": df["BTS raw rows"].sum(),
             "Silver rows": df["Silver rows"].sum(), "hub departures": df["hub departures"].sum(),
             "Gold rows": df["Gold rows"].sum(min_count=1), "Gold": ""}
    df = pd.concat([df, pd.DataFrame([total])], ignore_index=True)
    sdir = silver_dir(cfg) / "_logs"
    metar = read_logs(sdir, "metar")
    taf = [lg for lg in read_logs(sdir, "taf") if lg.get("station")]
    taf_all = json.loads((sdir / "taf_all.json").read_text(encoding="utf-8"))
    radar = read_logs(sdir, "radar")
    taf_groups_dropped = sum(lg.get("groups_dropped_with_their_product", 0) for lg in taf)
    dropped: dict[str, int] = {}
    for lg in metar:
        for reason, n in (lg.get("dropped_by_reason") or {}).items():
            dropped[reason] = dropped.get(reason, 0) + n
    weather = pd.DataFrame([
        {"source": "METAR reports", "raw": sum(lg["rows_in"] for lg in metar),
         "Silver": sum(lg["rows_out"] for lg in metar),
         "removed and why": ", ".join(f"{k}: {v:,}" for k, v in dropped.items())},
        {"source": "TAF group rows", "raw": sum(lg["rows_in"] for lg in taf),
         "Silver": taf_all["groups_rows"],
         "removed and why": "groups of a TAF replaced by another product with the same issue "
                            f"time: {taf_groups_dropped:,}"},
        {"source": "TAF products", "raw": sum(lg.get("products_in", 0) for lg in taf),
         "Silver": taf_all["products_rows"],
         "removed and why": "same station and issue time: the highest product_id is kept"},
        {"source": "radar crops", "raw": sum(lg["rows_in"] for lg in radar),
         "Silver": sum(lg["rows_out"] for lg in radar), "removed and why": "none"},
    ])
    return ("## 1. Rows per step (raw → Silver → Gold)\n\n"
            "Gold = one row per **hub departure** (cancelled and diverted flights included, "
            "with `label_ok = False`). Silver keeps every BTS row.\n\n"
            + md_table(df) + "\n\n" + md_table(weather) + "\n")


def labels_section(con, flights: str, gold_logs: dict) -> str:
    q = con.execute(f"""
        SELECT split, count(*) AS hub_departures,
               count(*) FILTER (WHERE Cancelled = 1) AS cancelled,
               count(*) FILTER (WHERE Cancelled = 0 AND Diverted = 1) AS diverted,
               count(*) FILTER (WHERE Cancelled = 0 AND Diverted = 0
                                AND sched_dep_utc IS NULL) AS no_t_pred,
               count(*) FILTER (WHERE Cancelled = 0 AND Diverted = 0
                                AND sched_dep_utc IS NOT NULL) AS usable_labels
        FROM {flights} WHERE is_hub_departure GROUP BY split
        ORDER BY CASE split WHEN 'train' THEN 1 WHEN 'validation' THEN 2 ELSE 3 END""").df()
    built = pd.DataFrame([{"month": m, **{k: g["label_issue"].get(k, 0) for k in
                                          ["cancelled", "diverted", "no_t_pred"]},
                           "label_ok": g["label_ok"]} for m, g in sorted(gold_logs.items())])
    return ("## 2. Rows not usable as delay labels, and why\n\n"
            "A cancelled or diverted flight is **never** a delay label "
            "(docs/project_plan.md, Phase 2). "
            "A flight without a UTC departure (`dst_ambiguous`: the local time happens twice in "
            "November) has no `T_pred`: kept and flagged, excluded from training. Counts over "
            "**all** months (from Silver):\n\n" + md_table(q)
            + "\n\nSame counts in the Gold months built so far (must agree with Silver):\n\n"
            + (md_table(built) if len(built) else "_no Gold month built yet_") + "\n")


def match_rates(gold_logs: dict) -> str:
    rows, reasons = [], []
    for month, g in sorted(gold_logs.items()):
        flown = g["flown"]

        def ok(key, value="ok", g=g, flown=flown):
            return pct(g[key].get(value, 0), flown)
        rows.append({
            "month": month, "flown": flown,
            "prev. leg valid (inputs)": g["prev_has_prev_inputs_pct"],
            "prev. leg valid (all rules)": g["prev_link_valid_full_pct"],
            "METAR o": ok("o_metar_status"), "METAR d": ok("d_metar_status"),
            "TAF o": ok("o_taf_status"), "TAF d": ok("d_taf_status"),
            "radar o (newest)": ok("o_radar_status_lag0"),
            "radar d (newest)": ok("d_radar_status_lag0"),
            "next-leg label": g["next_label_ok_pct_of_flown"],
        })
        for key, label in [("prev_break_reason_sched", "previous leg (inputs)"),
                           ("o_metar_status", "METAR origin"), ("d_metar_status", "METAR dest."),
                           ("o_taf_status", "TAF origin"), ("d_taf_status", "TAF dest."),
                           ("o_radar_status_lag0", "radar origin (newest frame)"),
                           ("d_radar_status_lag0", "radar dest. (newest frame)"),
                           ("next_label_issue", "next-leg label")]:
            misses = {k: v for k, v in g[key].items() if k not in ("ok", "<NA>")}
            if misses:
                reasons.append({"month": month, "join": label,
                                "misses (flights)": ", ".join(f"{k}: {v:,}"
                                                              for k, v in misses.items())})
    if not rows:
        return "## 3. Match rates per month\n\n_no Gold month built yet_\n"
    return ("## 3. Match rates per month (Gold months built)\n\n"
            "Share of **flown** hub departures (not cancelled, not diverted) for which the join "
            "found something usable, in %. o = origin, d = destination. Golden rule 5: every "
            "miss has a reason (second table).\n\n"
            "Previous leg: *inputs* = the link rules known in advance (airport, ground time); "
            "*all rules* = `link_rules` with the previous leg's cancellation / diversion "
            "(used for the propagation label and analysis only: those events can happen after "
            "`T_pred`, see section 9).\n\n"
            + md_table(pd.DataFrame(rows)) + "\n\n" + md_table(pd.DataFrame(reasons)) + "\n")


def missing_values(con, gold_glob: str | None) -> str:
    if gold_glob is None:
        return "## 4. Missing values per input\n\n_no Gold month built yet_\n"
    inputs = [n for n, _k, _r in GOLD_COLUMNS if n.startswith("x_")]
    exprs = ", ".join(f"avg(CASE WHEN \"{c}\" IS NULL THEN 1.0 ELSE 0 END) AS \"{c}\""
                      for c in inputs)
    df = con.execute(f"SELECT id_split AS split, count(*) AS n, {exprs} FROM {gold_glob} "
                     f"WHERE label_ok GROUP BY 1").df().set_index("split")
    table = (100 * df[inputs].T).round(2)
    splits = [s for s in SPLIT_ORDER if s in df.index]
    table = table[splits]
    table.insert(0, "input", table.index)
    any_missing = table.drop(columns="input").max(axis=1) > 0
    table["a missing value means"] = [next((m for key, m in NAN_MEANING if key in c), "")
                                      if missing else "" for c, missing in any_missing.items()]
    rows_per_split = ", ".join(f"{s}: {int(df.at[s, 'n']):,}" for s in splits)
    return ("## 4. Missing values per input (x_ columns), per split, in %\n\n"
            f"Rows with `label_ok` in the Gold months built so far ({rows_per_split}). "
            "A missing value is not always a hole: for gusts and ceilings it means *none*; for "
            "the previous leg it means *not known at T_pred* (Golden rule 2: never filled).\n\n"
            + md_table(table.reset_index(drop=True)) + "\n")


def season(con, flights: str) -> str:
    per_split = con.execute(f"""
        SELECT split, count(*) AS departures_not_cancelled, round(100 * avg(y_DepDel15), 1)
               AS late_pct
        FROM {flights} WHERE is_hub_departure AND Cancelled = 0 GROUP BY 1
        ORDER BY CASE split WHEN 'train' THEN 1 WHEN 'validation' THEN 2 ELSE 3 END""").df()
    per_month = con.execute(f"""
        SELECT strftime(FlightDate, '%Y-%m') AS month, any_value(split) AS split,
               count(*) AS departures_not_cancelled, round(100 * avg(y_DepDel15), 1) AS late_pct
        FROM {flights} WHERE is_hub_departure AND Cancelled = 0 GROUP BY 1 ORDER BY 1""").df()
    return ("## 5. Season profile: share of hub departures >= 15 min late\n\n"
            + md_table(per_split) + "\n\n"
            "**The validation months are winter (January–February 2026) and the test months "
            "spring–summer (March–August 2026).** Summer has more thunderstorms and more "
            "traffic, so the test period has more late flights than validation: a decision "
            "threshold chosen on validation may shift on test. Report it with the results.\n\n"
            + md_table(per_month) + "\n")


def event_days(con, flights: str, cfg: dict) -> str:
    days = con.execute(f"""
        SELECT strftime(FlightDate, '%Y-%m-%d') AS day, any_value(split) AS split,
               count(*) AS hub_departures,
               round(100 * avg(Cancelled), 1) AS cancelled_pct,
               mode(aux_CancellationCode) FILTER (WHERE Cancelled = 1) AS main_code
        FROM {flights} WHERE is_hub_departure GROUP BY 1
        HAVING 100 * avg(Cancelled) >= {CANCEL_DAY_PCT} ORDER BY 1""").df()
    days["main_code"] = days["main_code"].astype("object")
    events = cfg.get("event_days") or []

    def event_of(day):
        return next((e["name"] for e in events
                     if pd.Timestamp(e["first_day"]) <= pd.Timestamp(day)
                     <= pd.Timestamp(e["last_day"])), "")
    days["main_code"] = days["main_code"].map(lambda c: f"{c} ({CANCEL_CODES.get(c, '?')})")
    days["event (config event_days)"] = days["day"].map(event_of)
    lines = ["## 6. Event days\n",
             f"Days with at least {CANCEL_DAY_PCT:.0f} % of the hub departures cancelled (all "
             "months, Silver). Every day is **kept**; the three named events are flagged in "
             "`aux_event_day` (analysis only, never an input). Cancelled flights are not delay "
             "labels, so on those days the flights left are a **biased sample** (the worst "
             "cases were removed). Days with code B (weather) and no name are ordinary weather "
             "days: the model should learn them.\n", md_table(days), ""]
    for e in events:
        note, sources = EVENT_NOTES.get(e["name"], ("(cause not checked yet)", []))
        stats = con.execute(f"""
            SELECT round(100 * max(c), 1), any_value(code) FROM (
                SELECT FlightDate, avg(Cancelled) AS c,
                       mode(aux_CancellationCode) FILTER (WHERE Cancelled = 1) AS code
                FROM {flights} WHERE is_hub_departure
                  AND FlightDate BETWEEN '{e['first_day']}' AND '{e['last_day']}' GROUP BY 1)
            """).fetchone()
        lines.append(f"- **{e['name']}** ({e['first_day']} → {e['last_day']}): {note} "
                     f"Highest daily cancellation share of hub departures: {stats[0]} % "
                     f"(main code {stats[1]}). Sources: "
                     + ", ".join(f"[{i + 1}]({u})" for i, u in enumerate(sources)))
    it = con.execute(f"""
        SELECT strftime(FlightDate, '%m-%d') AS d, round(100 * avg(Cancelled), 1)
        FROM {flights} WHERE is_hub_departure AND Reporting_Airline = 'DL'
          AND FlightDate BETWEEN '2024-07-19' AND '2024-07-23' GROUP BY 1 ORDER BY 1""").fetchall()
    lines.append("\nDelta (DL) hub departures cancelled, July 2024: "
                 + ", ".join(f"{d}: {p} %" for d, p in it) + ".")
    return "\n".join(lines) + "\n"


def airlines(con, flights: str) -> str:
    df = con.execute(f"""
        SELECT Reporting_Airline AS airline, strftime(min(FlightDate), '%Y-%m') AS first_month,
               strftime(max(FlightDate), '%Y-%m') AS last_month, count(*) AS hub_departures
        FROM {flights} WHERE is_hub_departure GROUP BY 1 ORDER BY 3, 1""").df()
    last = df["last_month"].max()
    gone = df[df["last_month"] < last]
    return ("## 7. Airline changes\n\n"
            "Airlines whose reports stop before the last month: their category disappears "
            "(a model must not rely on it in the test period).\n\n" + md_table(gone)
            + f"\n\n{len(df) - len(gone)} other airlines report until {last}.\n")


def known_gaps(con, cfg: dict, gold_logs: dict) -> str:
    raw = Path(cfg["data_dir"]) / "raw" / "radar_crops"
    missing = [ln.strip() for ln in (raw / "missing_files.txt").read_text().splitlines()
               if ln.strip()] if (raw / "missing_files.txt").exists() else []
    skipped = sorted(load.radar_skipped_airports(cfg))
    sdir = silver_dir(cfg) / "_logs"
    no_taf = sorted(lg["station"] for lg in read_logs(sdir, "taf")
                    if lg.get("station") and lg.get("rows_in") == 0)
    metar_logs = {lg["station"]: lg for lg in read_logs(sdir, "metar")}
    m = silver_dir(cfg).as_posix()
    gaps = con.execute(f"""
        WITH t AS (SELECT station, valid, lag(valid) OVER (PARTITION BY station ORDER BY valid)
                   AS prev FROM read_parquet('{m}/metar/*.parquet'))
        SELECT station, strftime(prev, '%Y-%m-%d') AS silent_from,
               strftime(valid, '%Y-%m-%d') AS back_on,
               round(epoch(valid - prev) / 86400, 1) AS days
        FROM t WHERE valid - prev > INTERVAL {METAR_GAP_DAYS} DAY
        ORDER BY days DESC, station, silent_from""").df()
    span = pd.DataFrame([{"station": s, "first report": str(lg.get("first_valid", ""))[:10],
                          "last report": str(lg.get("last_valid", ""))[:10]}
                         for s, lg in metar_logs.items() if s in ("WYS", "ROW")])
    backfill = sum(g.get(f"{s}_metar_backfill", 0) for g in gold_logs.values() for s in "od")
    fibi_skipped = {s: sum(g.get(f"{s}_metar_skipped_fibi", 0) for g in gold_logs.values())
                    for s in "od"}
    metar_skipped = pd.DataFrame([
        {"month": mo, "side": s, "flights": g[f"{s}_metar_skipped_failed"],
         "extra age, median (min)": g[f"{s}_metar_extra_age_min"].get("p50"),
         "extra age, max (min)": g[f"{s}_metar_extra_age_min"].get("p100")}
        for mo, g in sorted(gold_logs.items()) for s in "od"])
    fails = con.execute(f"""
        SELECT count(*) FILTER (WHERE NOT parse_ok) AS failed,
               count(*) FILTER (WHERE NOT parse_ok AND metar LIKE '%IEM_GHCNH%') AS failed_backfill,
               count(*) FILTER (WHERE metar LIKE '%IEM_GHCNH%') AS backfill
        FROM read_parquet('{m}/metar/*.parquet')""").fetchone()
    fibi = con.execute(f"""
        SELECT count(*) FILTER (WHERE parse_ok),
               count(*) FILTER (WHERE parse_ok AND metar LIKE '%IEM_GHCNH%')
        FROM read_parquet('{m}/metar/*.parquet') WHERE regexp_matches(metar, '\\bFIBI\\b')
        """).fetchone()
    hours = sorted({f[4:14] for f in missing if f.startswith(cfg["radar"]["product"])})
    return "\n".join([
        "## 8. Known gaps (kept, flagged, never filled)\n",
        f"- **Radar images missing on the server:** {len(missing)} hourly images (404, cannot "
        f"be downloaded), from {hours[0] if hours else '-'} to {hours[-1] if hours else '-'} "
        "UTC (YYYYMMDDHH), in the **test** period. Flights departing 2026-04-01 22:00 → "
        "04-02 18:59 UTC miss at least one frame (`aux_*_radar_status_lag*` = image missing on "
        "server). Outside this gap, an origin image is only missing when it was published "
        "after `T_pred` (section 10). The fusion model hides the whole radar source (images "
        "and radar numbers) on some flights during training, to prepare for such gaps.",
        f"- **Airports outside the radar composite** ({len(skipped)}): {', '.join(skipped)} "
        "(Alaska, Hawaii, Puerto Rico, Virgin Islands). Destination radar missing for their "
        "flights in every split.",
        f"- **Airports without any TAF** ({len(no_taf)}): {', '.join(no_taf)} "
        "(`aux_d_taf_status` = no_taf_station).",
        f"- **METAR stations silent for more than {METAR_GAP_DAYS} days** (all stations, whole "
        "period; flights then get `no_report` or `too_old`, older than 24 h):\n\n"
        + md_table(gaps) + "\n",
        "- **WYS / ROW METAR coverage:**\n\n" + md_table(span) + "\n",
        f"- **METAR reports that could not be read:** {fails[0]:,} in Silver, of which "
        f"{fails[1]:,} are IEM backfill copies (`IEM_GHCNH`, {fails[2]:,} such copies in all). "
        "Gold uses the last READABLE report (otherwise one bad report would blank every METAR "
        "number). Flights (o = origin side, d = destination side) whose newest report could "
        "not be read, and how much older their METAR became:\n\n"
        + (md_table(metar_skipped) if len(metar_skipped) else "_no Gold month yet_") + "\n",
        f"- **IEM backfill METARs** (2023-12 → 2025-03, training only) used by {backfill:,} "
        "flight sides in the Gold months built (`aux_*_metar_backfill`): real observations, "
        "but they make training METARs slightly fresher than test ones.",
        f"- **FIBI METARs** (remark \"filed but impracticable to transmit\": not sent on time, "
        f"real arrival time unknown): {fibi[0]:,} readable reports in Silver ({fibi[1]:,} of them "
        "IEM backfill copies). **Never used as inputs**: Gold skips them like an unreadable "
        "report (the previous usable report, same 24 h limit). Flown flights where a newer FIBI "
        f"report was passed over (`aux_*_metar_skipped_fibi`): origin {fibi_skipped['o']:,}, "
        f"destination {fibi_skipped['d']:,}.",
        "- **Time flags of hub departures** (Silver, all months): 7 `dst_ambiguous` (no "
        "`T_pred`), 5 `invalid_duration` (no scheduled arrival: destination TAF and next-leg "
        "link unknown), 248 `sched_inconsistent` (kept, arrival = departure + duration).",
    ]) + "\n"


def leakage_section(gold_logs: dict) -> str:
    rows = [{"month": m,
             "valid for inputs, broken by all rules": sum(
                 g["prev_valid_for_inputs_but_broken_full"].values()),
             **{f"of which {k}": v for k, v in g["prev_valid_for_inputs_but_broken_full"].items()}}
            for m, g in sorted(gold_logs.items())]
    return ("## 9. Leakage guards checked in Gold\n\n"
            "- Every `ts_` column (the moment an input became known) is <= `T_pred` minus the "
            "margin of its source: checked by the pandera schema on every month "
            "(`schemas.gold_schema`) and by `tests/test_gold.py`.\n"
            "- **Previous leg cancelled or diverted:** `link_rules` breaks such a link, but the "
            "event can happen after `T_pred` (a diversion during the previous flight, a late "
            "cancellation). The inputs therefore use only the schedule rules and see what is "
            "visible at `T_pred` (left or not, landed or not). Flights where this matters:\n\n"
            + (md_table(pd.DataFrame(rows).fillna(0)) if rows else "_no Gold month yet_")
            + "\n\n- Radar frames: a frame is used only if its national image was written on "
            "IEM at or before `T_pred` minus the radar margin (section 10); `ts_*_radar` = the "
            "publication time of the newest frame used.\n"
            "- Network state, traffic counts: a flight leaving after `T_pred` never "
            "counts by its real delay; cancelled flights count in the schedule (tests "
            "`test_network_state_ignores_future`, `test_traffic_counts_include_cancelled`).\n"
            "- **Aircraft swaps:** the break reason of a broken previous-leg link and its "
            "scheduled buffer (an overlap or another airport mostly means a swap, maybe decided "
            "after `T_pred`) are analysis only (section 11).\n"
            "- Propagation label: a training row whose next leg is in the validation period "
            "(and validation → test) has `next_label_ok = False` (split embargo).\n")


PUBLICATION_KEYS = ["flown", "radar_published_late_flights", "radar_published_late_newest_flights",
                    "o_radar_published_late_any", "d_radar_published_late_any",
                    "o_radar_published_late_newest", "d_radar_published_late_newest",
                    "radar_used_frames_without_published"]


def radar_publication(cfg: dict, gold_logs: dict) -> str:
    """Section 10: when the radar images were written on IEM, and the frames Gold did not use
    because they were written after T_pred - margin."""
    publish = load.read_radar_publish_times(cfg, hourly_only=False)
    title = "## 10. Radar publication check\n\n"
    if publish.empty:
        return (title + "_raw/radar_publish_times.parquet missing: run "
                "`python -m src.ingest.radar_publish_times`_\n")
    info = publish_summary(publish)
    late = pd.DataFrame(info["late_list"], columns=["image stamp (UTC)", "written after it (min)"])
    per_split: dict[str, dict] = {}
    for g in gold_logs.values():
        split = next(iter(g["split"]))                 # one split per month
        acc = per_split.setdefault(split, {"split": split})
        for key in PUBLICATION_KEYS:
            acc[key] = acc.get(key, 0) + g.get(key, 0)
    rows = [{"split": a["split"], "flown": a["flown"],
             "flights with >= 1 frame published late": a["radar_published_late_flights"],
             "%": pct(a["radar_published_late_flights"], a["flown"]),
             "newest frame published late": a["radar_published_late_newest_flights"],
             "origin (any / newest)": f"{a['o_radar_published_late_any']:,} / "
                                      f"{a['o_radar_published_late_newest']:,}",
             "destination (any / newest)": f"{a['d_radar_published_late_any']:,} / "
                                           f"{a['d_radar_published_late_newest']:,}",
             "used frames without publication time": a["radar_used_frames_without_published"]}
            for a in sorted(per_split.values(), key=lambda a: SPLIT_ORDER.get(a["split"], 9))]
    return (title
            + "The IEM archive listing gives the time each image was written (\"Last "
            "modified\", Iowa local time, to the minute; `raw/radar_publish_times.parquet`, "
            "`published_utc` = end of the listed minute in UTC). "
            f"{info['days']} days, {info['rows']:,} n0q images, {info['hourly']:,} hourly; "
            f"{info['hourly_published_before_stamp_pct']} % of the hourly images were written "
            f"at or before their stamp (median {info['hourly_median_lead_min']} min before); "
            f"images without a publication time: {info['rows_without_published']}.\n\n"
            f"**{info['hourly_published_after_stamp']} hourly images were written after their "
            f"stamp** ({info['hourly_late_days']} days, {info['hourly_late_over_1h']} more than "
            "1 h late: regenerated after an IEM outage). A margin cannot remove them, so every "
            "frame is checked: a frame written after `T_pred` - radar margin gets the status "
            "`published after T_pred` and counts exactly like a missing frame.\n\n"
            + md_table(late) + "\n\n"
            "Flown hub departures (Gold months built) with at least one radar frame (origin or "
            "destination, 3 frames each) published after `T_pred`:\n\n"
            + (md_table(pd.DataFrame(rows)) if rows else "_no Gold month yet_") + "\n")


SWAP_IN_AIR = "of which: previous leg in the air"
SWAP_OVERLAP = "of which: scheduled buffer < 0 (overlap)"
SWAP_ORDER = ["valid link", SWAP_IN_AIR, "ground_too_long", "ground_too_short", SWAP_OVERLAP,
              "airport_mismatch"]


def _signed(value: float) -> str:
    """+66 / -2 / +5.5: a delay in minutes with its sign, no useless decimal."""
    return f"{value:+.0f}" if float(value).is_integer() else f"{value:+.1f}"


def aircraft_swaps(con, gold_glob: str | None) -> str:
    """Section 11: the previous-leg link patterns that mostly mean an aircraft swap, with the
    delay profile of each pattern on the training rows (label_ok)."""
    title = "## 11. Aircraft swaps in the chain\n\n"
    if gold_glob is None:
        return title + "_no Gold month built yet_\n"
    train = f"FROM {gold_glob} WHERE label_ok AND id_split = 'train'"
    stats = ("count(*) AS rows, 100 * avg(y_dep_del15) AS late_pct, "
             "median(y_dep_delay) AS median_delay, avg(y_dep_delay) AS mean_delay")
    df = con.execute(f"""
        SELECT coalesce(aux_prev_break_reason_sched, 'valid link') AS link, {stats}
        {train} GROUP BY 1
        UNION ALL SELECT '{SWAP_IN_AIR}', {stats} {train} AND x_prev_status = 'in the air'
        UNION ALL SELECT '{SWAP_OVERLAP}', {stats} {train} AND aux_buffer_min_sched < 0""").df()
    total = int(df.loc[~df["link"].isin([SWAP_IN_AIR, SWAP_OVERLAP]), "rows"].sum())
    # fixed order for the main lines (each "of which" under its own line), the rest by size
    order = df["link"].map({k: i for i, k in enumerate(SWAP_ORDER)}).fillna(len(SWAP_ORDER))
    df = df.assign(order=order, neg_rows=-df["rows"]).sort_values(["order", "neg_rows"])
    table = pd.DataFrame({
        "previous-leg link (schedule rules)": df["link"],
        "rows": df["rows"],
        "share (%)": [f"{100 * n / total:.1f}" for n in df["rows"]],
        "late >= 15 min (%)": [f"{v:.1f}" for v in df["late_pct"]],
        "median delay (min)": [_signed(v) for v in df["median_delay"]],
        "mean delay (min)": [f"{v:+.1f}" for v in df["mean_delay"]]})
    return (title
            + "BTS `Tail_Number` is the aircraft that **really flew**, not the one planned at "
            "`T_pred`. A planned rotation never puts one aircraft on two overlapping legs, so an "
            "overlap (scheduled buffer < 0) or a previous leg at another airport mostly exists "
            "because the airline **swapped aircraft** (or a leg is missing from BTS). BTS does "
            "not say when the swap was decided: it may be after `T_pred`. Like a cancelled or "
            "diverted previous leg (section 9), these details are therefore **analysis only**: "
            "the break reason is in `aux_prev_break_reason_sched`, the scheduled ground time of "
            "every same-airport link in `aux_buffer_min_sched`; the inputs only see "
            "`x_prev_status = broken link`, and `x_buffer_min` is empty on every broken link "
            "(docs/project_plan.md §23).\n\n"
            f"Training rows with `label_ok` ({total:,}), by the schedule link rules at "
            "`T_pred`. An \"of which\" line is part of the line just above it (not counted twice "
            "in the total):\n\n"
            + md_table(table.reset_index(drop=True)) + "\n\n"
            "Compare the share of late flights of each line with the valid links: that "
            "difference is what these details would tell a model, and it comes from what the "
            "airline did, maybe after `T_pred`.\n")


# ---- main ---------------------------------------------------------------------------------------

def build_report(cfg: dict) -> str:
    con = connect()
    gold_dir = Path(cfg["data_dir"]) / "gold"
    gold_logs = {lg["month"]: lg for lg in read_logs(gold_dir / "_logs", "gold")}
    gold_files = sorted(gold_dir.glob("gold_????_??.parquet"))
    gold_glob = (f"read_parquet([{', '.join(repr(p.as_posix()) for p in gold_files)}])"
                 if gold_files else None)
    flights = f"read_parquet('{silver_dir(cfg).as_posix()}/flights/*.parquet')"
    margins = cfg["availability_margin_minutes"]
    built = ", ".join(sorted(gold_logs)) or "none"
    header = (
        "# Data-quality report\n\n"
        "> Generated by `python -m src.transform.quality_report` on "
        f"{pd.Timestamp.now():%Y-%m-%d %H:%M}. **Do not edit by hand**: rerun the command.\n\n"
        f"- Availability margins (minutes): {margins}"
        + (" (all 0 = the written rule \"at or before T_pred\"; still to be decided)"
           if not any(margins.values()) else
           " (margin = p95 of the measured delay rounded up to 5 min; radar 0 + a per-frame "
           "publication check, section 10; reasons in docs/project_plan.md §23)") + "\n"
        f"- Gold months built: {built}. Sections 3, 4, 9, 10 and 11 cover these months only; "
        "the other sections cover every month (from Silver).\n"
        f"- Chain threshold: {cfg['chain_break_ground_time_hours']} h; T_pred = scheduled "
        f"departure − {cfg['t_pred_hours_before_departure']} h.\n")
    sections = [header, funnel(cfg, gold_logs), labels_section(con, flights, gold_logs),
                match_rates(gold_logs), missing_values(con, gold_glob), season(con, flights),
                event_days(con, flights, cfg), airlines(con, flights),
                known_gaps(con, cfg, gold_logs), leakage_section(gold_logs),
                radar_publication(cfg, gold_logs), aircraft_swaps(con, gold_glob)]
    return "\n".join(sections)


def main() -> None:
    cfg = load_config()
    text = build_report(cfg)
    REPORT.write_text(text, encoding="utf-8")
    print(f"written: {REPORT} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
