"""Phase 3 units: WHICH METAR report, TAF groups and radar frames each flight uses, as keys.

A unit is computed once (its embedding is cached, src/models/embed.py) and shared by every
flight that uses it:
- METAR unit = the report Gold chose: station + ts_*_metar (key 'ATL|202507011652'), only when
  aux_*_metar_status = 'ok';
- TAF unit = the groups in force at the target time (scheduled departure at the origin,
  scheduled arrival at the destination) of the product Gold chose (station +
  aux_*_taf_product_id), only when aux_*_taf_status = 'ok'; key = station | product_id | file
  rows of the groups in force, so two targets with the same groups share one unit;
- radar unit = airport + frames lag2, lag1, lag0 (key = the lag0 crop key, 'ATL_2025071520'),
  only when ALL three aux_*_radar_status_lag* are 'ok' (otherwise that radar is masked).
A flight without a unit for a slot has NULL there: the model masks that slot.

Golden rule 2: every unit was chosen by Gold, whose schema checks ts_ <= T_pred - margin; the
TAF target times are scheduled times (known in advance). Nothing here looks at a label.
Test lock: rows are read with data.read_label_ok (test months raise TestSetLocked). Phase 4
adds the test months once, with the same functions.

Writes <phase3_dir>/units/: flight_units.parquet (one row per label_ok flight), metar_units /
taf_units / radar_units.parquet (one row per unit, with its texts and whether training /
validation flights use it) and units_log.json.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import radar_image, weather_text
from src.ingest.utils import REPO_ROOT
from src.models import data
from src.models.tracking import _outside_repo
from src.transform.silver_io import (
    Timer,
    connect,
    months_between,
    run_sql,
    silver_dir,
    write_parquet,
)

SQL_DIR = REPO_ROOT / "sql" / "phase3"
SIDES = {"o": ("id_origin_airport_id", "id_sched_dep_utc"),     # side -> (airport, TAF target)
         "d": ("id_dest_airport_id", "id_sched_arr_utc")}
TEXT_SLOTS = ("o_metar", "o_taf", "d_metar", "d_taf")
RADAR_SLOTS = ("o_radar", "d_radar")
SLOTS = TEXT_SLOTS + RADAR_SLOTS
UNIT_COLUMNS = [   # Gold columns read to find the units (never model inputs)
    "id_flight_key", "id_split", "id_date", "id_origin_airport_id", "id_dest_airport_id",
    "id_sched_dep_utc", "id_sched_arr_utc",
    *[f"ts_{s}_metar" for s in "od"], *[f"aux_{s}_metar_status" for s in "od"],
    *[f"aux_{s}_taf_status" for s in "od"], *[f"aux_{s}_taf_product_id" for s in "od"],
    *[f"id_{s}_crop_key_lag{lag}" for s in "od" for lag in radar_image.LAGS],
    *[f"aux_{s}_radar_status_lag{lag}" for s in "od" for lag in radar_image.LAGS]]


def phase3_dir(cfg: dict) -> Path:
    """<phase3_dir> from config.yaml (default <data_dir>/phase3), never inside the repo."""
    path = Path(cfg.get("phase3_dir") or Path(cfg["data_dir"]) / "phase3")
    return _outside_repo(path, "phase3_dir")


def units_dir(cfg: dict) -> Path:
    return phase3_dir(cfg) / "units"


def text_sha(text: str) -> str:
    """Key of one text in the embedding cache (identical texts are embedded once)."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def metar_key(station: str, valid: pd.Timestamp) -> str:
    return f"{station}|{valid:%Y%m%d%H%M}"


# ---- per flight (pure) --------------------------------------------------------------------------

def flight_slots(rows: pd.DataFrame, station_of: dict) -> pd.DataFrame:
    """One row per flight: the METAR unit key, the TAF target (station, product_id, target
    time) and the radar unit key of each side; NULL where the slot is masked.
    station_of: BTS AirportID -> weather station code (Silver airports.parquet)."""
    out = pd.DataFrame({"id_flight_key": rows["id_flight_key"].to_numpy(),
                        "id_split": rows["id_split"].astype(str).to_numpy()})
    for side, (airport_col, target_col) in SIDES.items():
        # the Gold reader gives numbers as float32: AirportIDs (< 2^24) are exact, cast back
        station = rows[airport_col].astype("int64").map(station_of).astype("object")
        # METAR: the report Gold chose (its time is ts_*_metar, given exactly when status ok)
        ok = rows[f"aux_{side}_metar_status"].astype(str).eq("ok").to_numpy()
        ts = rows[f"ts_{side}_metar"]
        if (ok != ts.notna().to_numpy()).any():
            raise ValueError(f"ts_{side}_metar must be given exactly when the METAR is ok")
        # same text as metar_key, built for the whole column at once
        keys = station.str.cat(ts.dt.strftime("%Y%m%d%H%M"), sep="|")
        out[f"{side}_metar"] = keys.where(ok).to_numpy()
        # TAF: the product Gold chose, in force at the scheduled departure / arrival
        covered = rows[f"aux_{side}_taf_status"].astype(str).eq("ok").to_numpy()
        out[f"{side}_taf_station"] = np.where(covered, station, None)
        out[f"{side}_taf_product"] = np.where(
            covered, rows[f"aux_{side}_taf_product_id"].astype("object"), None)
        out[f"{side}_taf_target"] = rows[target_col].where(covered).to_numpy()
        # radar: used only if all three frames are ok; unit key = the lag0 crop key
        statuses = [rows[f"aux_{side}_radar_status_lag{lag}"].astype("object")
                    for lag in radar_image.LAGS]
        usable = np.logical_and.reduce([s.eq("ok").to_numpy() for s in statuses])
        lag0 = rows[f"id_{side}_crop_key_lag0"].astype("object").where(usable)
        # check Gold's lag1 / lag2 keys = the same airport 1 / 2 h earlier (radar_image.lag_keys,
        # for the whole column at once)
        parts = lag0.str.rsplit("_", n=1, expand=True) if usable.any() else None
        for lag in (2, 1):
            if parts is None:
                break
            hour = pd.to_datetime(parts[1], format="%Y%m%d%H", utc=True)
            expected = parts[0].str.cat((hour - pd.Timedelta(hours=lag)).dt.strftime(
                "%Y%m%d%H"), sep="_")
            keys = rows[f"id_{side}_crop_key_lag{lag}"].astype("object")
            if (keys.ne(expected) & usable).any():
                raise ValueError(f"id_{side}_crop_key_lag{lag} is not lag0 - {lag} h")
        out[f"{side}_radar"] = lag0.to_numpy()
    return out


# ---- units (DuckDB + text templates) ------------------------------------------------------------

def metar_units(con, needed: pd.DataFrame, metar: pd.DataFrame) -> pd.DataFrame:
    """unit_key, station, valid, raw, decoded for every needed (station, valid). Every
    report must exist in Silver and be readable (Gold chose it among readable ones)."""
    found = run_sql(con, "metar_units", sql_dir=SQL_DIR, needed=needed, metar=metar)
    if found["metar"].isna().any() or not found["parse_ok"].all():
        bad = found[found["metar"].isna() | ~found["parse_ok"].fillna(False)]
        raise ValueError(f"{len(bad)} METAR units not found / not readable in Silver: "
                         f"{bad[['station', 'valid']].head().to_dict('records')}")
    found["unit_key"] = [metar_key(s, v) for s, v in zip(found["station"], found["valid"],
                                                         strict=True)]
    found["raw"] = found["metar"].str.strip()
    decoded = []
    fields = ["metar", "wind_kt", "gust_kt", "vis_sm", "ceiling_ft", "ts_in_weather",
              "ts_in_remarks", "precip", "is_special", "maintenance"]
    for start in range(0, len(found), 200_000):
        for report in found.iloc[start:start + 200_000][fields].to_dict("records"):
            decoded.append(weather_text.metar_sentence(report))
    found["decoded"] = decoded
    return found[["unit_key", "station", "valid", "raw", "decoded"]]


def taf_units(con, targets: pd.DataFrame, groups: pd.DataFrame
              ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(targets with their unit_key, units: unit_key, station, product_id, raw, decoded).
    Every target must have exactly one base group in force (Gold said 'ok')."""
    rows = run_sql(con, "taf_units", sql_dir=SQL_DIR, targets=targets, groups=groups)
    rows["unit_key"] = rows["station"] + "|" + rows["product_id"] + "|" + rows["groups_key"]
    mapping = rows[["station", "product_id", "target", "unit_key", "n_base"]].drop_duplicates(
        ["station", "product_id", "target"])
    if len(mapping) != len(targets) or not mapping["n_base"].eq(1).all():
        raise ValueError(f"TAF targets: {len(targets)} asked, {len(mapping)} with groups in "
                         f"force, {int(mapping['n_base'].ne(1).sum())} without exactly one "
                         "base group (Gold said they were covered)")
    unit_rows = (rows.drop_duplicates(["unit_key", "file_row"])
                 .assign(order=lambda d: (~d["is_base"]).astype(int))
                 .sort_values(["unit_key", "order", "file_row"]))
    fields = ["is_base", "ftype", "raw", "wind_dir", "wind_vrb", "wind_kt", "gust_kt",
              "vis_sm", "vis_plus", "ceiling_ft", "ts", "precip", "prob", "is_tempo"]
    # walk the sorted rows once (a pandas groupby loop is slow for a million units), in chunks
    # so that only 200,000 row dicts exist at a time; a unit cut by a chunk end stays in
    # `current` and is completed by the next chunk
    columns = ["unit_key", "station", "product_id", *fields]
    units, current = [], []

    def flush():
        units.append({"unit_key": current[0]["unit_key"], "station": current[0]["station"],
                      "product_id": current[0]["product_id"],
                      "raw": weather_text.taf_raw(current),
                      "decoded": weather_text.taf_sentence(current)})

    for start in range(0, len(unit_rows), 200_000):
        for record in unit_rows.iloc[start:start + 200_000][columns].to_dict("records"):
            if current and record["unit_key"] != current[0]["unit_key"]:
                flush()
                current = []
            current.append(record)
    if current:
        flush()
    return mapping[["station", "product_id", "target", "unit_key"]], pd.DataFrame(units)


def _usage(slots: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """unit_key, in_train, in_validation: which splits use each unit (any of `columns`)."""
    parts = [slots[["id_split", c]].rename(columns={c: "unit_key"}) for c in columns]
    used = pd.concat(parts, ignore_index=True).dropna(subset=["unit_key"])
    return (used.assign(in_train=used["id_split"].eq("train"),
                        in_validation=used["id_split"].eq("validation"))
            .groupby("unit_key", as_index=False)[["in_train", "in_validation"]].any())


# ---- the build ----------------------------------------------------------------------------------

def build_units(cfg: dict, start: str, end: str, log=print, allow_test: bool = False) -> dict:
    """Find the units of every label_ok flight of the Gold months start..end and write the
    unit files. Returns the log (counts, runtimes). allow_test: only the test-month inputs of
    Phase 4 part 3 (src/models/test_inputs.py, into their own folder) lift the test lock."""
    data.check_not_test(cfg, months_between(start, end), allow_test)   # before anything is created
    out_dir = units_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    info: dict = {"months": [start, end]}
    with Timer() as total:
        rows = data.read_label_ok(cfg, start, end, UNIT_COLUMNS, allow_test=allow_test)
        airports = pd.read_parquet(silver_dir(cfg) / "airports.parquet",
                                   columns=["airport_id", "station"])
        station_of = dict(zip(airports["airport_id"], airports["station"], strict=True))
        slots = flight_slots(rows, station_of)
        info["flights"] = {s: int(n) for s, n in slots["id_split"].value_counts().items()}
        log(f"{len(slots):,} label_ok flights ({info['flights']})")
        con = connect()

        # METAR
        with Timer() as t:
            needed = pd.concat([pd.DataFrame({"key": slots[f"{s}_metar"]}) for s in "od"])
            needed = needed.dropna().drop_duplicates()
            needed[["station", "stamp"]] = needed["key"].str.split("|", expand=True)
            needed["valid"] = pd.to_datetime(needed["stamp"], format="%Y%m%d%H%M", utc=True)
            stations = sorted(needed["station"].unique())
            files = [str(silver_dir(cfg) / "metar" / f"{s}.parquet") for s in stations]
            metar = con.execute(
                "SELECT station, valid, metar, wind_kt, gust_kt, vis_sm, ceiling_ft, "
                "ts_in_weather, ts_in_remarks, precip, is_special, maintenance, parse_ok "
                f"FROM read_parquet({files!r}) WHERE valid >= ? AND valid <= ?",
                [needed["valid"].min(), needed["valid"].max()]).df()
            metar_table = metar_units(con, needed[["station", "valid"]], metar)
        log(f"METAR units: {len(metar_table):,} ({t.seconds:.0f} s)")
        info["metar_seconds"] = t.seconds

        # TAF
        with Timer() as t:
            targets = pd.concat([
                slots[[f"{s}_taf_station", f"{s}_taf_product", f"{s}_taf_target"]].set_axis(
                    ["station", "product_id", "target"], axis=1) for s in "od"])
            targets = targets.dropna().drop_duplicates().reset_index(drop=True)
            group_file = str(silver_dir(cfg) / "taf" / "taf_groups.parquet")
            groups = con.execute(
                "SELECT station, product_id, file_row, is_base, ftype, raw, wind_dir, "
                "wind_vrb, wind_kt, gust_kt, vis_sm, vis_plus, ceiling_ft, ts, precip, prob, "
                "is_tempo, g_from, g_until, beyond_horizon, period_bad "
                f"FROM read_parquet('{group_file}') WHERE issued <= ?",
                [targets["target"].max()]).df()
            mapping, taf_table = taf_units(con, targets, groups)
            for s in "od":
                part = slots[[f"{s}_taf_station", f"{s}_taf_product", f"{s}_taf_target"]]
                part = part.set_axis(["station", "product_id", "target"], axis=1)
                slots[f"{s}_taf"] = part.merge(mapping, how="left",
                                               on=["station", "product_id", "target"]
                                               )["unit_key"].to_numpy()
                if slots[f"{s}_taf"].isna().ne(part["station"].isna()).any():
                    raise ValueError(f"{s}: a covered TAF target got no unit")
        log(f"TAF units: {len(taf_table):,} from {len(targets):,} targets ({t.seconds:.0f} s)")
        info["taf_seconds"] = t.seconds

        # radar
        radar_table = _usage(slots, list(RADAR_SLOTS))
        radar_table[["airport", "stamp"]] = radar_table["unit_key"].str.rsplit("_", n=1,
                                                                              expand=True)
        radar_table["hour_utc"] = pd.to_datetime(radar_table["stamp"], format="%Y%m%d%H",
                                                 utc=True)
        radar_table = radar_table.drop(columns="stamp")

        # usage per unit + write
        metar_table = metar_table.merge(_usage(slots, ["o_metar", "d_metar"]), on="unit_key")
        taf_table = taf_table.merge(_usage(slots, ["o_taf", "d_taf"]), on="unit_key")
        keep = ["id_flight_key", "id_split", *SLOTS]
        # atomic writes: a reader (an embedding run) never sees half a file
        write_parquet(slots[keep], out_dir / "flight_units.parquet")
        write_parquet(metar_table, out_dir / "metar_units.parquet")
        write_parquet(taf_table, out_dir / "taf_units.parquet")
        write_parquet(radar_table, out_dir / "radar_units.parquet")

    for name, table in (("metar", metar_table), ("taf", taf_table), ("radar", radar_table)):
        info[f"{name}_units"] = {"all": len(table), "train": int(table["in_train"].sum()),
                                 "validation": int(table["in_validation"].sum())}
    for slot in SLOTS:
        info[f"present_{slot}"] = {s: float(part[slot].notna().mean())
                                   for s, part in slots.groupby("id_split")}
    for name, table in (("metar", metar_table), ("taf", taf_table)):
        info[f"{name}_distinct_texts"] = {r: int(table[r].nunique())
                                          for r in ("raw", "decoded")}
    info["total_seconds"] = total.seconds
    (out_dir / "units_log.json").write_text(json.dumps(info, indent=2, default=str),
                                            encoding="utf-8")
    log(f"units written to {out_dir} in {total.seconds:.0f} s")
    return info


# ---- command line -------------------------------------------------------------------------------

def main(argv=None) -> None:
    """python -m src.models.units [--start YYYY-MM --end YYYY-MM]
    Default: the training and validation months (config split); the test months are locked."""
    import argparse

    from src.ingest.utils import load_config

    cfg = load_config()
    months = data.split_months(cfg, "train") + data.split_months(cfg, "validation")
    p = argparse.ArgumentParser(description="Find the Phase 3 units of every label_ok flight.")
    p.add_argument("--start", default=months[0])
    p.add_argument("--end", default=months[-1])
    args = p.parse_args(argv)
    build_units(cfg, args.start, args.end,
                log=lambda text: print(f"[{pd.Timestamp.now():%H:%M:%S}] {text}", flush=True))


if __name__ == "__main__":
    main()
