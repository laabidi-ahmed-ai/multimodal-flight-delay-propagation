"""Silver tables silver/taf/taf_products.parquet (one row per kept TAF) and
silver/taf/taf_groups.parquet (one row per forecast group of a kept TAF, with its period).

Steps for one station (stations.csv code; Palm Beach = KPBI + KDJT, merged by load.read_taf):
1. read every TAF row of the station (load.read_taf);
2. Python: rebuild the end of TEMPO / PROB groups that IEM misread (end before start) from
   their own DDHH/DDHH text (parse_taf.rebuild_group_end), flag period_rebuilt;
3. SQL (sql/silver/taf_products.sql): one product per (station, issue time), the highest
   product_id wins; kind from parse_taf.taf_kind (is_amendment is empty for part of the file);
4. SQL (sql/silver/taf_groups.sql): g_from / g_until of every group of the kept products;
5. Python: numbers of each group (parse_taf.parse_taf_group);
6. pandera schemas + one Parquet part per station (silver/taf/_parts/) + JSON log.
At the end, the parts on disk are combined into the two tables (combine_parts).
"""
from __future__ import annotations

import pandas as pd

from src.transform import load
from src.transform.parse_taf import (
    BASE_TYPES,
    TAF_HORIZON_H,
    parse_taf_group,
    rebuild_group_end,
    taf_has_ts,
    taf_kind,
)
from src.transform.schemas import TAF_GROUPS, TAF_PRODUCTS, validate
from src.transform.silver_io import (
    ALL_TIME,
    Timer,
    connect,
    run_sql,
    silver_dir,
    value_counts,
    write_log,
    write_parquet,
)
from src.transform.to_utc import UTC_DTYPE

PRODUCT_COLS = ["station", "icao", "iem_station", "issued", "product_id", "kind", "n_groups",
                "n_products_at_issue"]
GROUP_COLS = ["station", "icao", "iem_station", "product_id", "issued", "ftype", "is_base",
              "raw", "g_from", "g_until", "beyond_horizon", "fx_valid_end_iem", "period_rebuilt",
              "period_bad", "file_row"]


def parts_dir(cfg: dict):
    return silver_dir(cfg) / "taf" / "_parts"


def part_paths(cfg: dict, iata: str):
    """(products part, groups part) of one station."""
    return (parts_dir(cfg) / f"{iata}_products.parquet",
            parts_dir(cfg) / f"{iata}_groups.parquet")


def fix_periods(groups: pd.DataFrame) -> pd.DataFrame:
    """Rebuild fx_valid_end of the TEMPO / PROB groups whose end is before their start.

    Adds fx_valid_end_iem (IEM's value, kept for traceability), period_rebuilt (end rebuilt
    from the raw text) and period_bad (end before start AND not rebuildable: such a group
    keeps IEM's end and therefore never matches any time). Pure function.
    """
    g = groups.copy()
    g["fx_valid_end_iem"] = g["fx_valid_end"]
    broken = ~g["is_base"] & (g["fx_valid_end"] < g["fx_valid"])
    rebuilt = pd.Series([rebuild_group_end(raw, start) for raw, start
                         in zip(g.loc[broken, "raw"], g.loc[broken, "fx_valid"], strict=True)],
                        index=g.index[broken], dtype=UTC_DTYPE)
    ok = rebuilt.notna()
    g.loc[rebuilt.index[ok], "fx_valid_end"] = rebuilt[ok]
    g["period_rebuilt"] = False
    g.loc[rebuilt.index[ok], "period_rebuilt"] = True
    g["period_bad"] = False
    g.loc[rebuilt.index[~ok], "period_bad"] = True
    return g


def iem_end_disagreements(groups: pd.DataFrame) -> int:
    """Audit: TEMPO / PROB groups with end AFTER start whose IEM end still differs from the end
    rebuilt from the raw text (0 expected: only the end-before-start rows are wrong)."""
    fine = groups[~groups["is_base"] & (groups["fx_valid_end"] >= groups["fx_valid"])]
    rebuilt = [rebuild_group_end(raw, start)
               for raw, start in zip(fine["raw"], fine["fx_valid"], strict=True)]
    return int(sum(pd.notna(r) and r != end
                   for r, end in zip(rebuilt, fine["fx_valid_end"], strict=True)))


def products_and_groups(con, raw: pd.DataFrame,
                        horizon_h: int = TAF_HORIZON_H) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(all products with `keep`, groups of the kept products with g_from / g_until).
    `raw` = groups after fix_periods, with station, icao, iem_station, issued, file_row.
    Pure (testable on a hand-made TAF)."""
    products = run_sql(con, "taf_products", taf_raw=raw)
    kept_keys = products.loc[products["keep"], ["station", "product_id"]]
    kept = raw.merge(kept_keys, on=["station", "product_id"])    # groups of the kept TAFs
    groups = run_sql(con, "taf_groups", params={"horizon_h": horizon_h}, taf_kept=kept)
    return products, groups


def parse_groups(groups: pd.DataFrame) -> pd.DataFrame:
    """parse_taf_group on every group (same index)."""
    return pd.DataFrame([parse_taf_group(raw, ftype) for raw, ftype
                         in zip(groups["raw"], groups["ftype"], strict=True)],
                        index=groups.index)


def read_station(iata: str, icao: str, stations: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Every TAF group row of one station, in file order, with Silver's key columns."""
    raw = load.read_taf(icao, *ALL_TIME, cfg=cfg, stations=stations)
    raw = raw.rename(columns={"station": "iem_station", "valid": "issued"})
    raw.insert(0, "station", iata)
    raw.insert(1, "icao", icao)
    raw["file_row"] = range(len(raw))                     # file order = tie-breaker
    raw["is_base"] = raw["ftype"].isin(BASE_TYPES)
    return raw.reset_index(drop=True)


def build_station(iata: str, icao: str, cfg: dict) -> dict:
    """Build the two parts of one station and return its log. Top-level for worker processes."""
    with Timer() as timer:
        stations = load.read_stations(cfg)
        raw = read_station(iata, icao, stations, cfg)
        if raw.empty:
            for path in part_paths(cfg, iata):            # never leave an old part behind
                path.unlink(missing_ok=True)
            log = {"table": "taf", "station": iata, "icao": icao, "rows_in": 0, "rows_out": 0,
                   "note": "no TAF file: this airport issues no TAF"}
            write_log(cfg, "taf", iata, log)
            return log
        fixed = fix_periods(raw)
        con = connect(threads=1)
        products, groups = products_and_groups(con, fixed)
        groups = pd.concat([groups[GROUP_COLS], parse_groups(groups)], axis=1)
        kept_products = products[products["keep"]].copy()
        kept_products["kind"] = kept_products["product_id"].map(taf_kind)
        kept_products = kept_products[PRODUCT_COLS].reset_index(drop=True)
        validate(TAF_PRODUCTS, kept_products, f"taf products {iata}")
        validate(TAF_GROUPS, groups, f"taf groups {iata}")
        products_path, groups_path = part_paths(cfg, iata)
        write_parquet(kept_products, products_path)
        write_parquet(groups, groups_path)

    tempo_prob = ~fixed["is_base"]
    broken = fixed["period_rebuilt"] | fixed["period_bad"]
    base = groups[groups["is_base"]]
    log = {
        "table": "taf", "station": iata, "icao": icao, "seconds": timer.seconds,
        "iem_stations": sorted(raw["iem_station"].unique()),
        "rows_in": len(raw), "rows_out": len(groups),
        "products_in": len(products), "products_out": len(kept_products),
        "products_dropped_same_issue_time": int((~products["keep"]).sum()),
        "groups_dropped_with_their_product": len(raw) - len(groups),
        "kind": value_counts(kept_products["kind"]),
        "is_amendment_empty_rows": int(raw["is_amendment"].isna().sum()),
        "tempo_prob_groups": int(tempo_prob.sum()),
        "end_before_start": int(broken.sum()),
        "end_before_start_with_ts": int((broken & fixed["raw"].map(taf_has_ts)).sum()),
        "period_rebuilt": int(fixed["period_rebuilt"].sum()),
        "period_bad": int(fixed["period_bad"].sum()),
        "iem_end_disagrees_with_text_when_end_after_start": iem_end_disagreements(fixed),
        "groups_beyond_horizon": int(groups["beyond_horizon"].sum()),
        "tempo_prob_without_end": int((tempo_prob & fixed["fx_valid_end"].isna()).sum()),
        "base_groups": len(base),
        "base_wind_read": int(base["wind_kt"].notna().sum()),
        "base_vis_read": int(base["vis_sm"].notna().sum()),
        "first_issued": kept_products["issued"].min(),
        "last_issued": kept_products["issued"].max(),
    }
    write_log(cfg, "taf", iata, log)
    return log


def combine_parts(cfg: dict) -> dict:
    """Put every station part on disk into taf_products.parquet and taf_groups.parquet, check
    the keys over all stations, and return the log."""
    out_dir = silver_dir(cfg) / "taf"
    con = connect()
    log = {"table": "taf", "part": "all"}
    for kind, order in [("products", "station, issued"),
                        ("groups", "station, issued, product_id, g_from, is_base DESC, file_row")]:
        parts = sorted(parts_dir(cfg).glob(f"*_{kind}.parquet"))
        if not parts:
            return {**log, "note": "no station part on disk"}
        files = "[" + ", ".join(f"'{p.as_posix()}'" for p in parts) + "]"
        target = out_dir / f"taf_{kind}.parquet"
        tmp = target.with_suffix(".parquet.part")
        con.execute(f"COPY (SELECT * FROM read_parquet({files}) ORDER BY {order}) "
                    f"TO '{tmp.as_posix()}' (FORMAT parquet)")
        tmp.replace(target)
        log[f"{kind}_stations"] = len(parts)
        count_sql = f"SELECT count(*) FROM '{target.as_posix()}'"
        log[f"{kind}_rows"] = con.execute(count_sql).fetchone()[0]
    products = (out_dir / "taf_products.parquet").as_posix()
    log["duplicate_station_issued"] = con.execute(
        f"SELECT count(*) - count(DISTINCT (station, issued)) FROM '{products}'").fetchone()[0]
    log["duplicate_station_product_id"] = con.execute(
        f"SELECT count(*) - count(DISTINCT (station, product_id)) FROM '{products}'").fetchone()[0]
    if log["duplicate_station_issued"] or log["duplicate_station_product_id"]:
        raise RuntimeError(f"TAF products keys are not unique: {log}")
    # Not an error: one bulletin, several airports (join TAF tables on station + product_id).
    log["product_ids_shared_by_two_stations"] = con.execute(
        f"SELECT list(DISTINCT product_id) FROM '{products}' WHERE product_id IN "
        f"(SELECT product_id FROM '{products}' GROUP BY 1 HAVING count(*) > 1)").fetchone()[0]
    # The issue time used by the joins is IEM's `valid`; count where the product_id says else.
    log["issued_differs_from_product_id_time"] = con.execute(
        f"SELECT count(*) FROM '{products}' "
        f"WHERE strftime(issued, '%Y%m%d%H%M') <> left(product_id, 12)").fetchone()[0]
    write_log(cfg, "taf", "all", log)
    print(f"taf combined: {log['products_rows']:,} products, {log['groups_rows']:,} groups "
          f"from {log['groups_stations']} stations")
    return log


def print_log(log: dict) -> None:
    if log["rows_in"] == 0:
        print(f"taf {log['station']}: no TAF")
        return
    print(f"taf {log['station']}: {log['rows_in']:,} groups in -> {log['rows_out']:,} out | "
          f"products {log['products_in']:,} -> {log['products_out']:,} | end<start "
          f"{log['end_before_start']} (rebuilt {log['period_rebuilt']}) | {log['seconds']} s")
