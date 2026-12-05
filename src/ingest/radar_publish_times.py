"""Publication time of every n0q radar image, read from the IEM archive listings (text only).

Why: a radar frame may be used for a flight only if the image already existed at T_pred minus
the radar margin. IEM usually writes each composite shortly before its stamp, but some images
were regenerated hours later after an IEM outage. A margin cannot catch those, so Gold checks
every frame against its publication time (sql/gold/radar_frames.sql, docs/project_plan.md §23).

Source: the archive listing of each day (one request per day, no image downloaded):
    https://mesonet.agron.iastate.edu/archive/data/YYYY/MM/DD/GIS/uscomp/
Its "Last modified" column is Iowa local time (America/Chicago), to the minute, in two formats.
It is converted to UTC; in the repeated autumn hour the reading closest to the image stamp is
taken, and a nonexistent spring time is never guessed (published_utc stays empty).

Usage (from the repo root, inside the venv):
    python -m src.ingest.radar_publish_times --start 2025-07-01 --end 2025-07-01    (check)
    python -m src.ingest.radar_publish_times        (whole radar period)
Default range = the radar period of download_radar.

Output: <data_dir>/raw/radar_publish_times.parquet, one row per n0q PNG of the listings:
    stamp_utc      time in the file name (n0q_YYYYMMDDHHMM.png), UTC
    published_utc  "Last modified" in UTC + 59 s: the end of the listed minute, so the check
                   "published_utc <= T_pred - margin" is never optimistic
    listing_local  the "Last modified" text as listed (Iowa local time)
Resumable: days already in the file are skipped unless --force. Failed days are listed in
raw/radar_publish_times_failed.txt and retried on the next run.
"""
from __future__ import annotations

import argparse
import re
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.ingest.download_radar import last_bts_day
from src.ingest.utils import http_get, load_config, period, to_date

LISTING_URL = "https://mesonet.agron.iastate.edu/archive/data/{d:%Y/%m/%d}/GIS/uscomp/"
LISTING_TZ = "America/Chicago"            # IEM is in Ames, Iowa
MINUTE_END = pd.Timedelta(seconds=59)     # listed minute -> its last second
MIN_SLEEP_S = 1.2                         # >= 1.2 s between two requests (IEM etiquette)
SAVE_EVERY_DAYS = 25                      # write the file every N days (a crash loses little)
OUT_NAME = "radar_publish_times.parquet"
FAILED_NAME = "radar_publish_times_failed.txt"
COLUMNS = ["stamp_utc", "published_utc", "listing_local"]
MONTHS = {m: i for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul",
                                      "Aug", "Sep", "Oct", "Nov", "Dec"], start=1)}
# "Last modified" text: 30-Jun-2025 18:58 (Apache) or 2026-11-24 04:18 (ISO)
DATE_RE = re.compile(r"(\d{2})-([A-Z][a-z]{2})-(\d{4}) (\d{2}):(\d{2})"
                     r"|(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2})")


def parse_local(text: str) -> pd.Timestamp:
    """'30-Jun-2025 18:58' or '2026-11-24 04:18' -> naive local Timestamp (NaT if unreadable).
    Month names are read with a fixed table, not strptime %b (which depends on the PC locale)."""
    m = DATE_RE.fullmatch(text.strip()) if isinstance(text, str) else None
    if m is None:
        return pd.NaT
    if m.group(1):                                     # Apache format
        if m.group(2) not in MONTHS:
            return pd.NaT
        y, mo, d, hh, mm = int(m.group(3)), MONTHS[m.group(2)], int(m.group(1)), \
            int(m.group(4)), int(m.group(5))
    else:                                              # ISO format
        y, mo, d, hh, mm = (int(m.group(i)) for i in range(6, 11))
    try:
        return pd.Timestamp(year=y, month=mo, day=d, hour=hh, minute=mm)
    except ValueError:
        return pd.NaT


def local_to_utc(local: pd.Series, stamp_utc: pd.Series) -> pd.Series:
    """Iowa local times (naive) -> UTC. Repeated autumn hour: both readings (CDT and CST) are
    tried and the one closest to the image stamp wins. Nonexistent spring times -> NaT."""
    idx = pd.DatetimeIndex(pd.to_datetime(local))
    n = len(idx)

    def reading(dst: bool) -> np.ndarray:
        """UTC wall times (naive datetime64) of the local times, read as DST (CDT) or not."""
        utc = idx.tz_localize(LISTING_TZ, ambiguous=np.full(n, dst), nonexistent="NaT")
        return utc.tz_convert("UTC").tz_localize(None).to_numpy()

    first, second = reading(True), reading(False)     # identical outside the repeated hour
    stamp = pd.DatetimeIndex(stamp_utc).tz_convert("UTC").tz_localize(None).to_numpy()
    take_second = np.abs(second - stamp) < np.abs(first - stamp)
    out = np.where(take_second, second, first)
    return pd.Series(pd.DatetimeIndex(out).tz_localize("UTC"), index=local.index)


def parse_listing(html: str, product: str = "n0q") -> pd.DataFrame:
    """Rows of one archive listing for the <product>_YYYYMMDDHHMM.png files (other files:
    .wld, max_*, n0r ... are ignored) -> stamp_utc, published_utc, listing_local.
    A row whose "Last modified" cannot be read keeps published_utc = NaT (counted later)."""
    row_re = re.compile(rf'href="{product}_(\d{{12}})\.png">[^<]*</a>\s*(.*)$')
    rows = []
    for line in html.splitlines():
        m = row_re.search(line)
        if m is None:
            continue
        found = DATE_RE.search(m.group(2))
        rows.append((m.group(1), found.group(0) if found else None))
    df = pd.DataFrame(rows, columns=["stamp", "listing_local"])
    stamp = pd.to_datetime(df["stamp"], format="%Y%m%d%H%M", utc=True)
    local = df["listing_local"].map(parse_local)
    out = pd.DataFrame({"stamp_utc": stamp,
                        "published_utc": local_to_utc(local, stamp) + MINUTE_END,
                        "listing_local": df["listing_local"].astype("str")})
    out["stamp_utc"] = out["stamp_utc"].astype("datetime64[us, UTC]")
    out["published_utc"] = out["published_utc"].astype("datetime64[us, UTC]")
    return out.drop_duplicates("stamp_utc", keep="last").reset_index(drop=True)


# ---- file handling --------------------------------------------------------------------------

def empty_table() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="datetime64[us, UTC]") for c in COLUMNS[:2]}
                        | {"listing_local": pd.Series(dtype="str")})


def read_existing(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else empty_table()


def write_table(path: Path, parts: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate, sort by stamp and write atomically (a crash never leaves half a file)."""
    parts = [p for p in parts if len(p)]
    if not parts:                           # nothing read yet (every day failed): no file
        return empty_table()
    df = (pd.concat(parts, ignore_index=True)
          .drop_duplicates("stamp_utc", keep="last")
          .sort_values("stamp_utc", ignore_index=True))
    tmp = path.with_name(path.name + ".part")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return df


def update_failed(path: Path, attempted: set[date], failures: dict[date, str]) -> None:
    """Failed-day list: this run's failures + earlier entries for days not retried this run."""
    old = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                old[date.fromisoformat(line.split()[0])] = line
    kept = {d: line for d, line in old.items() if d not in attempted}
    kept.update({d: f"{d}  {reason}" for d, reason in failures.items()})
    path.write_text("".join(f"{kept[d]}\n" for d in sorted(kept)), encoding="utf-8")


def summary(df: pd.DataFrame) -> dict:
    """The numbers to check after a run (whole file)."""
    hourly = df[df["stamp_utc"].dt.minute.eq(0)]
    # late = the LISTED minute is after the stamp minute (same partition as "before" below)
    late = hourly[hourly["published_utc"] - MINUTE_END > hourly["stamp_utc"]]
    late_min = ((late["published_utc"] - MINUTE_END - late["stamp_utc"])
                .dt.total_seconds() / 60).round(0)
    lead = ((hourly["stamp_utc"] - (hourly["published_utc"] - MINUTE_END))
            .dt.total_seconds() / 60)
    return {
        "days": int(df["stamp_utc"].dt.normalize().nunique()), "rows": len(df),
        "rows_without_published": int(df["published_utc"].isna().sum()),
        "hourly": len(hourly),
        "hourly_published_before_stamp_pct": round(
            100 * float((hourly["published_utc"] - MINUTE_END <= hourly["stamp_utc"]).mean()), 2),
        "hourly_median_lead_min": round(float(lead.median()), 1) if len(lead) else None,
        "hourly_published_after_stamp": len(late),
        "hourly_late_days": int(late["stamp_utc"].dt.normalize().nunique()),
        "hourly_late_over_1h": int(late_min.gt(60).sum()),
        "late_list": [(f"{s:%Y-%m-%d %H:%M}", int(m)) for s, m in
                      zip(late["stamp_utc"], late_min, strict=True)],
    }


def print_summary(info: dict) -> None:
    print(f"\n{info['days']} days, {info['rows']:,} n0q PNGs; without publication time: "
          f"{info['rows_without_published']}")
    print(f"hourly images: {info['hourly']:,}; written at or before their stamp: "
          f"{info['hourly_published_before_stamp_pct']} % (median {info['hourly_median_lead_min']}"
          f" min before)")
    print(f"hourly images written AFTER their stamp: {info['hourly_published_after_stamp']} on "
          f"{info['hourly_late_days']} days, {info['hourly_late_over_1h']} more than 1 h late")
    for stamp, minutes in info["late_list"]:
        print(f"   {stamp} UTC  +{minutes} min")


# ---- command line ---------------------------------------------------------------------------

def main(argv=None) -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Publication times of the n0q radar images.")
    ap.add_argument("--start", help="YYYY-MM-DD, first day (default: period start - 1 day)")
    ap.add_argument("--end", help="YYYY-MM-DD, last day (default: day after the last BTS month)")
    ap.add_argument("--force", action="store_true", help="read again days already in the file")
    args = ap.parse_args(argv)

    product = cfg["radar"]["product"]
    sleep = max(MIN_SLEEP_S, float(cfg["iem_sleep_seconds"]))
    raw = Path(cfg["data_dir"]) / "raw"
    start, end = period(cfg, buffer_days=1)
    start = to_date(args.start) if args.start else start
    end = to_date(args.end) if args.end else min(end, last_bts_day(raw) + timedelta(days=1))
    if end < start:
        raise SystemExit(f"Empty date range: {start} -> {end}.")
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]

    out_path, failed_path = raw / OUT_NAME, raw / FAILED_NAME
    existing = read_existing(out_path)
    done = set(existing["stamp_utc"].dt.date)
    todo = [d for d in days if args.force or d not in done]
    if args.force:                          # days read again replace their old rows
        existing = existing[~existing["stamp_utc"].dt.date.isin(set(todo))]
    print(f"Listings {days[0]} -> {days[-1]}: {len(days)} days, {len(days) - len(todo)} already "
          f"in {OUT_NAME}, {len(todo)} to read (~{len(todo) * (sleep + 1.0) / 60:.0f} min)")

    parts, failures = [existing], {}
    for i, day in enumerate(todo, start=1):
        try:
            r = http_get(LISTING_URL.format(d=day))
        except RuntimeError as exc:        # network / server error after the retries
            r, failures[day] = None, f"error: {exc}"
        time.sleep(sleep)                  # after EVERY request, failures included
        if r is not None:
            rows = parse_listing(r.text, product)
            if len(rows):
                parts.append(rows)
            else:
                failures[day] = f"no {product} row in the listing"
        elif day not in failures:
            failures[day] = "no listing (404)"
        if i % SAVE_EVERY_DAYS == 0 or i == len(todo):
            parts = [write_table(out_path, parts)]
            update_failed(failed_path, set(todo[:i]), failures)
            print(f"   {i}/{len(todo)} days read ({day}), {len(failures)} failed")
    df = read_existing(out_path)
    if not todo:
        print("Nothing to read.")
    print_summary(summary(df))
    if failures:
        print(f"{len(failures)} failed days listed in {failed_path} (retried on the next run).")


if __name__ == "__main__":
    main()
