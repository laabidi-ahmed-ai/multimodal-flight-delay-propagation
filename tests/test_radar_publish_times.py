"""Tests of src/ingest/radar_publish_times.py on hand-made listing lines (no request is sent).

The IEM archive listing gives "Last modified" in Iowa local time (America/Chicago), to the
minute. published_utc = that minute in UTC + 59 s (end of the minute: never optimistic).
"""
import pandas as pd

from src.ingest.radar_publish_times import parse_listing, parse_local


def utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def line(name: str, modified: str, size: str = "2M") -> str:
    """One row of the Apache listing, as IEM writes it."""
    return (f'<img src="/icons/text.gif" alt="[FILE]"> <a href="{name}">{name}</a>    '
            f'{modified}         {size}')


def published(rows: pd.DataFrame) -> dict:
    return dict(zip(rows["stamp_utc"], rows["published_utc"], strict=True))


def test_apache_format_summer_and_other_files_ignored():
    html = "\n".join([
        '<a href="../">Parent Directory</a>/       07-Jun-2026 20:56          -',
        line("max_n0q_0z0z_20250701.png", "01-Jul-2025 19:17", "22M"),
        line("n0q_202507011655.png", "01-Jul-2025 11:53"),
        line("n0q_202507011700.png", "01-Jul-2025 11:58"),
        line("n0q_202507011700.wld", "01-Jul-2025 11:58", "32"),
        line("n0r_202507011700.png", "01-Jul-2025 11:57"),
    ])
    rows = parse_listing(html)
    assert rows["stamp_utc"].tolist() == [utc("2025-07-01 16:55"), utc("2025-07-01 17:00")]
    # 11:58 CDT (UTC-5) = 16:58 UTC, + 59 s: the HTTP header says 16:58:23
    assert published(rows)[utc("2025-07-01 17:00")] == utc("2025-07-01 16:58:59")
    assert rows["listing_local"].tolist() == ["01-Jul-2025 11:53", "01-Jul-2025 11:58"]
    assert str(rows["published_utc"].dt.tz) == "UTC"


def test_iso_format_winter():
    html = line("n0q_202611241020.png", "2026-11-24 04:18")
    rows = parse_listing(html)
    assert published(rows)[utc("2026-11-24 10:20")] == utc("2026-11-24 10:18:59")   # CST UTC-6


def test_image_written_a_day_late():
    rows = parse_listing(line("n0q_202605121300.png", "13-May-2026 08:18"))
    assert published(rows)[utc("2026-05-12 13:00")] == utc("2026-05-13 13:18:59")   # +1,458 min


def test_spring_clock_change():
    """2024-03-10: 02:00 CST jumps to 03:00 CDT (= 08:00 UTC). 01:58 is CST, 03:58 is CDT."""
    html = "\n".join([line("n0q_202403100800.png", "10-Mar-2024 01:58"),
                      line("n0q_202403100900.png", "10-Mar-2024 03:58"),
                      line("n0q_202403100830.png", "10-Mar-2024 02:28")])   # does not exist
    p = published(parse_listing(html))
    assert p[utc("2024-03-10 08:00")] == utc("2024-03-10 07:58:59")
    assert p[utc("2024-03-10 09:00")] == utc("2024-03-10 08:58:59")
    assert pd.isna(p[utc("2024-03-10 08:30")])          # never guessed


def test_repeated_autumn_hour_takes_the_reading_closest_to_the_stamp():
    """2025-11-02: 01:00-01:59 local happens twice (CDT = 06:xx UTC, then CST = 07:xx UTC)."""
    html = "\n".join([line("n0q_202511020700.png", "02-Nov-2025 01:58"),    # first 01:58 (CDT)
                      line("n0q_202511020800.png", "02-Nov-2025 01:58"),    # second 01:58 (CST)
                      line("n0q_202511020900.png", "02-Nov-2025 02:58")])
    p = published(parse_listing(html))
    assert p[utc("2025-11-02 07:00")] == utc("2025-11-02 06:58:59")
    assert p[utc("2025-11-02 08:00")] == utc("2025-11-02 07:58:59")
    assert p[utc("2025-11-02 09:00")] == utc("2025-11-02 08:58:59")


def test_unreadable_date_is_kept_empty():
    rows = parse_listing(line("n0q_202507011700.png", "  -  "))
    assert len(rows) == 1 and pd.isna(rows["published_utc"].iloc[0])
    assert pd.isna(rows["listing_local"].iloc[0])
    assert pd.isna(parse_local("31-Foo-2025 10:00")) and pd.isna(parse_local("2025-02-30 10:00"))
    assert parse_local("2026-11-24 04:18") == pd.Timestamp("2026-11-24 04:18")


def test_empty_listing():
    rows = parse_listing("<html><body>nothing</body></html>")
    assert rows.empty and list(rows.columns) == ["stamp_utc", "published_utc", "listing_local"]
