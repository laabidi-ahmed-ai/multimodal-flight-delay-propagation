"""Ready-made requests, written from real validation flights with only what was known at T_pred.

    python -m src.api.examples

writes the requests of EXAMPLES again into the examples/ folder of the bundle and updates its
manifest (python -m src.api.bundle already does it once). GET /examples lists them.

History turns any flight of January-February 2026 into a request: schedule and delays from the BTS
columns kept in Silver, METAR and TAF texts, radar images and their publication times from the raw
files. The 5 counts of flights (airport_state) are the ones Gold holds. The tests use it to compare
the API with the saved predictions. The test months are refused.
"""
from __future__ import annotations

import argparse
import base64
import io
from pathlib import Path

import pandas as pd
from PIL import Image

from src.api import bundle
from src.api.schemas import MAX_EARLIER_FLIGHTS, PredictionRequest
from src.api.tables import GROUP_TYPE
from src.ingest.utils import load_config
from src.models import data
from src.models.demo_data import flight_label
from src.transform import load
from src.transform.build_gold import WEATHER_DAYS_AFTER, WEATHER_DAYS_BEFORE
from src.transform.crop_radar import radar_frame_hours
from src.transform.parse_taf import taf_kind
from src.transform.silver_flights import flights_path
from src.transform.silver_io import silver_dir
from src.transform.to_utc import t_pred

MONTHS = ["2026-01", "2026-02"]
EXAMPLES = {
    "alert": ("2026-02-07|UA|374|ORD|LAX|1440",
              "The aircraft's previous flight should have left 2 hours ago and is still on the "
              "ground."),
    "calm": ("2026-02-10|DL|371|ATL|LGA|1030",
             "The aircraft landed early and has time before this flight."),
    "no_radar_no_taf": ("2026-02-22|DL|2283|ATL|VPS|0817",
                        "No radar image was published in time, and the destination issues no TAF."),
}
FLIGHT_COLUMNS = ["flight_key", "FlightDate", "Reporting_Airline",
                  "Flight_Number_Reporting_Airline", "tail", "Origin", "Dest", "OriginAirportID",
                  "DestAirportID", "CRSDepTime", "CRSElapsedTime", "Distance", "Cancelled",
                  "sched_dep_utc", "sched_arr_utc", "y_DepDelay", "aux_ArrDelay", "src_row"]
# the 5 numbers a caller gives, as Gold counted them for each flight
STATE_COLUMNS = {"origin_departures_same_hour": "x_traffic_origin_dep_1h",
                 "origin_departures_3_hours": "x_traffic_origin_dep_3h",
                 "destination_arrivals_same_hour": "x_traffic_dest_arr_1h",
                 "origin_departures_last_2h": "x_net_n_flights",
                 "origin_late_last_2h": "aux_net_n_known_late"}
GROUP_WORD = {ftype: word for word, ftype in GROUP_TYPE.items()}


def png_text(crop) -> str:
    """The raw values of a radar crop as a PNG in base64 (no loss)."""
    buffer = io.BytesIO()
    Image.fromarray(crop).save(buffer, "PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def schedule(leg) -> dict:
    """The schedule fields shared by the flight and the earlier flights."""
    hhmm = leg["CRSDepTime"].zfill(4)
    return {"origin": leg["Origin"], "destination": leg["Dest"],
            "date": f"{leg['FlightDate']:%Y-%m-%d}", "time": f"{hhmm[:2]}:{hhmm[2:]}",
            "duration_min": leg["CRSElapsedTime"]}


class History:
    """The raw facts of the validation months, to write the request of any of their flights."""

    def __init__(self, cfg: dict):
        data.check_not_test(cfg, MONTHS)
        self.cfg = cfg
        before = str(pd.Period(MONTHS[0], "M") - 1)            # earlier flights of early January
        self.flights = pd.concat([pd.read_parquet(flights_path(cfg, month), columns=FLIGHT_COLUMNS)
                                  for month in [before, *MONTHS]], ignore_index=True)
        self.flights = self.flights[self.flights["sched_dep_utc"].notna()].sort_values(
            ["sched_dep_utc", "sched_arr_utc"], kind="stable")
        self.state = data.read_label_ok(cfg, MONTHS[0], MONTHS[-1], [
            "id_flight_key", *STATE_COLUMNS.values()]).set_index("id_flight_key").astype(int)
        airports = pd.read_parquet(silver_dir(cfg) / "airports.parquet")
        self.station_of = dict(zip(airports["airport_id"], airports["station"], strict=True))
        self.stations = load.read_stations(cfg)
        self.published = load.read_radar_publish_times(cfg).set_index("stamp_utc")["published_utc"]
        self.files: dict[tuple, pd.DataFrame] = {}         # weather files already read

    @staticmethod
    def period() -> tuple[pd.Timestamp, pd.Timestamp]:
        """The weather to read, with the days before and after the months that Gold also reads: the
        last evening in the US is already the next day in UTC."""
        first, last = pd.Timestamp(f"{MONTHS[0]}-01"), pd.Timestamp(f"{MONTHS[-1]}-01")
        return (first - pd.Timedelta(days=WEATHER_DAYS_BEFORE),
                last + pd.DateOffset(months=1) + pd.Timedelta(days=WEATHER_DAYS_AFTER))

    def flight(self, flight_key: str) -> pd.Series:
        return self.flights[self.flights["flight_key"] == flight_key].iloc[0]

    def earlier_flights(self, flight, moment: pd.Timestamp, hours: float | None) -> list[dict]:
        """The aircraft's flights before this one, a delay only once it happened: those of the last
        `hours`, or back to the start of the month before (None), as far as Gold looked."""
        same = self.flights[self.flights["tail"] == flight["tail"]]
        position = same["flight_key"].tolist().index(flight["flight_key"])
        legs = same.iloc[max(0, position - MAX_EARLIER_FLIGHTS):position]
        month_before = (flight["FlightDate"].to_period("M") - 1).start_time
        legs = legs[legs["FlightDate"] >= month_before]
        if hours is not None:
            legs = legs[legs["sched_dep_utc"] >= moment - pd.Timedelta(hours=hours)]
        out = []
        for _, leg in legs.iterrows():
            left = leg["sched_dep_utc"] + pd.to_timedelta(leg["y_DepDelay"], unit="min")
            landed = leg["sched_arr_utc"] + pd.to_timedelta(leg["aux_ArrDelay"], unit="min")
            out.append({**schedule(leg),
                        "departure_delay_min": leg["y_DepDelay"] if left <= moment else None,
                        "arrival_delay_min": leg["aux_ArrDelay"] if landed <= moment else None})
        return out

    def weather_file(self, source: str, station: str) -> pd.DataFrame:
        """The raw METAR or TAF rows of a station, read once however many flights use it."""
        if (source, station) not in self.files:
            if source == "metar":
                rows = load.read_metar(station, *self.period(), cfg=self.cfg)
            else:
                icao = self.stations.set_index("iata").loc[station, "icao"]
                rows = load.read_taf(icao, *self.period(), cfg=self.cfg, stations=self.stations)
            self.files[source, station] = rows
        return self.files[source, station]

    def known_rows(self, source: str, station: str, moment: pd.Timestamp, hours: float
                   ) -> pd.DataFrame:
        """The reports of the `hours` before T_pred, without those still inside the margin."""
        rows = self.weather_file(source, station)
        margin = pd.Timedelta(minutes=self.cfg["availability_margin_minutes"][source])
        return rows[rows["valid"].between(moment - pd.Timedelta(hours=hours), moment - margin)]

    def weather(self, airport_id: int, moment: pd.Timestamp, hours: float) -> dict:
        """METAR, TAF and radar of one airport known at T_pred, the texts of the last `hours`."""
        station = self.station_of[airport_id]
        if not isinstance(station, str):
            return {}
        metar = self.known_rows("metar", station, moment, hours)
        taf = self.known_rows("taf", station, moment, hours)
        return {"metar": [{"time_utc": report["valid"], "text": report["metar"]}
                          for _, report in metar.iterrows()],
                # sorted by id: of two forecasts of the same minute, Silver keeps the highest id
                "taf": [self.forecast(product_id, groups)
                        for product_id, groups in taf.groupby("product_id")],
                "radar": self.radar(station, moment)}

    @staticmethod
    def forecast(product_id: str, groups: pd.DataFrame) -> dict:
        return {"issued_utc": groups["valid"].iloc[0], "kind": taf_kind(product_id),
                "groups": [{"type": GROUP_WORD[group["ftype"]], "start_utc": group["fx_valid"],
                            "end_utc": None if pd.isna(group["fx_valid_end"])
                            else group["fx_valid_end"], "text": group["raw"]}
                           for _, group in groups.iterrows()]}

    def radar(self, station: str, moment: pd.Timestamp) -> list[dict]:
        """The images of the 3 hours before T_pred that were already published."""
        rules, out = self.cfg["radar"], []
        margin = self.cfg["availability_margin_minutes"]["radar"]
        for hour in radar_frame_hours(moment, rules["frames_before_t_pred"], margin):
            crop, _reason = load.load_crop(station, hour, self.cfg)
            published = self.published.get(hour)
            if crop is not None and published <= moment - pd.Timedelta(minutes=margin):
                out.append({"hour_utc": hour, "published_utc": published,
                            "png_base64": png_text(crop)})
        return out

    def request(self, flight_key: str, flight_hours: float | None = None,
                weather_hours: float = 25) -> PredictionRequest:
        """The request of one validation flight. By default it holds everything Gold could use;
        with fewer hours it is easier to read."""
        flight = self.flight(flight_key)
        moment = t_pred(flight["sched_dep_utc"], self.cfg["t_pred_hours_before_departure"])
        state = self.state.loc[flight_key]
        return PredictionRequest.model_validate({
            "flight": {**schedule(flight), "airline": flight["Reporting_Airline"],
                       "number": flight["Flight_Number_Reporting_Airline"],
                       "distance_miles": flight["Distance"]},
            "earlier_flights": self.earlier_flights(flight, moment, flight_hours),
            "airport_state": {name: state[column] for name, column in STATE_COLUMNS.items()},
            "origin_weather": self.weather(flight["OriginAirportID"], moment, weather_hours),
            "destination_weather": self.weather(flight["DestAirportID"], moment, weather_hours)})


def write_examples(cfg: dict, folder: Path) -> set[str]:
    """examples/<name>.json: a sentence about the flight, with its real delay (it is not in the
    request), and the request. Returns the names of the files."""
    history = History(cfg)
    for name, (flight_key, about) in EXAMPLES.items():
        flight = history.flight(flight_key)
        request = history.request(flight_key, flight_hours=24, weather_hours=3)
        bundle.write_json(folder / "examples" / f"{name}.json", {
            "about": f"{flight_label(flight_key)}, {flight['FlightDate']:%Y-%m-%d}. {about} "
                     f"Real departure delay: {flight['y_DepDelay']:.0f} min.",
            "request": request.model_dump(mode="json")})
    return {f"examples/{name}.json" for name in EXAMPLES}


def main() -> None:
    argparse.ArgumentParser(description="Write the example requests of the API into its bundle "
                                        "again.").parse_args()
    folder = bundle.bundle_dir()
    names = set(bundle.check(folder)["files"])       # never sign a changed file with a new manifest
    bundle.write_manifest(folder, names | write_examples(load_config(), folder))
    print(f"{len(EXAMPLES)} examples -> {folder / 'examples'}")


if __name__ == "__main__":
    main()
