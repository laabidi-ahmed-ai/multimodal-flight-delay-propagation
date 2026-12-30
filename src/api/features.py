"""From the Silver-shaped tables to what the two models read, through the training code itself.

- Gold row: gold.gold_month gives the 84 x_ inputs, when each source became known and why a source
  is missing. Gold counts traffic and late departures over every flight of the month; one request
  cannot, so those 5 inputs come from the caller (airport_state).
- Earlier flights: gold.build_legs, then rotation.rotation_legs_month (input of the GRU).
- Weather sentences: units.flight_slots says which report and forecast to use, units.metar_units
  and units.taf_units write the decoded text (input of MiniLM).
- Radar images: three frames per airport, reduced to 128 x 128 pixels (input of ResNet18).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd
import pyarrow as pa

from src.api.schemas import AirportState
from src.api.tables import Reference, SilverTables
from src.features import radar_image
from src.models import data, rotation, units
from src.transform import gold, load


@dataclass
class ModelInputs:
    row: pd.DataFrame                 # the Gold row of the flight
    legs: pd.DataFrame                # the aircraft's earlier flights as known at T_pred
    texts: dict[str, str]             # slot -> decoded sentence (a slot without source is absent)
    images: dict[str, np.ndarray]     # slot -> (3, 128, 128) radar frames (same)

    @cached_property
    def table(self) -> pd.DataFrame:
        """The Gold row through the reader of the training rows: numbers in float32, texts as
        categories. Read by the scores, then by the reasons: converted once."""
        return data._to_pandas(pa.Table.from_pandas(self.row, preserve_index=False))


def airport_numbers(state: AirportState) -> dict[str, float]:
    """The 5 inputs given by the caller, under their Gold names (share late: empty when no
    departure was scheduled in the 2 hours, as in network.sql)."""
    n = state.origin_departures_last_2h
    return {"x_traffic_origin_dep_1h": state.origin_departures_same_hour,
            "x_traffic_origin_dep_3h": state.origin_departures_3_hours,
            "x_traffic_dest_arr_1h": state.destination_arrivals_same_hour,
            "x_net_n_flights": n,
            "x_net_late_share": state.origin_late_last_2h / n if n else np.nan}


def gold_row(con, tables: SilverTables, ref: Reference, state: AirportState) -> pd.DataFrame:
    """The Gold row of the flight, built by the function that built every training row."""
    month = f"{tables.flights['FlightDate'].iloc[-1]:%Y-%m}"
    weather = {"metar": tables.metar, "products": tables.products, "groups": tables.groups,
               "taf_stations": tables.products[["station"]].drop_duplicates()}
    row, _frames = gold.gold_month(con, month, tables.flights, ref.airports, weather, tables.radar,
                                   ref.rules, lambda station, hour: load.CROP_NOT_IN_FILE)
    return row.assign(**airport_numbers(state))


def earlier_legs(con, row: pd.DataFrame, tables: SilverTables, ref: Reference) -> pd.DataFrame:
    """The aircraft's earlier flights in its current chain, at most 8, oldest first."""
    legs = gold.build_legs(con, tables.flights, ref.rules["chain_break_ground_time_hours"])
    flight = pd.DataFrame({"flight_key": row["id_flight_key"], "t_pred": row["id_t_pred"]})
    codes = pd.DataFrame({"airport_id": ref.airports["airport_id"],
                          "code": ref.airports["airportsdata_code"]})
    return rotation.rotation_legs_month(con, legs, flight, codes)


def weather_texts(con, slots: pd.Series, tables: SilverTables) -> dict[str, str]:
    """{slot: decoded sentence} of the METAR and TAF each airport has at T_pred."""
    out = {}
    for side in ("o", "d"):
        if pd.notna(slots[f"{side}_metar"]):
            station, minute = slots[f"{side}_metar"].split("|")
            report = pd.DataFrame({"station": [station], "valid": pd.to_datetime(
                [minute], format="%Y%m%d%H%M", utc=True)})
            out[f"{side}_metar"] = units.metar_units(con, report, tables.metar)["decoded"].iloc[0]
        if pd.notna(slots[f"{side}_taf_station"]):
            target = pd.DataFrame({"station": [slots[f"{side}_taf_station"]],
                                   "product_id": [slots[f"{side}_taf_product"]],
                                   "target": pd.to_datetime([slots[f"{side}_taf_target"]],
                                                            utc=True)})
            _, texts = units.taf_units(con, target, tables.groups)
            out[f"{side}_taf"] = texts["decoded"].iloc[0]
    return out


def radar_frames(slots: pd.Series, crops: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """{slot: three frames, oldest first} of the airports whose three images are usable."""
    out = {}
    for slot in units.RADAR_SLOTS:
        if pd.notna(slots[slot]):
            images = [crops[key] for key in radar_image.lag_keys(slots[slot])]
            out[slot] = radar_image.to_bytes(radar_image.triple_image(images))
    return out


def model_inputs(con, tables: SilverTables, ref: Reference, state: AirportState) -> ModelInputs:
    row = gold_row(con, tables, ref, state)
    station_of = dict(zip(ref.airports["airport_id"], ref.airports["station"], strict=True))
    slots = units.flight_slots(row, station_of).iloc[0]
    return ModelInputs(row, earlier_legs(con, row, tables, ref),
                       weather_texts(con, slots, tables), radar_frames(slots, tables.crops))
