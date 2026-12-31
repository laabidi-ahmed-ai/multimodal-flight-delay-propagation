"""What the API receives and what it answers.

A request holds raw facts only, as they are known 2 hours before the scheduled departure (T_pred):
schedule, delays, coded weather texts, radar images. The features are computed by the service.

The checks written here need nothing but the request. Those that need the airport table or the clock
(known airport, hub, real local time, T_pred reached, report of the right airport) are in
src/api/tables.py. Both answer with a 422 error.
"""
from __future__ import annotations

import datetime as dt
import re
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

MAX_EARLIER_FLIGHTS = 40        # the longest chain of the validation months has 21 flights
MAX_PNG_CHARS = 400_000         # a 384 x 384 image stays under 200,000 characters in base64


def without_end_mark(text: str) -> str:
    """The text without the '=' that ends a coded bulletin. The training texts do not have it (one
    METAR in 7 million does), and it hides the last word: '+TSRA=' is not read as a storm."""
    return re.sub(r"[\s=]*=\s*$", "", text)


Airport = Annotated[str, Field(pattern="^[A-Z0-9]{3}$", description="Airport code, e.g. ORD")]
CodedText = Annotated[str, Field(min_length=1, max_length=500), AfterValidator(without_end_mark)]
# Anything outside these limits is a mistake: real delays go from -128 to 4,352 minutes, and the
# largest real count is 250
Delay = Annotated[float, Field(ge=-1_440, le=10_080)]
Count = Annotated[int, Field(le=1_000)]
Day = Annotated[dt.date, Field(ge=dt.date(2023, 12, 1), le=dt.date(2099, 12, 31))]
UtcTime = Annotated[AwareDatetime, Field(ge=dt.datetime(2023, 12, 1, tzinfo=dt.UTC),
                                         lt=dt.datetime(2100, 1, 1, tzinfo=dt.UTC))]


class Facts(BaseModel):
    """Base of every part of the request. An unknown field is an error: a misspelled
    departure_delay_min would otherwise be read as "has not left"."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


# ---- the flight and the earlier flights of its aircraft ------------------------------------------

class Schedule(Facts):
    origin: Airport
    destination: Airport
    date: Day = Field(description="Scheduled departure: local date at the origin")
    time: str = Field(pattern="^[0-9]{2}:[0-9]{2}$",
                      description="Scheduled departure: local time at the origin, HH:MM")
    duration_min: float = Field(gt=0, le=1440, description="Scheduled duration, gate to gate")


class Flight(Schedule):
    airline: str = Field(pattern="^[A-Z0-9]{2}$",
                         description="Code of the airline that operates the flight, e.g. UA")
    number: int = Field(ge=0, le=9999, description="Flight number (a name only, not an input)")
    distance_miles: float = Field(gt=0, le=6000)

    @model_validator(mode="after")
    def _two_airports(self):
        if self.origin == self.destination:
            raise ValueError("origin and destination are the same airport")
        return self


class EarlierFlight(Schedule):
    """An earlier flight of the same aircraft. A cancelled one stays in, without delays."""
    departure_delay_min: Delay | None = Field(
        default=None, description="Real minus scheduled departure; null = not left at T_pred")
    arrival_delay_min: Delay | None = Field(
        default=None, description="Real minus scheduled arrival; null = not landed at T_pred")

    @model_validator(mode="after")
    def _left_before_landing(self):
        if self.arrival_delay_min is not None and self.departure_delay_min is None:
            raise ValueError("arrival_delay_min is given without departure_delay_min")
        return self


class AirportState(Facts):
    """How busy and how late the airports are. Only US domestic flights of the airlines that report
    to BTS are counted, cancelled flights included, as in the training data."""
    origin_departures_same_hour: Count = Field(
        ge=1, description="Departures scheduled at the origin in the UTC hour of this departure, "
                          "this flight included")
    origin_departures_3_hours: Count = Field(
        ge=1, description="The same count, from the hour before to the hour after")
    destination_arrivals_same_hour: Count = Field(
        ge=1, description="Arrivals scheduled at the destination in the UTC hour of this arrival, "
                          "this flight included")
    origin_departures_last_2h: Count = Field(
        ge=0, description="Departures scheduled at the origin in the 2 hours before T_pred")
    origin_late_last_2h: Count = Field(
        ge=0, description="How many of them were already known at T_pred to be 15+ min late")

    @model_validator(mode="after")
    def _counts_agree(self):
        if self.origin_departures_3_hours < self.origin_departures_same_hour:
            raise ValueError("origin_departures_3_hours is below origin_departures_same_hour")
        if self.origin_late_last_2h > self.origin_departures_last_2h:
            raise ValueError("origin_late_last_2h is above origin_departures_last_2h")
        return self


# ---- weather and radar of one airport ------------------------------------------------------------

class Metar(Facts):
    time_utc: UtcTime = Field(description="The time written in the report, with its date")
    text: CodedText = Field(description="The coded report")


class TafGroup(Facts):
    """One group of a forecast: the first one ("initial"), FM ("from"), TEMPO or PROB."""
    type: Literal["initial", "from", "tempo", "prob30", "prob40"]
    start_utc: UtcTime
    end_utc: UtcTime | None = Field(
        default=None, description="End of a tempo / prob30 / prob40 group; the others last until "
                                  "the next one")
    text: CodedText = Field(description="The coded text of the group")

    @model_validator(mode="after")
    def _temporary_groups_end(self):
        if self.type not in ("initial", "from") and self.end_utc is None:
            raise ValueError(f"a {self.type} group needs end_utc")
        return self


class Taf(Facts):
    issued_utc: UtcTime
    kind: Literal["routine", "amendment", "correction", "delayed"]
    groups: list[TafGroup] = Field(min_length=1, max_length=40)


class RadarImage(Facts):
    """One hourly crop of the IEM n0q composite, centred on the airport."""
    hour_utc: UtcTime = Field(description="The whole hour the image is named after")
    published_utc: UtcTime = Field(description="When the image became available")
    png_base64: str = Field(max_length=MAX_PNG_CHARS,
                            description="384 x 384 PNG of the raw values: 0 = no echo, 255 = "
                                        "outside the national image")

    @model_validator(mode="after")
    def _whole_hour(self):
        if (self.hour_utc.minute, self.hour_utc.second, self.hour_utc.microsecond) != (0, 0, 0):
            raise ValueError("hour_utc must be a whole hour")
        return self


class AirportWeather(Facts):
    """Every part is optional: a missing source is handled as in the training data."""
    metar: list[Metar] = Field(default=[], max_length=150)
    taf: list[Taf] = Field(default=[], max_length=40,
                           description="In the order they were sent: of two forecasts issued at "
                                       "the same minute, the last one counts")
    radar: list[RadarImage] = Field(default=[], max_length=3)


class PredictionRequest(Facts):
    """What is known about one flight 2 hours before its scheduled departure."""
    flight: Flight
    earlier_flights: list[EarlierFlight] = Field(
        default=[], max_length=MAX_EARLIER_FLIGHTS,
        description="Earlier US domestic flights of the same aircraft: all of them since its last "
                    "stop of more than 4 hours, and at least the last one, even from the day "
                    "before (in training, 99.9 % of the flights had one)")
    airport_state: AirportState
    origin_weather: AirportWeather = AirportWeather()
    destination_weather: AirportWeather = AirportWeather()


# ---- the answer ----------------------------------------------------------------------------------

class Reason(BaseModel):
    """One group of facts and what it did to the chance of 15+ minutes late."""
    group: str = Field(description="What it is about, e.g. the aircraft's previous flights")
    effect: Literal["raises", "lowers"] = Field(
        description="On the chance, compared with the average training flight")
    contribution: float = Field(
        description="Its part of the log-odds, the scale on which XGBoost adds up its trees: 0 = "
                    "no effect, +0.7 doubles the odds of 15+ min late, -0.7 halves them")
    facts: dict[str, str] = Field(
        description="The strongest facts that push the same way as the group, 3 at most. Those "
                    "that pull the other way are not listed. 'missing' = the source was not there: "
                    "the model reacted to its absence")


class Explanation(BaseModel):
    """Why the chance of 15+ minutes late is high or low: a short text, then the reasons behind it.

    The reasons explain XGBoost, half of the production average. The fusion, the other half, is not
    explained. A reason is what moved the model, not a proven cause of a delay.
    """
    text: str = Field(
        description="The prediction, its main reasons and the aircraft's next flight, in plain "
                    "English. One more sentence is added when the two models disagree")
    written_by: str = Field(
        description="Who wrote the sentences of the reasons: 'template' = our code. With "
                    "?llm=true, the name of the LLM when its sentences passed the check: they say "
                    "nothing but the facts given to it. The other sentences are always ours")
    note: str | None = Field(
        description="Why the LLM was asked but not used, otherwise null")
    chance_xgboost: float = Field(description="The chance given by XGBoost alone: the reasons "
                                              "explain this one")
    chance_fusion: float = Field(description="The chance given by the fusion alone")
    warning: str | None = Field(
        description="Given when the two chances are more than 0.2 apart, otherwise null: the "
                    "reasons then tell only one side")
    base_log_odds: float = Field(
        description="Where every flight starts: the average training flight. Added to all the "
                    "contributions, it gives chance_xgboost = 1 / (1 + exp(-sum)), up to rounding")
    reasons: list[Reason] = Field(description="Strongest first")


class Prediction(BaseModel):
    flight: str
    departure_utc: dt.datetime
    t_pred_utc: dt.datetime = Field(description="The prediction moment: nothing later was used")
    expected_delay_min: float = Field(description="Expected departure delay (a median)")
    chance_late_15_min: float = Field(description="Chance of leaving 15 minutes late or more")
    risk: Literal["low", "watch", "alert"]
    next_flight_delay_min: float = Field(
        description="Expected departure delay of the aircraft's next flight, if it leaves the "
                    "destination again within 4 hours")
    missing: list[str] = Field(description="What the models did not have for this flight")
    ignored: list[str] = Field(description="What was sent but not used, and why")
    explanation: Explanation
    facts: dict[str, str] = Field(description="The main facts the prediction is based on")
