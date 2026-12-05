"""Aircraft rotation: previous / next leg, the broken-chain rules and what the previous leg tells
us at T_pred (docs/project_plan.md §5).

Pure functions on table rows (pandas Series or dicts) with Tail_Number, OriginAirportID,
DestAirportID, Cancelled, Diverted, sched_dep_utc, sched_arr_utc, DepDelay, ArrDelay.

Links use scheduled times only (known in advance), so building chains leaks nothing. The chain
threshold is a parameter (config.yaml chain_break_ground_time_hours).
"""
from __future__ import annotations

import pandas as pd

from src.transform.to_utc import as_utc

MIN_GROUND_MIN = 20       # a scheduled turnaround shorter than this is not real (swap or error)

# The statuses of the previous leg at T_pred (what the operations controller can know then).
ARRIVED = "arrived"
IN_THE_AIR = "in the air"
LATE_ON_GROUND = "late, still on the ground"
NOT_DUE = "not due yet"
NO_DELAY_DATA = "no delay data"   # departure time passed but DepDelay is empty (cancelled leg)


def neighbour_legs(legs: pd.DataFrame) -> pd.DataFrame:
    """The index of the previous and next leg of the same aircraft (prev_idx / next_idx).

    Legs are ordered by scheduled UTC departure across days, so red-eyes stay linked. Legs without
    a tail number or a UTC departure get no neighbour.
    """
    tail = legs["Tail_Number"].astype("string").str.strip()
    usable = tail.notna() & tail.ne("") & legs["sched_dep_utc"].notna()
    ordered = legs[usable].assign(_tail=tail[usable]).sort_values(
        ["_tail", "sched_dep_utc", "sched_arr_utc"], kind="stable")
    labels = pd.Series(ordered.index, index=ordered.index)
    by_tail = labels.groupby(ordered["_tail"])
    # shift(1) = "the row above inside the same tail" = the previous leg; shift(-1) = the next.
    out = pd.DataFrame({"prev_idx": by_tail.shift(1), "next_idx": by_tail.shift(-1)})
    return out.reindex(legs.index).astype("Int64")


def link_rules(prev, leg, threshold_h: float, min_ground_min: float = MIN_GROUND_MIN) -> dict:
    """The broken-chain rules for the link previous leg -> this leg. Each rule is True when it
    BREAKS the link; valid = no rule broken. ground_h = scheduled ground time (hours), NaN
    when the airports differ (a ground time has no meaning then).

    Rules: airport mismatch (BTS airport IDs, stable when a code is renamed), previous leg
    cancelled, previous leg diverted, ground time > threshold_h (overnight / maintenance),
    ground time < min_ground_min or negative (overlap: swap or data error), and ground time
    unknown (a scheduled time is missing: the link cannot be checked, so it is not trusted).
    """
    same_airport = prev["DestAirportID"] == leg["OriginAirportID"]
    ground_h = float("nan")
    if same_airport and pd.notna(prev["sched_arr_utc"]) and pd.notna(leg["sched_dep_utc"]):
        ground_h = (leg["sched_dep_utc"] - prev["sched_arr_utc"]).total_seconds() / 3600
    rules = {
        "airport_mismatch": not same_airport,
        "prev_cancelled": prev["Cancelled"] == 1,
        "prev_diverted": prev["Diverted"] == 1,
        # comparisons with NaN are False: an airport mismatch is counted by its own rule only
        "ground_too_long": ground_h > threshold_h,
        "ground_too_short": ground_h < min_ground_min / 60,
        "ground_unknown": bool(same_airport) and pd.isna(ground_h),
    }
    rules = {name: bool(broken) for name, broken in rules.items()}
    return {**rules, "valid": not any(rules.values()), "ground_h": ground_h}


def previous_leg_status(prev, t_pred) -> dict:
    """What the previous leg can tell the model at T_pred. Never a value that happens after T_pred.

    Uses only scheduled UTC times + delay minutes:
    actual departure = sched_dep_utc + DepDelay; actual arrival = sched_arr_utc + ArrDelay.
    The returned dict holds ONLY the keys allowed for its case (a forbidden value is absent):
    - "arrived"   (actual arrival <= T_pred): dep_delay_min, arr_delay_min (+ their times)
    - "in the air" (actual departure <= T_pred < actual arrival): dep_delay_min (+ its time)
    - "late, still on the ground" (sched departure <= T_pred < actual departure):
      known_min_delay_min = T_pred - scheduled departure (a lower bound), nothing else
    - "not due yet" (T_pred < scheduled departure): the schedule only
    - "no delay data": the departure time has passed but DepDelay is empty (cancelled leg)
    Call it for a VALID link (link_rules): a cancelled or diverted leg is not a previous leg.
    """
    t = as_utc(t_pred)
    sched_dep, sched_arr = prev["sched_dep_utc"], prev["sched_arr_utc"]
    dep_delay, arr_delay = prev["DepDelay"], prev["ArrDelay"]
    schedule = {"sched_dep_utc": sched_dep, "sched_arr_utc": sched_arr}   # known in advance

    if pd.isna(dep_delay):
        if pd.notna(sched_dep) and t < sched_dep:
            return {"status": NOT_DUE, **schedule}
        return {"status": NO_DELAY_DATA, **schedule}
    actual_dep = sched_dep + pd.Timedelta(minutes=float(dep_delay))
    if pd.notna(arr_delay) and pd.notna(sched_arr):
        actual_arr = sched_arr + pd.Timedelta(minutes=float(arr_delay))
        if actual_arr <= t:
            return {"status": ARRIVED, **schedule,
                    "dep_delay_min": float(dep_delay), "actual_dep_utc": actual_dep,
                    "arr_delay_min": float(arr_delay), "actual_arr_utc": actual_arr}
    if actual_dep <= t:            # also an EARLY departure (DepDelay < 0) that already left
        return {"status": IN_THE_AIR, **schedule,
                "dep_delay_min": float(dep_delay), "actual_dep_utc": actual_dep}
    if sched_dep <= t:             # it should have left, and at T_pred it has not
        return {"status": LATE_ON_GROUND, **schedule,
                "known_min_delay_min": (t - sched_dep).total_seconds() / 60}
    return {"status": NOT_DUE, **schedule}


# ---- What the model may see at T_pred (Gold inputs) ------------------------------------------
#
# A previous leg can be cancelled or diverted after T_pred, and BTS does not say when an airline
# cancelled a flight. So the inputs never use another flight's Cancelled / Diverted flags: they
# only see whether it has left or landed by T_pred. link_rules stays the rule for the
# propagation label and the aux_ columns (docs/project_plan.md §23).

RULE_ORDER = ("airport_mismatch", "prev_cancelled", "prev_diverted", "ground_too_long",
              "ground_too_short", "ground_unknown")      # order of link_rules: first one = reason
SCHEDULE_RULES = ("airport_mismatch", "ground_too_long", "ground_too_short", "ground_unknown")


def break_reason(rules: dict) -> str | None:
    """The first broken rule of a link_rules / link_rules_at_t_pred result (None = valid)."""
    return next((name for name in RULE_ORDER if rules.get(name)), None)


def link_rules_at_t_pred(prev, leg, threshold_h: float,
                         min_ground_min: float = MIN_GROUND_MIN) -> dict:
    """link_rules restricted to what is known in advance: the SCHEDULE rules only (airport
    mismatch, ground time too long / too short / unknown). The previous leg's cancellation or
    diversion is not a rule here (it may happen after T_pred, see above)."""
    rules = link_rules(prev, leg, threshold_h, min_ground_min)
    kept = {name: rules[name] for name in SCHEDULE_RULES}
    return {**kept, "valid": not any(kept.values()), "ground_h": rules["ground_h"]}


def previous_leg_status_at_t_pred(prev, t_pred) -> dict:
    """previous_leg_status for the model inputs: a CANCELLED previous leg is shown as what can
    be seen at T_pred, a leg that has not left: "late, still on the ground" once its scheduled
    departure has passed (with the known minimum delay), "not due yet" before. A diverted leg
    needs no special case: it has a DepDelay and no ArrDelay, so it is never "arrived"."""
    if prev["Cancelled"] == 1:
        t = as_utc(t_pred)
        sched_dep = prev["sched_dep_utc"]
        schedule = {"sched_dep_utc": sched_dep, "sched_arr_utc": prev["sched_arr_utc"]}
        if pd.notna(sched_dep) and sched_dep <= t:
            return {"status": LATE_ON_GROUND, **schedule,
                    "known_min_delay_min": (t - sched_dep).total_seconds() / 60}
        return {"status": NOT_DUE, **schedule}
    return previous_leg_status(prev, t_pred)


def known_delay_at(leg, t_pred) -> tuple[float | None, pd.Timestamp | None]:
    """(largest delay of ONE earlier leg known at T_pred, the moment it became known).

    arrived -> max(departure delay, arrival delay), known at the actual arrival;
    in the air -> departure delay, known at the actual departure;
    late, still on the ground -> the known minimum delay, known at T_pred;
    not due yet / no delay data -> (None, None): nothing is known.
    Same principle as previous_leg_status_at_t_pred (Gold: the chain's largest known delay).
    """
    s = previous_leg_status_at_t_pred(leg, t_pred)
    if s["status"] == ARRIVED:
        return max(s["dep_delay_min"], s["arr_delay_min"]), s["actual_arr_utc"]
    if s["status"] == IN_THE_AIR:
        return s["dep_delay_min"], s["actual_dep_utc"]
    if s["status"] == LATE_ON_GROUND:
        return s["known_min_delay_min"], as_utc(t_pred)
    return None, None
