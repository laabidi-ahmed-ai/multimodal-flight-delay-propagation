"""Send the ready-made requests to a running API and compare its answers with the known ones.

    python -m src.api.check_examples                       (an API started on this computer)
    docker exec NAME python -m src.api.check_examples      (inside its container, as the CI does)

The requests come from the API itself (GET /examples/{name}). An answer too far from the known one,
with another first reason or without its text is printed and the exit code is 1. Only the standard
library is used: the check shares no code with the service.
"""
from __future__ import annotations

import argparse
import json
import urllib.request

ADDRESS = "http://127.0.0.1:8000"
# What the API answers on the author's computer
KNOWN = {
    "alert": {"expected_delay_min": 140.3, "chance_late_15_min": 0.982,
              "next_flight_delay_min": 76.9},
    "calm": {"expected_delay_min": -3.4, "chance_late_15_min": 0.0526,
             "next_flight_delay_min": -3.4},
    "no_radar_no_taf": {"expected_delay_min": -4.9, "chance_late_15_min": 0.0808,
                        "next_flight_delay_min": -2.7}}
# The strongest reason of each answer: its group and its direction
FIRST_REASON = {"alert": ("the aircraft's previous flights", "raises"),
                "calm": ("the aircraft's previous flights", "lowers"),
                "no_radar_no_taf": ("the aircraft's previous flights", "lowers")}
# How far another computer may be: processors do not all round alike. Used by tests/test_api.py too.
TOLERANCE = {"expected_delay_min": 0.1, "chance_late_15_min": 0.002, "next_flight_delay_min": 0.2}


def ask(url: str, body: dict | None = None) -> dict:
    """The JSON answer of the API; with a body, the request is a POST."""
    request = urllib.request.Request(url, headers={"Content-Type": "application/json"},
                                     data=None if body is None else json.dumps(body).encode())
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def differences(answer: dict, known: dict) -> list[str]:
    """The numbers of an answer that are too far from the known ones."""
    # + 1e-9: for a computer, 140.4 - 140.3 is a little more than 0.1
    return [f"{field} is {answer[field]}, expected {value} +/- {TOLERANCE[field]}"
            for field, value in known.items()
            if abs(answer[field] - value) > TOLERANCE[field] + 1e-9]


def first_reason(answer: dict) -> tuple[str, str]:
    """(group, direction) of the strongest reason of an answer."""
    reasons = answer["explanation"]["reasons"]
    return (reasons[0]["group"], reasons[0]["effect"]) if reasons else ("no reason", "none")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the answers of a running API to its "
                                                 "example requests with the known ones.")
    parser.add_argument("--address", default=ADDRESS, help="default: %(default)s")
    address = parser.parse_args().address
    problems = []
    for name, known in KNOWN.items():
        answer = ask(f"{address}/predict", ask(f"{address}/examples/{name}"))
        first = first_reason(answer)
        print(f"{name}: " + ", ".join([*(f"{field} {answer[field]}" for field in known),
                                       f"first reason: {first[0]} ({first[1]})"]))
        problems += [f"{name}: {problem}" for problem in differences(answer, known)]
        if first != FIRST_REASON[name]:
            problems.append(f"{name}: the first reason is {first}, expected {FIRST_REASON[name]}")
        text, writer = (answer["explanation"].get(key) for key in ("text", "written_by"))
        print(f"  {text}")
        if not text or writer != "template":          # nothing here asks for the LLM
            problems.append(f"{name}: the text is {text!r}, written by {writer!r}")
    if problems:
        raise SystemExit("\n".join(["Not the known answers:", *problems]))
    print(f"The {len(KNOWN)} answers are the known ones.")


if __name__ == "__main__":
    main()
