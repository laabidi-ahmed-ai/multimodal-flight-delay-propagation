"""Tests of the sentences written by an LLM (src/explain/llm.py) and of their measure: what is sent,
what happens when they cannot be used, and that the key never comes out.

Groq is always replaced by a stand-in, and tests/conftest.py stops any test that would look for an
address on the internet. The check of the sentences is in tests/test_briefing.py.
"""
import json
import logging
import os
import socket

import pandas as pd
import pytest
import requests

from src.explain import briefing, llm, text_quality
from src.ingest.utils import REPO_ROOT

KEY = "gsk_this_is_a_secret"
SHEET = briefing.fact_sheet("2026-02-07|UA|374|ORD|LAX|1440", [
    {"group": "the aircraft's previous flights", "effect": "raises", "contribution": 4.0,
     "facts": {"previous leg of the aircraft": "still on the ground, at least 120 min late"}},
    {"group": "planned ground time", "effect": "lowers", "contribution": -1.0,
     "facts": {"planned ground time (buffer)": "78 min"}}])
OURS = briefing.template(SHEET, "alert")
BETTER = {name: text.replace("aircraft: it is", "aircraft, which is").replace("But", "However,")
          for name, text in OURS.items()}


def body(sentences, **message) -> bytes:
    """The answer of Groq, as its page describes it."""
    return json.dumps({"choices": [{"message": {"content": json.dumps(sentences), **message}}]}
                      ).encode()


def error(code) -> bytes:
    return json.dumps({"error": {"message": f"Organization org_42 sent {KEY}", "code": code}}
                      ).encode()


@pytest.fixture
def groq(monkeypatch):
    """groq(status, content, error) -> the calls received by the stand-in, which then answers."""
    def answer_with(status: int = 200, content: bytes = b"", error: Exception | None = None):
        calls = []

        def post(address, **call):
            calls.append((address, call))
            if error:
                raise error
            answer = requests.Response()
            answer.status_code, answer._content = status, content
            answer.headers["x-ratelimit-remaining-requests"] = "42"
            return answer

        monkeypatch.setattr(requests, "post", post)
        monkeypatch.setenv("GROQ_API_KEY", KEY)
        return calls
    return answer_with


# ---- the call ------------------------------------------------------------------------------------

def test_a_better_text_is_shown_with_the_name_of_its_writer(groq):
    groq(content=body(BETTER))
    assert BETTER != OURS
    assert llm.write(SHEET, "alert") == (BETTER, "openai/gpt-oss-120b", None)


def test_what_is_sent(groq):
    """The instruction, the invented examples, the reasons of the flight: nothing else."""
    calls = groq(content=body(BETTER))
    llm.write(SHEET, "alert")
    [(address, call)] = calls                                           # one call, no second try
    assert address == "https://api.groq.com/openai/v1/chat/completions" and call["timeout"] == 15
    signed = call["auth"](requests.Request("POST", address).prepare())
    assert signed.headers["Authorization"] == f"Bearer {KEY}"
    sent = call["json"]
    assert (sent["model"], sent["temperature"], sent["reasoning_effort"],
            sent["include_reasoning"]) == ("openai/gpt-oss-120b", 0, "low", False)
    assert [message["role"] for message in sent["messages"]] == [
        "system", "user", "assistant", "user", "assistant", "user"]
    assert sent["messages"][0]["content"] == llm.INSTRUCTION
    assert json.loads(sent["messages"][-1]["content"]) == SHEET
    assert "374" not in json.dumps(sent) and KEY not in json.dumps(sent)


def test_without_any_reason_nothing_is_sent(groq):
    calls = groq(content=body(BETTER))
    assert llm.write({}, "low") == ({}, "template", "The LLM was not used: this prediction has no "
                                                    "reason to explain.")
    assert calls == []


def test_the_strict_schema_asks_one_text_for_each_reason():
    """Strict mode: every object is closed and every field is required."""
    wanted = llm.question(SHEET, "a model")["response_format"]["json_schema"]
    assert wanted["strict"] is True and wanted["schema"] == {
        "type": "object", "additionalProperties": False, "required": ["reason 1", "reason 2"],
        "properties": {"reason 1": {"type": "string"}, "reason 2": {"type": "string"}}}


def test_the_examples_are_real_sheets_with_good_answers():
    """Written by hand in llm.py: a phrase changed in briefing.py must change there too."""
    aircraft, storm, ground, route = (
        {"group": group, "effect": effect, "contribution": 1, "facts": facts}
        for group, effect, facts in (
            ("the aircraft's previous flights", "lowers", {
                "previous leg of the aircraft": "in the air, left -6 min vs schedule",
                "largest delay known on the chain": "-2 min"}),
            ("weather and radar at the destination", "raises", {
                "destination TAF: thunderstorm forecast at arrival": "yes",
                "destination METAR: ceiling": "800 ft"}),
            ("planned ground time", "raises", {"planned ground time (buffer)": "35 min"}),
            ("airline and route", "raises", {"airline": "XX", "scheduled duration": "150 min"})))
    key = "2026-01-15|XX|100|ORD|BOS|0900"
    assert [sheet for sheet, _ in llm.EXAMPLES] == [
        briefing.fact_sheet(key, [aircraft, storm]), briefing.fact_sheet(key, [ground, route])]
    for sheet, answer in llm.EXAMPLES:
        for risk in ("low", "watch", "alert"):
            assert briefing.problem(answer, sheet, risk) is None
            assert briefing.template(sheet, risk) != answer


@pytest.mark.parametrize(("value", "model"), [
    (None, "openai/gpt-oss-120b"), ("", "openai/gpt-oss-120b"),         # empty as in .env.example
    ("openai/gpt-oss-20b", "openai/gpt-oss-20b")])
def test_the_model_can_be_changed(groq, monkeypatch, value, model):
    calls = groq(content=body(BETTER))
    if value is not None:
        monkeypatch.setenv("GROQ_MODEL", value)
    assert llm.write(SHEET, "alert")[1] == calls[0][1]["json"]["model"] == model


def test_the_same_words_in_plain_signs():
    """gpt-oss likes narrow spaces and long hyphens; the check compares words, not signs."""
    assert llm.clean("the\u202f[98%\u00a0chance]  of an on\u2011time flight\u2019s\nstart") == (
        "The 98 % chance of an on-time flight's start")


def test_the_commas_that_the_llm_forgets():
    """16 of the 60 texts of the first version had ": with" or a verb in the wrong form."""
    assert llm.clean("It raises the chance:  with 45 min, and: it has a colon.") == (
        "It raises the chance, with 45 min, and: it has a colon.")
    assert llm.clean("Also the traffic raises it.") == "Also, the traffic raises it."
    assert llm.clean("Also, the traffic also raises it.") == "Also, the traffic also raises it."


# ---- when it cannot be used ----------------------------------------------------------------------

FAILURES = {
    "wrong key": ({"status": 401, "content": error("invalid_api_key")}, "Groq refused the key"),
    "no permission": ({"status": 403, "content": b""},
                      "Groq answered with the error 403 for openai/gpt-oss-120b"),
    "limit reached": ({"status": 429, "content": error("rate_limit_exceeded")},
                      "the limit of the Groq account is reached"),
    "model stopped by Groq": (
        {"status": 400, "content": error("model_decommissioned")},
        "Groq answered with the error 400 model_decommissioned for openai/gpt-oss-120b"),
    "JSON that the LLM could not write": (
        {"status": 400, "content": error("json_validate_failed")},
        "Groq answered with the error 400 json_validate_failed for openai/gpt-oss-120b"),
    "another address": ({"status": 307, "content": b""},
                        "Groq answered with the error 307 for openai/gpt-oss-120b"),
    "error without a code": ({"status": 503, "content": b"<html>"},
                             "Groq answered with the error 503 for openai/gpt-oss-120b"),
    "error with a strange code": ({"status": 500, "content": error(f"key {KEY}")},
                                  "Groq answered with the error 500 for openai/gpt-oss-120b"),
    "too slow": ({"error": requests.ReadTimeout(KEY)}, "no answer in 15 seconds"),
    "no connection in time": ({"error": requests.ConnectTimeout(KEY)}, "no answer in 15 seconds"),
    "no internet": ({"error": requests.ConnectionError(KEY)}, "Groq could not be reached"),
    "an error of the system": ({"error": OSError(KEY)}, "Groq could not be reached"),
    "an error that nobody expected": ({"error": KeyError(KEY)}, "unexpected KeyError"),
    "not JSON": ({"content": b"oops"}, "its answer could not be read"),
    "no text": ({"content": body(BETTER, content=None)}, "its answer could not be read"),
    "a text that is not the JSON asked for": ({"content": body(BETTER, content="Hello.")},
                                              "its answer could not be read"),
    "a list": ({"content": body(list(BETTER.values()))}, "its answer could not be read"),
    "a sentence that is not a text": ({"content": body(BETTER | {"reason 2": 5})},
                                      "its answer could not be read"),
    "a missing sentence": ({"content": body({"reason 1": BETTER["reason 1"]})},
                           "its answer could not be read"),
    "a refused text": (
        {"content": body({name: text.replace("120", "130") for name, text in BETTER.items()})},
        "its text was refused (reason 1: '130' is not used as in the sheet)")}


@pytest.mark.parametrize("failure", FAILURES)
def test_our_text_and_a_note_when_the_llm_cannot_be_used(groq, caplog, capsys, failure):
    how, why = FAILURES[failure]
    calls = groq(**how)
    with caplog.at_level(logging.DEBUG):
        found = llm.write(SHEET, "alert")
    assert found == (OURS, "template", f"The LLM was not used: {why}.")
    assert len(calls) == 1                                              # no second try
    assert KEY not in str(found) + caplog.text + "".join(capsys.readouterr())
    assert "org_42" not in str(found)                                   # nor the account


@pytest.mark.parametrize(("key", "why"), [
    ("", "the environment variable GROQ_API_KEY is empty"),
    ("  ", "the environment variable GROQ_API_KEY is empty"),
    # http.client would refuse this one, with the key in its message
    (f"{KEY}\n{KEY}", "the key holds a character that cannot be sent"),
    (f"{KEY}\u00e9", "the key holds a character that cannot be sent")])
def test_without_a_usable_key_nothing_is_sent(groq, monkeypatch, key, why):
    calls = groq(content=body(BETTER))
    monkeypatch.setenv("GROQ_API_KEY", key)
    assert llm.write(SHEET, "alert") == (OURS, "template", f"The LLM was not used: {why}.")
    monkeypatch.delenv("GROQ_API_KEY")
    assert "GROQ_API_KEY is empty" in llm.write(SHEET, "alert")[2]
    assert calls == []


# ---- the real library `requests`, stopped before the internet ------------------------------------

def test_a_wrong_certificate_path_gives_our_text(monkeypatch):
    """`requests` raises a plain OSError here, not one of its own errors: the API answered 500."""
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "a/path/that/does/not/exist.pem")
    with pytest.raises(OSError, match="invalid path") as raised:
        requests.post(llm.ADDRESS, timeout=1)
    assert not isinstance(raised.value, requests.RequestException)
    assert llm.write(SHEET, "alert") == (OURS, "template", "The LLM was not used: Groq could not "
                                                           "be reached.")


@pytest.mark.parametrize("status", [200, 307])
def test_a_netrc_file_does_not_replace_the_key(monkeypatch, tmp_path, status):
    """A default login of this file was sent to Groq in place of the key. After a redirection,
    `requests` reads the file again: none is followed."""
    file, seen = tmp_path / "netrc", []
    file.write_text("default login someone password an-invented-password\n", encoding="utf-8")
    monkeypatch.setenv("NETRC", str(file))
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    assert requests.utils.get_netrc_auth(llm.ADDRESS) == ("someone", "an-invented-password")

    def send(_adapter, request, **_options):
        seen.append(request.headers["Authorization"])
        answer = requests.Response()
        answer.status_code, answer._content = status, body(BETTER)
        answer.url, answer.request = request.url, request
        answer.headers["location"] = llm.ADDRESS + "/elsewhere"
        return answer

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    assert llm.write(SHEET, "alert")[1] == ("openai/gpt-oss-120b" if status == 200 else "template")
    assert seen == [f"Bearer {KEY}"]


# ---- the tests and the files keep the key and the internet out -----------------------------------

@pytest.fixture(scope="module")
def shared():
    """What a fixture shared by several tests can see. Never an assertion on os.environ itself: a
    failure would print it, with the key."""
    try:
        socket.getaddrinfo("example.invalid", 443)
        stopped = False
    except pytest.fail.Exception:
        stopped = True
    except OSError:
        stopped = False
    return {"internet stopped": stopped, "key hidden": os.environ.get(llm.KEY_VARIABLE) is None}


def test_the_guard_starts_before_the_shared_fixtures(shared):
    assert shared == {"internet stopped": True, "key hidden": True}


def test_no_test_can_reach_the_internet():
    """The guard of tests/conftest.py works, and it hides the key of the computer."""
    assert (llm.KEY_VARIABLE, llm.MODEL_VARIABLE) == ("GROQ_API_KEY", "GROQ_MODEL")
    with pytest.raises(pytest.fail.Exception, match=r"api\.groq\.com"):
        requests.post(llm.ADDRESS, timeout=1)
    with pytest.raises(pytest.fail.Exception):
        socket.create_connection(("example.org", 443), timeout=1)


def test_no_key_in_the_files_of_the_repository():
    """.env.example is public and empty; .env and its copies (.env.local ...) stay out of git, and
    out of the Docker image."""
    def lines(name: str) -> list[str]:
        written = (REPO_ROOT / name).read_text(encoding="utf-8-sig").splitlines()
        return [line for line in written if line and not line.startswith("#")]

    assert lines(".env.example") == ["GROQ_API_KEY=", "GROQ_MODEL="]
    about_env = [line for line in lines(".gitignore") if ".env" in line and line != ".envrc"]
    assert ".env" in about_env
    # the last line that matches a file wins: the exception must come last
    assert about_env[-2:] == [".env.*", "!.env.example"]
    assert lines(".dockerignore") == ["*", "!requirements-api.txt", "!src/**/*.py", "!sql/**/*.sql"]


# ---- measure 3 -----------------------------------------------------------------------------------

FLIGHTS = pd.DataFrame({"risk": ["alert"] * 3}, index=["one", "two", "three"])


def ask(path, calls: int = 100) -> None:
    text_quality.ask_groq(path, FLIGHTS, dict.fromkeys(FLIGHTS.index, SHEET), calls)


@pytest.fixture
def waits(monkeypatch) -> list[float]:
    """The pauses between the calls, noted and not made."""
    out = []
    monkeypatch.setattr(text_quality.time, "sleep", out.append)
    return out


def test_every_answer_is_saved_and_no_flight_is_asked_twice(groq, waits, tmp_path, capsys):
    path, calls = tmp_path / "answers.jsonl", groq(content=body(BETTER))
    ask(path, calls=2)
    assert [answer["flight"] for answer in text_quality.saved_answers(path)] == ["one", "two"]
    ask(path)
    ask(path)
    assert [answer["flight"] for answer in text_quality.saved_answers(path)] == list(FLIGHTS.index)
    assert len(calls) == 3
    assert waits == [text_quality.PAUSE_S]                              # between the first two
    text_quality.report(text_quality.answers_that_count(path), tmp_path / "texts.md")
    printed = capsys.readouterr().out
    assert "2 of 2 asked; calls left today: 42" in printed
    assert "accepted: 3 of 3 (alert 3 of 3)" in printed
    assert KEY not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("change", ["model", "instruction"])
def test_an_answer_counts_only_for_the_same_model_and_instruction(groq, waits, monkeypatch,
                                                                  tmp_path, change):
    path, calls = tmp_path / "answers.jsonl", groq(content=body(BETTER))
    ask(path)
    if change == "model":
        monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    else:
        monkeypatch.setattr(llm, "INSTRUCTION", llm.INSTRUCTION + " Be short.")
    assert text_quality.answers_that_count(path) == []
    with pytest.raises(SystemExit, match="no saved answer"):
        text_quality.report([], tmp_path / "texts.md")
    ask(path)
    assert len(calls) == 6 and len(text_quality.saved_answers(path)) == 6        # nothing is lost
    assert len(text_quality.answers_that_count(path)) == 3


@pytest.mark.parametrize("failure", [
    {"error": requests.ReadTimeout()}, {"status": 503},
    {"status": 400, "content": error("json_validate_failed")}])
def test_a_failure_of_the_llm_is_a_result(groq, tmp_path, failure):
    """The API would have given our text: the call counts as refused."""
    path = tmp_path / "answers.jsonl"
    groq(**failure)
    ask(path, calls=1)
    [answer] = text_quality.answers_that_count(path)
    sentences, why = text_quality.verdict(answer)
    assert sentences == {} and why == answer["error"] and answer["body"] is None


@pytest.mark.parametrize("failure", [
    {"status": 429}, {"status": 401}, {"status": 404}, {"error": requests.ConnectionError()},
    {"status": 400}, {"status": 400, "content": error("model_decommissioned")},
    {"status": 400, "content": error("json_validate_failed_too")}])
def test_the_measure_stops_when_nothing_can_be_measured(groq, tmp_path, failure):
    """Over the limit, without a valid key, without internet, or with a model that Groq has stopped:
    no flight is marked as done."""
    calls = groq(**failure)
    with pytest.raises(SystemExit, match="stopped after 0 calls: "):
        ask(tmp_path / "answers.jsonl")
    assert len(calls) == 1 and not (tmp_path / "answers.jsonl").exists()


def test_the_final_numbers_come_from_new_flights(groq, waits, monkeypatch, tmp_path, capsys):
    """The whole command: no flight of an older file is asked again, and these files do not
    change."""
    flights = pd.DataFrame({"risk": ["low", "watch", "alert"] * 120,
                            "pred_next_delay": [1.0, 2.0, 3.0, 4.0, 5.0, None] * 60},
                           index=[f"flight {n}" for n in range(360)])
    monkeypatch.setattr(text_quality, "load_config", dict)
    monkeypatch.setattr(text_quality, "run_dir", lambda _cfg, _name: tmp_path)
    monkeypatch.setattr(text_quality, "predictions", lambda _cfg: flights)
    monkeypatch.setattr(text_quality, "fact_sheets",
                        lambda _cfg, asked: dict.fromkeys(asked.index, SHEET))

    def run(part: str) -> pd.DataFrame:
        monkeypatch.setattr("sys.argv", ["text_quality", "--llm", part])
        text_quality.main()
        return pd.DataFrame(text_quality.saved_answers(tmp_path / f"llm_reasons_{part}.jsonl"))

    calls = groq(content=body(BETTER))
    tuning = run("tuning")
    # 10 flights that the final part would take first, in a file of another version
    first = text_quality.llm_flights(flights, "final", set(tuning["flight"])).index[:10]
    older = tmp_path / "llm_final.jsonl"
    older.write_text("".join(json.dumps({"flight": key}) + "\n" for key in first))
    before = older.read_bytes()
    final = run("final")
    assert len(calls) == 80 and older.read_bytes() == before
    assert final["risk"].value_counts().to_dict() == {"low": 20, "watch": 20, "alert": 20}
    assert not set(final["flight"]) & (set(tuning["flight"]) | set(first))
    assert flights.loc[final["flight"], "pred_next_delay"].notna().all()
    assert run("final").equals(final) and len(calls) == 80       # a second run only prints
    assert "accepted: " in capsys.readouterr().out
    # another instruction needs new flights again
    monkeypatch.setattr(llm, "INSTRUCTION", llm.INSTRUCTION + " Be short.")
    again = run("final").iloc[60:]
    asked = set(final["flight"]) | set(tuning["flight"]) | set(first)
    assert len(again) == 60 and not set(again["flight"]) & asked
