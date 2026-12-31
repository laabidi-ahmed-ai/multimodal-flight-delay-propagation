"""The reasons in better English: an LLM words their facts, our code checks its sentences.

The only file of the API that reaches the internet, and only for POST /predict?llm=true. It sends to
Groq the instruction and the examples below, and the reasons of one prediction: no flight number, no
predicted number. Their sheet (briefing.fact_sheet) holds our phrases, codes and numbers: no text
typed by the caller can give an order to the LLM.

The LLM never predicts and never decides what is shown: its sentences go through briefing.problem.
No key, no answer in time, a refused sentence, any error: the API then gives our own sentences and a
note that says why. There is no second try: ours are good enough.

Environment variables: GROQ_API_KEY, and GROQ_MODEL to replace the model when Groq stops it.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata

import requests

from src.explain import briefing

ADDRESS = "https://api.groq.com/openai/v1/chat/completions"
KEY_VARIABLE, MODEL_VARIABLE = "GROQ_API_KEY", "GROQ_MODEL"
MODEL = "openai/gpt-oss-120b"
TIMEOUT_S = 15               # to connect, then to wait for the answer: 1 to 3 seconds in practice
MAX_TOKENS = 2_000           # of the answer, its hidden reasoning included
OUR_TEXT = "template"        # the writer named in the answer when the text is ours

INSTRUCTION = """\
You receive the reasons behind the chance that a flight leaves late. Put them into fluent, plain \
English for readers who are not specialists: one sentence for each reason.

- The words in [brackets] are locked: copy them exactly, without the brackets. The words around \
them only show one way to link them: improve them, but keep the parentheses.
- Each sentence names its reason ("what"), gives its direction ("effect") and tells its "facts", \
both when there are two.
- A fact follows a colon (": it is ..."), or a comma when it starts with "with" (", with ..."). \
Two facts are linked by "and".
- The sentence of reason 1 starts with "The main reason". That of reason 2 says its "link" with \
reason 1.
- Add nothing: no other number, place, airline, weather, cause, judgement or advice, no number in \
letters, no dash. Use the word "flight" only as the facts do."""
# Invented reasons and good answers, sent before the real ones: the second reason goes the other
# way, then the same way
EXAMPLES = (
    ({"reason 1": {"what": "its [aircraft]", "effect": "[lowers] the chance", "facts": [
          "it is in the air on its [previous flight], which [left 6 min early]",
          "[no delay is known on its previous flights]"]},
      "reason 2": {"link": "on the other hand", "what": "the [weather at BOS]",
                   "effect": "[raises] the chance", "facts": [
          "with [a thunderstorm forecast at arrival time]",
          "with [a cloud ceiling of 800 ft reported]"]}},
     {"reason 1": "The main reason is its aircraft, which lowers the chance: it is already in the "
                  "air on a previous flight that left 6 min early, and no delay is known on its "
                  "previous flights.",
      "reason 2": "On the other hand, the weather at BOS raises the chance, with a thunderstorm "
                  "forecast at arrival time and a cloud ceiling of 800 ft reported."}),
    ({"reason 1": {"what": "the [planned ground time]", "effect": "[raises] the chance", "facts": [
          "with [35 min] planned on the [ground] before this flight"]},
      "reason 2": {"link": "also", "what": "the [airline and route]",
                   "effect": "[raise] the chance", "facts": [
          "it is [operated by XX]", "it is [planned to take 150 min]"]}},
     {"reason 1": "The main reason is the planned ground time, which raises the chance, with 35 "
                  "min planned on the ground before this flight.",
      "reason 2": "The airline and route also raise the chance: it is operated by XX and planned "
                  "to take 150 min."}))

PROBLEMS = {401: "Groq refused the key", 429: "the limit of the Groq account is reached"}
SIGNS = str.maketrans({**dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2212", "-"), "\u2019": "'",
                       "[": None, "]": None})


class NotUsed(Exception):
    """Why the text of the LLM is not shown. The words are ours and never hold the key."""


def model_name() -> str:
    """An empty variable (as in .env.example) means the usual model."""
    return os.environ.get(MODEL_VARIABLE, "").strip() or MODEL


def question(sheet: dict[str, dict], model: str) -> dict:
    """The body of the call. The strict schema makes the LLM write one text for each reason."""
    schema = {"type": "object", "additionalProperties": False, "required": list(sheet),
              "properties": {name: {"type": "string"} for name in sheet}}
    messages = [("system", INSTRUCTION)]
    for reasons, answer in EXAMPLES:
        messages += [("user", json.dumps(reasons)), ("assistant", json.dumps(answer))]
    messages.append(("user", json.dumps(sheet)))
    return {"model": model, "temperature": 0, "max_completion_tokens": MAX_TOKENS,
            "reasoning_effort": "low", "include_reasoning": False,
            "messages": [{"role": role, "content": text} for role, text in messages],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "reasons", "strict": True, "schema": schema}}}


def ask(sheet: dict[str, dict], model: str) -> requests.Response:
    """One call to Groq, or NotUsed. The error of a library can quote the key: our own words replace
    it ("from None": it is not printed with them)."""
    key = os.environ.get(KEY_VARIABLE, "").strip()
    if not key:
        raise NotUsed(f"the environment variable {KEY_VARIABLE} is empty")
    if not (key.isascii() and key.isprintable()):
        raise NotUsed("the key holds a character that cannot be sent")

    def with_key(request: requests.PreparedRequest) -> requests.PreparedRequest:
        request.headers["Authorization"] = f"Bearer {key}"
        return request

    try:
        # Without auth=, `requests` replaces our key by the login of a .netrc file, if there is one.
        # It does the same when it follows a redirection: Groq does not need any.
        answer = requests.post(ADDRESS, json=question(sheet, model), timeout=TIMEOUT_S,
                               auth=with_key, allow_redirects=False)
    except requests.Timeout:
        raise NotUsed(f"no answer in {TIMEOUT_S} seconds") from None
    except OSError:              # the errors of `requests`, and that of a wrong certificate path
        raise NotUsed("Groq could not be reached") from None
    if answer.status_code != 200:
        # its short code ("model_decommissioned"), never its message: it can name the account
        code = re.search(r'"code": ?"([a-z_]{1,40})"', answer.text)
        error = f"{answer.status_code} {code[1]}" if code else answer.status_code
        raise NotUsed(PROBLEMS.get(answer.status_code,
                                   f"Groq answered with the error {error} for {model}"))
    return answer


def clean(text: str) -> str:
    """The same words in plain signs: usual spaces, hyphens and apostrophes, '98 %' for '98%', no
    bracket left from the sheet, the commas of ", with" and "Also,", a capital letter first."""
    text = unicodedata.normalize("NFKC", text).translate(SIGNS)
    text = " ".join(re.sub(r"(\d)%", r"\1 %", text).split()).replace(": with ", ", with ")
    text = re.sub(r"^also (?=\w)", "Also, ", text, flags=re.IGNORECASE)
    return text[:1].upper() + text[1:]


def sentences_in(body: bytes | str, sheet: dict[str, dict]) -> dict[str, str]:
    """{reason: its sentence} of the body of an answer. NotUsed when it is not what was asked."""
    try:
        written = json.loads(json.loads(body)["choices"][0]["message"]["content"])
        return {name: clean(written[name]) for name in sheet}
    except (ValueError, LookupError, TypeError):
        raise NotUsed("its answer could not be read") from None


def write(sheet: dict[str, dict], risk: str) -> tuple[dict[str, str], str, str | None]:
    """(sentences of the reasons, who wrote them, note): those of the LLM when they pass the check,
    otherwise ours and why."""
    model = model_name()
    try:
        if not sheet:
            raise NotUsed("this prediction has no reason to explain")
        sentences = sentences_in(ask(sheet, model).content, sheet)
        if wrong := briefing.problem(sentences, sheet, risk):
            raise NotUsed(f"its text was refused ({wrong})")
        return sentences, model, None
    except NotUsed as why:
        note = str(why)
    except Exception as error:   # an optional text must never break a prediction
        note = f"unexpected {type(error).__name__}"        # no message: it could quote the key
    return briefing.template(sheet, risk), OUR_TEXT, f"The LLM was not used: {note}."
