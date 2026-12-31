"""The written explanation of a prediction: our two sentences, the facts of its reasons, the check.

Our code always writes the first sentence (the prediction) and the last one (the next flight). In
between, each main reason gets one sentence, from our template or from an LLM (src/explain/llm.py).
Its writer receives the fact sheet of the reasons and nothing else. A fact of the sheet:
    it is in the air on its [previous flight], which [left 4 min early]
The words in brackets hold its meaning: which flight, what happened, how much, early or late. They
are locked, like the name of the reason and its direction ("[raises] the chance"): a writer copies
them and only chooses the words around them. The check takes them out of a sentence. In what is
left, any number, any word that is neither in these facts nor in a short list of ordinary words, and
any wrong link with the reason before refuse it. The reasons explain the chance of leaving 15 or
more minutes late, never the minutes or the next flight.
"""
from __future__ import annotations

import re

from src.explain.reasons import CHAIN_BREAK_HOURS, MIN_FACT_WEIGHT
from src.models import demo_data

HOURS_BEFORE = 2             # config.yaml t_pred_hours_before_departure, as the models were trained
MAX_SENTENCES = 4            # the prediction, the reasons, the next flight
MAX_REASONS = 3              # the strongest ones ...
MIN_REASON_WEIGHT = MIN_FACT_WEIGHT     # ... if they weigh this share of the first
MAX_FACTS = 2                # of each reason: the text must stay short
MAX_LENGTH = 400             # of a sentence: the longest real one has 195 characters
LATE_MIN = 15                # the definition of late
# "The main reason is ..." without "raises" or "lowers" reads as the reason of this risk: does it
# raise the chance? A watch is neither high nor low: the direction must be said.
IMPLIED = {"alert": True, "low": False}
DISAGREE = ("Caution: the two models behind this prediction disagree, and the reasons explain only "
            "one of them.")

NAMES = {                    # the groups of reasons.py in plain words
    "the aircraft's previous flights": "its [aircraft]",
    "planned ground time": "the [planned ground time]",
    "delays already known at the origin": "the [delays already known at {origin}]",
    "traffic": "the [traffic]",
    "weather and radar at the origin": "the [weather at {origin}]",
    "weather and radar at the destination": "the [weather at {destination}]",
    "date and time": "the [date and time]",
    "airline and route": "the [airline and route]"}
PLURAL = ("the [delays", "the [date and time", "the [airline and route")

# {a fact of reasons.py ("label: value", as a pattern): the same fact in plain words}. {0} and {1}
# are the groups of the pattern. plain_words() ends the weather labels with "reported" (METAR) or
# "forecast at ... time" (TAF). Where a reason can hold two facts of the same kind (two counts, two
# winds), the whole fact is locked: nobody can mix them. A fact without a line is left out: a
# traveller would not understand it (age and kind of a report, station maintenance, dBZ ...).
PHRASES = {
    r"previous leg of the aircraft: in the air, left (.+) vs schedule":
        "it is in the air on its [previous flight], which [left {0}]",
    r"previous leg of the aircraft: arrived, (.+) vs schedule \(left (.+)\)":
        "its [previous flight] has already [landed], [{0}], after it [left {1}]",
    r"previous leg of the aircraft: still on the ground, at least 0 min late":
        "it is [still on the ground for its previous flight, which is due to leave now]",
    r"previous leg of the aircraft: still on the ground, (at least .+ late)":
        "it is [still on the ground for its previous flight, {0}]",
    r"previous leg of the aircraft: not due yet": "its [previous flight is not due to leave yet]",
    r"previous leg of the aircraft: no valid .+|no planned ground time: the aircraft's last .+":
        "it has [no previous flight that connects to this one] ([after a night stop, for example])",
    r"earlier flights of the aircraft: missing|no planned ground time: the earlier flights .+":
        "its [previous flights are not known]",
    r"largest delay known on the chain: (\d+ min) late":
        "the [largest delay known on its previous flights is {0}]",
    r"largest delay known on the chain: (?:.+ early|on time)":
        "[no delay is known on its previous flights]",
    r"position in the aircraft's chain: leg ([2-9]|\d\d+)":
        "this is [flight {0} in a row] for the aircraft",
    r"planned ground time \(buffer\): (.+)":
        "with [{0}] planned on the [ground] before this flight",

    r"origin: departures already known .+: 0% of 1 departures":
        "with [the only departure planned in the last 2 hours not known to be late]",
    r"origin: departures already known .+: 100% of 1 departures":
        "with [the only departure planned in the last 2 hours already 15 or more minutes late]",
    r"origin: departures already known .+: (\d+)% of (\d+) departures":
        "with [{0} % of the {1} departures planned in the last 2 hours already 15 or more minutes "
        "late]",
    r"origin: departures already known .+: no departure .+":
        "with [no departure planned in the last 2 hours]",
    r"origin: departures scheduled in the 2 hours before T_pred: (\d+)":
        "with [{0} departures planned from {origin} in the last 2 hours]",
    r"origin: departures scheduled in the hour of this departure: (\d+)":
        "with [{0} departures planned from {origin} in the same hour]",
    r"origin: departures scheduled from the hour before .+: (\d+)":
        "with [{0} departures planned from {origin} in the 3 hours around this one]",
    r"destination: arrivals scheduled in the hour of this arrival: (\d+)":
        "with [{0} arrivals planned at {destination} in the hour of its arrival]",

    r"departure hour: (\S+) to (\S+), local time": "it leaves [between {0} and {1} local time]",
    r"day of the week: (\w+)": "it leaves [on a {0}]",
    r"month: (\w+)": "it leaves [in {0}]",
    r"nearest major holiday: today": "it leaves [on a major holiday]",
    r"nearest major holiday: in (\d days?)": "it leaves [{0} before a major holiday]",
    r"nearest major holiday: (\d days?) ago": "it leaves [{0} after a major holiday]",
    r"nearest major holiday: 7 days away or more":
        "it leaves [at least 7 days away from a major holiday]",

    r"airline: ([A-Z0-9]{2})": "it is [operated by {0}]",
    r"airline: never seen in training": "it has [an airline that the model does not know]",
    r"origin airport: (\w+)": "it [leaves from {0}]",
    r"scheduled duration: (\d+ min)": "it is [planned to take {0}]",
    r"distance: ([\d,]+ miles)": "it [covers {0}]",

    r"thunderstorm (reported|forecast .+): yes": "with [a thunderstorm {0}]",
    r"thunderstorm (reported|forecast .+): no": "with [no thunderstorm {0}]",
    r"thunderstorm in the remarks reported: yes":
        "with [a thunderstorm mentioned in the remarks of the last report]",
    r"precipitation (.+): yes": "with [precipitation {0}]",
    r"precipitation (.+): no": "with [no precipitation {0}]",
    r"wind (.+): (\d+) kt, no gusts": "with [a wind of {1} knots and no gusts {0}]",
    r"wind (.+): (\d+) kt, gusts (\d+) kt": "with [a wind of {1} knots and gusts of {2} knots {0}]",
    r"wind (.+): .+; gusts up to (\d+) kt in a temporary forecast":
        "with [temporary gusts of up to {1} knots {0}]",
    r"(lowest )?visibility (.+): ([\d.]+ miles(?: or more)?)": "with [a {0}visibility of {2} {1}]",
    r"(lowest )?ceiling (.+): ([\d,]+ ft)": "with [a {0}cloud ceiling of {2} {1}]",
    r"(?:lowest )?ceiling (.+): none": "with [no cloud ceiling {0}]",
    r"(wind|visibility) reported: not reported": "with [the {0} not reported]",
    r"\w+ METAR: missing": "with [no weather report available]",
    r"\w+ TAF: missing": "with [no weather forecast available]",
    r"\w+ radar: missing": "with [no radar image available]",
    r"\w+ radar: newest image: missing": "with [the newest radar image missing]",
    r"\w+ radar: share of the crop at 40\+ dBZ: 0\.00 %":
        "with [no strong radar echo around the airport]",
    r"\w+ radar: share of the crop at 40\+ dBZ: ([\d.]+ %)":
        "with [strong radar echoes over {0} of the area around the airport]",
    r"\w+ radar: share of the crop at 20\+ dBZ: 0\.00 %": "with [no radar echo around the airport]",
    r"\w+ radar: share of the crop at 20\+ dBZ: ([\d.]+ %)":
        "with [radar echoes over {0} of the area around the airport]",
    r"\w+ radar: strongest echo near the airport: none": "with [no radar echo near the airport]",
}
# The phrases of data that was not there: the model reacts to its absence, not to the weather
NO_DATA = re.compile("available|image missing|not reported")

LOCKED = re.compile(r"\[(.+?)\]")
WORD = re.compile(r"[^\W\d_]+(?:'[a-z]+)?")
LEAD = re.compile(r"(?:it is|it leaves|with) ")
# The words allowed between two locked parts of one fact, next to those of this fact
BETWEEN = frozenset(WORD.findall("which that has had already it also and was is just after its"))
# Words that link a reason to the one before it: they go the same way, or not
SAME_WAY = re.compile(r"\b(?:also|likewise|similarly|as well)\b", re.IGNORECASE)
OTHER_WAY = re.compile(r"\b(?:but|however|although|though|whereas|conversely|contrast|despite|"
                       r"nevertheless|the other hand)\b", re.IGNORECASE)
# The words allowed anywhere: no number, comparison ("over", "after"), negation, promise ("will"),
# cause, flight or aircraft. No "so" or "too" either: "and so is its aircraft" is another fact.
ORDINARY = frozenset(WORD.findall("""
    a an the this that these those there it its is are was were be been being has have had
    of to for from in on at by with and but which while where whereas both also then yet
    although though however moreover furthermore additionally addition likewise similarly
    conversely contrast despite nevertheless meanwhile finally already still
    because due since as reason reasons factor chance risk"""))
# Allowed together only: "another flight" would be a flight that is not in the sheet
TOGETHER = re.compile(r"\b(?:the other hand|the same time|as well|(?:an|the )?other (?=reason\b))",
                      re.IGNORECASE)


# ---- the fact sheet ------------------------------------------------------------------------------

def early_or_late(minutes: float) -> str:
    """Signed minutes in words: -33 -> '33 min early', 54 -> '54 min late', 0 -> 'on time'."""
    whole = round(minutes)
    return f"{abs(whole)} min {'early' if whole < 0 else 'late'}" if whole else "on time"


def plain_words(label: str, value: str, airports: dict[str, str]) -> str | None:
    """A fact of reasons.py as a phrase of the sheet, or None when it is left out."""
    label = re.sub(r"^\w+ METAR: (.+?)( now)?$", r"\1 reported", label)
    label = re.sub(r"^\w+ TAF: (.+ forecast at \w+)$", r"\1 time", label)
    for pattern, phrase in PHRASES.items():
        if found := re.fullmatch(pattern, f"{label}: {value}"):
            words = phrase.format(*[group or "" for group in found.groups()], **airports)
            words = re.sub(r"(?<![\d.,])0 (departures|arrivals)", r"no \1", words)
            return re.sub(r"(?<![\d.,])1 (mile|knot|departure|arrival)s", r"1 \1", words)
    return None


def plain_facts(facts: dict[str, str], airports: dict[str, str]) -> list[str]:
    """The facts of one reason as phrases of the sheet, strongest first."""
    facts = {label: re.sub(r"([+-]\d+) min", lambda signed: early_or_late(int(signed[1])), value)
             for label, value in facts.items()}
    largest = "largest delay known on the chain"
    if f" {facts.get(largest)}" in facts.get("previous leg of the aircraft", ""):
        del facts[largest]                          # it is the delay of the previous flight again
    phrases = [plain_words(label, value, airports) for label, value in facts.items()]
    return [phrase for phrase in phrases if phrase]


def fact_sheet(flight_key: str, why: list[dict], next_flight: bool = True) -> dict[str, dict]:
    """{"reason 1": {what, effect, facts}, "reason 2": {link, what, effect, facts}, ...}: the
    strongest reason comes first. When they go both ways, the strongest of the other side is always
    told, and comes last. There is room for two reasons next to the next flight, for three without
    it. `why` = reasons.strongest_first(...)."""
    flight = demo_data.parse_flight_key(flight_key)
    airports = {"origin": flight["origin"], "destination": flight["dest"]}
    strong, said = [], set()
    for reason in why[:MAX_REASONS]:
        if abs(reason["contribution"]) < MIN_REASON_WEIGHT * abs(why[0]["contribution"]):
            break
        facts = plain_facts(reason["facts"], airports)
        told = [fact for fact in facts if fact not in said][:MAX_FACTS]
        if facts and not told:
            continue
        # A previous flight that does not connect, or is not known, moves two groups, sometimes in
        # opposite directions: told once. A storm at both airports is told for each.
        said.update(fact for fact in told if "previous flight" in fact)
        what = NAMES[reason["group"]].format(**airports)
        if told and all(NO_DATA.search(fact) for fact in told):
            what = what.replace("weather at", "missing weather data for")
        strong.append({"what": what, "effect": f"[{reason['effect']}] the chance", "facts": told})

    def as_the_first(reason: dict) -> bool:
        return raises(reason) == raises(strong[0])

    room = MAX_SENTENCES - (3 if next_flight else 2)            # next to the strongest reason
    others = sorted(strong[1:], key=as_the_first)[:room]        # the other side is chosen first ...
    chosen = strong[:1] + sorted(others, key=as_the_first, reverse=True)         # ... and told last
    sheet = {}
    for number, reason in enumerate(chosen, start=1):
        if number > 1:                     # the first one is "the main reason, which raises ..."
            same_way = raises(reason) == raises(chosen[number - 2])
            reason = {"link": "also" if same_way else "on the other hand", **reason}
            if reason["what"].startswith(PLURAL):
                reason["effect"] = reason["effect"].replace("s]", "]")
        sheet[f"reason {number}"] = reason
    return sheet


def raises(reason: dict) -> bool:
    """The direction of a reason of the sheet."""
    return "raise" in reason["effect"]


# ---- our own sentences ---------------------------------------------------------------------------

def shown_chance(chance: float) -> float:
    """The chance as the answer and the text show it: never 0 or 1, which would read as certain."""
    return min(max(round(float(chance), 4), 0.0001), 0.9999)


def first_sentence(flight_key: str, chance: float, risk: str, delay_min: float) -> str:
    """The prediction. `chance` goes from 0 to 1, `risk` is low / watch / alert."""
    flight = demo_data.parse_flight_key(flight_key)
    name = f"{flight['airline']} {flight['number']}".strip()
    percent = demo_data.chance_text(shown_chance(chance))
    percent = percent.replace("> ", "over ").replace("< ", "under ")
    article = "an" if re.match("8|11 |18 |over|under", percent) else "a"
    minutes = early_or_late(delay_min)
    typical = (f"delay of {minutes.removesuffix(' late')}" if minutes.endswith("late")
               else f"departure {minutes}")
    # the delay is a median: a small one next to an alert must not read as a contradiction
    link = "even with" if risk == "alert" and round(delay_min) < LATE_MIN else "with"
    return (f"Seen {HOURS_BEFORE} hours before departure, {name} from {flight['origin']} to "
            f"{flight['dest']} has {article} {percent} chance of leaving {LATE_MIN} or more "
            f"minutes late, {link} a typical {typical}.")


def last_sentence(flight_key: str, next_delay_min: float) -> str:
    """The aircraft's next flight. The model does not know whether there is one: "If ..."."""
    airport, minutes = demo_data.parse_flight_key(flight_key)["dest"], early_or_late(next_delay_min)
    about = "" if minutes == "on time" else "about "
    return (f"If its aircraft leaves {airport} again within {CHAIN_BREAK_HOURS} hours, that next "
            f"flight is expected to leave {about}{minutes}.")


def listed(facts: list[str]) -> str:
    """The facts of a reason after its name: ": it leaves [on a Monday], and [in May]" or
    ", with [...], and [...]". The same first words are said once."""
    if not facts:
        return ""
    lead = LEAD.match(facts[0])
    others = [fact.removeprefix(lead[0]) if lead else fact for fact in facts[1:]]
    return (", " if facts[0].startswith("with ") else ": ") + ", and ".join([facts[0], *others])


def template(sheet: dict[str, dict], risk: str) -> dict[str, str]:
    """{reason: its sentence}, written by our code."""
    out = {}
    for name, reason in sheet.items():
        what, effect, facts = reason["what"], reason["effect"], listed(reason["facts"])
        if link := reason.get("link"):
            text = (f"{what} also {effect}{facts}" if link == "also"
                    else f"but {what} {effect}{facts}")
        elif raises(reason) == IMPLIED.get(risk):
            text = f"the main reason is {what}{facts}"
        else:
            text = f"the main reason, {what}, {effect}{facts}"
        text = LOCKED.sub(r"\1", text)
        out[name] = f"{text[0].upper()}{text[1:]}."
    return out


# ---- the check -----------------------------------------------------------------------------------

def finder(fact: str) -> re.Pattern:
    """Finds a fact: its locked parts in their order, and between them 3 words at most, of this fact
    or of BETWEEN. "Its previous flight, and this flight left 4 min early" is another fact."""
    words = "|".join(BETWEEN.union(WORD.findall(LOCKED.sub(" ", fact))))
    # no sign can be both in a word and between two words: the search cannot explode
    between = rf"[^\w']*(?:(?:{words})\b[^\w']*){{0,3}}"
    parts = [rf"(?<!\w){re.escape(part)}(?:'s)?(?!\w)" for part in LOCKED.findall(fact)]
    return re.compile(between.join(parts), re.IGNORECASE)


def wrong_in(text: str, reason: dict, risk: str) -> str | None:
    """What is wrong in the sentence about one reason of the sheet, or None."""
    if len(text) > MAX_LENGTH:                       # first of all: no text may take long to read
        return f"it has more than {MAX_LENGTH} characters"
    rest, told, main = text, [], "link" not in reason
    for fact in [reason["what"], reason["effect"], *reason["facts"]]:
        if found := finder(fact).search(rest):
            rest = f"{rest[:found.start()]} {rest[found.end():]}"
            told.append(fact)
    rest = TOGETHER.sub(" ", rest)
    # "on time" is a value too: 0 minutes
    if number := re.search(r"\d[\d.,:]*|\bon time\b", rest, flags=re.IGNORECASE):
        return f"'{number[0]}' is not used as in the sheet"
    if text.lower().count("flight") > " ".join(told).count("flight"):
        return "it speaks of another flight"
    # an airport or an airline is written in capitals: "AS" is not the word "as"
    words = [word if len(word) > 1 and word.isupper() else word.lower()
             for word in WORD.findall(rest)]
    allowed = ORDINARY.union(WORD.findall(LOCKED.sub(" ", " ".join(told))),
                             ["main"] * main)
    if strange := next((word for word in words if word not in allowed), None):
        return f"'{strange}' is not used as in the sheet"
    implied = main and raises(reason) == IMPLIED.get(risk)
    for needed in [reason["what"], *[reason["effect"]] * (not implied)]:
        if needed not in told:
            return f"it does not say '{LOCKED.search(needed)[1]}'"
    if reason["facts"] and not set(reason["facts"]).intersection(told):       # one may be left out
        return "it tells no fact"
    if main:
        if "main reason" not in rest.lower():
            return "it does not say that this is the main reason"
    elif link := (OTHER_WAY if reason["link"] == "also" else SAME_WAY).search(text):
        return f"'{link[0]}' is a wrong link with the reason before"
    if not re.fullmatch(r"[A-Za-z\s,;:()']+\.", rest):
        return "it is not one sentence in plain signs"
    return None


def problem(sentences: dict[str, str], sheet: dict[str, dict], risk: str) -> str | None:
    """Why these sentences must not be shown, or None when they say nothing but the sheet."""
    if list(sentences) != list(sheet):
        return "it does not have one sentence for each reason"
    for name, text in sentences.items():
        if wrong := wrong_in(text, sheet[name], risk):
            return f"{name}: {wrong}"
    return None
