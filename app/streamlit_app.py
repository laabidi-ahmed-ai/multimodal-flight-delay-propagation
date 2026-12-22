"""AeroGuard replay demo: pick a real test-month flight and compare what the frozen models predicted
2 hours before departure with what really happened.

Launch from the repo root:  .venv\\Scripts\\python.exe -m streamlit run app/streamlit_app.py

This file only lays out the page. Every number comes from saved results through
src/models/demo_data.py: nothing is trained, scored or written.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))        # so that "import src..." finds the project code

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.ingest.utils import load_config  # noqa: E402
from src.models import demo_data  # noqa: E402

st.set_page_config(page_title="AeroGuard replay", layout="wide")


# ---- cached data ---------------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def config() -> dict:
    return load_config()


@st.cache_resource(show_spinner="Loading the saved test predictions (about a minute, once)...")
def frame() -> pd.DataFrame:
    # cache_resource: the 1.18 M-row frame is kept once in memory, never copied on a rerun
    return demo_data.load_frame(config())


@st.cache_resource(show_spinner=False)
def thresholds() -> dict:
    return demo_data.production_thresholds(config())


@st.cache_data(show_spinner=False, max_entries=200)
def weather(flight_key: str) -> list[dict]:
    return demo_data.weather_texts(config(), flight_key)


@st.cache_data(show_spinner=False, max_entries=200)
def radar(crop_key, status) -> dict:
    return demo_data.radar_image(config(), crop_key, status)


def minutes(value, sign: bool = True) -> str:
    if value is None or pd.isna(value):
        return "–"
    return f"{value:+,.0f} min" if sign else f"{value:,.0f} min"


# ---- header ------------------------------------------------------------------------------------

st.title("AeroGuard: flight delay replay")
st.write("Pick a real flight from one of the 10 hubs and see what the model predicted 2 hours "
         "before departure, next to what really happened.")
st.info(demo_data.REPLAY_NOTE)

cfg = config()
f = frame()
th = thresholds()

# ---- sidebar: hub, date, flight ----------------------------------------------------------------

with st.sidebar:
    st.header("Choose a flight")
    hub = st.selectbox("Departure hub", cfg["hubs"])
    only_storm = st.checkbox("Only storm days at this hub (storm day: for browsing only, "
                             "not a model input)",
                             help="A thunderstorm was reported at the hub at some time that "
                                  "day, possibly after T_pred: the models never see this flag.")
    if only_storm:
        dates = demo_data.storm_days(f, hub)
        if not dates:
            st.warning(f"No storm day at {hub} in the test months.")
            st.stop()
        date = st.selectbox("Date (storm days)", dates, format_func=lambda d: f"{d:%a %d %b %Y}")
    else:
        all_dates = sorted(f["id_date"].unique())
        date = st.date_input("Date (test months)", value=all_dates[0], min_value=all_dates[0],
                             max_value=all_dates[-1])
    day = demo_data.day_flights(f, date, hub)
    if day.empty:
        st.warning(f"No scored flight from {hub} on {date}.")
        st.stop()
    colours = demo_data.risk_colours(day["late_average"], th)
    labels = {k: f"{t}  {demo_data.flight_label(k)}  {demo_data.RISK_ICON[c]} "
                 f"{demo_data.chance_text(p)}"
              for k, t, c, p in zip(day["id_flight_key"], day["local_time"], colours,
                                    day["late_average"], strict=True)}
    flight_key = st.selectbox(f"Flight ({len(day)} that day, by local departure time)",
                              list(labels), format_func=labels.get)
    st.markdown("**Colours** (production model, thresholds frozen on validation)")
    for line in demo_data.legend_text(th):
        st.caption(line)

# ---- the day -----------------------------------------------------------------------------------

summary = demo_data.day_summary(day)
st.subheader(f"{hub} on {date:%A %d %B %Y}")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Flights", f"{summary['flights']:,}")
c2.metric("Late 15+ min", f"{summary['late_share']:.0%}")
c3.metric("Error: production", f"{summary['mae_average']:.1f} min",
          help="Average absolute error in minutes over the day's flights "
               "(production = average of XGBoost and the fusion)")
c4.metric("Error: XGBoost", f"{summary['mae_xgboost']:.1f} min",
          help="Average absolute error in minutes over the day's flights (XGBoost alone)")
with st.expander("All flights of the day", expanded=False):
    st.dataframe(demo_data.day_table(day, th), hide_index=True, width="stretch",
                 column_config={"chance of 15+ min":
                                   st.column_config.NumberColumn(format="%.1f %%"),
                                "predicted minutes (median)":
                                    st.column_config.NumberColumn(format="%d")})

# ---- the flight --------------------------------------------------------------------------------

row = demo_data.flight_row(f, flight_key)
colour = demo_data.risk_colour(row["late_average"], th)
alert = row["late_average"] >= th["best_f1"]
st.divider()
st.header(f"{demo_data.flight_label(flight_key)} · {row['local_time']} local")
st.caption(f"Scheduled departure {row['id_sched_dep_utc']:%Y-%m-%d %H:%M} UTC · prediction "
           f"moment T_pred {row['id_t_pred']:%H:%M} UTC (2 hours before) · aircraft "
           f"{row['id_tail']}")

pred, real = st.columns(2)
with pred:
    st.markdown("#### Predicted at T_pred (production model)")
    st.markdown(f"**Chance of a 15+ min delay:** {demo_data.RISK_ICON[colour]} "
                f"**{demo_data.chance_text(row['late_average'])}** "
                f"({demo_data.RISK_WORD[colour]})")
    st.markdown(f"**Alert:** {'yes' if alert else 'no'} (alert from "
                f"{th['best_f1']:.0%})")
    st.markdown(f"**Typical expected delay (median):** {minutes(row['pred_average'])}")
    st.caption("The minutes model predicts the median delay, so it stays near 0 for most "
               "flights; the chance above is what flags a risky flight.")
with real:
    st.markdown("#### What really happened")
    late = row["y_dep_del15"] == 1
    st.markdown(f"**Late by 15+ min:** {'yes' if late else 'no'}")
    st.markdown(f"**Departure delay:** {minutes(row['y_dep_delay'])}")
    hit = "correct" if alert == late else ("missed delay" if late else "false alarm")
    st.markdown(f"**Alert outcome:** {hit}")

st.markdown("#### The aircraft's next flight (as flown)")
st.write(demo_data.next_flight_text(row["aux_next_flight_key"]))
n1, n2 = st.columns(2)
if row["next_label_ok"] and pd.notna(row["next_average"]):
    n1.markdown(f"**Predicted next-flight delay:** {minutes(row['next_average'])}")
    n2.markdown(f"**Real next-flight delay:** {minutes(row['y_next_dep_delay'])}")
else:
    issue = row["aux_next_label_issue"]
    why = str(issue).replace("_", " ") if pd.notna(issue) else "no valid link to a next flight"
    n1.markdown("**Predicted next-flight delay:** not scored")
    n2.caption(f"The next flight is predicted and checked only when the aircraft's link to it "
               f"is valid; here: {why}.")

st.markdown(f"**The three models for this flight** (delay median / chance of 15+ min): "
            f"{demo_data.three_models_text(row)}")

# ---- what the model knew -----------------------------------------------------------------------

st.divider()
st.subheader("What the model knew at T_pred")
st.caption("Only information available 2 hours before departure.")
known = pd.DataFrame(demo_data.known_inputs(row), columns=["input", "value at T_pred"])
st.dataframe(known, hide_index=True, width="stretch")

texts = weather(flight_key)
for side, column in zip(("origin", "destination"), st.columns(2), strict=True):
    airport = row["id_origin"] if side == "origin" else str(row["id_dest"])
    with column:
        st.markdown(f"**{side.capitalize()} weather ({airport})**")
        for item in (t for t in texts if t["side"] == side):
            if item["decoded"] is None:
                st.markdown(f"*{item['kind']}:* none usable at T_pred")
                continue
            st.markdown(f"*{item['kind']}:* {item['decoded']}")
        with st.expander("Raw coded text"):
            for item in (t for t in texts if t["side"] == side):
                st.code(f"{item['kind']}: {item['raw'] or 'none'}", language=None)

st.markdown("**Radar at T_pred** (newest hourly frame the model could use)")
for side, column in zip(("o", "d"), st.columns(2), strict=True):
    airport = row["id_origin"] if side == "o" else str(row["id_dest"])
    image = radar(row[f"id_{side}_crop_key_lag0"], row[f"aux_{side}_radar_status_lag0"])
    with column:
        name = "Origin" if side == "o" else "Destination"
        if image["rgb"] is None:
            reason = image["reason"]
            st.warning(f"{name} ({airport}): no radar image. {reason[0].upper()}{reason[1:]}.")
        else:
            st.image(image["rgb"], width=340,
                     caption=f"{name} {airport}, {image['hour']:%Y-%m-%d %H:%M} UTC, about "
                             "213 km north–south, airport at the cross")
swatches = " ".join(
    f"<span style='display:inline-block;width:12px;height:12px;background:{c};"
    f"border:1px solid #c2c2c2;margin:0 4px -2px 10px'></span>{label}"
    for c, label in demo_data.dbz_legend())
st.markdown(f"<div style='font-size:0.8em;color:#666666'>{swatches}</div>",
            unsafe_allow_html=True)

# ---- after the flight --------------------------------------------------------------------------

with st.expander("What BTS recorded after the flight (analysis only, never a model input)"):
    st.caption("Known only after the flight: shown to explain the outcome, never used by any "
               "model.")
    st.dataframe(pd.DataFrame(demo_data.bts_after_flight(row), columns=["record", "value"]),
                 hide_index=True, width="stretch")

st.caption(f"Production model: {th['label']}. Thresholds read from the freeze: "
           f"alert at {th['best_f1']:.3f}, cheapest cost at {th['cheapest_cost']:.3f}. "
           f"{np.count_nonzero(f['id_origin'] == hub):,} test flights from {hub}.")
