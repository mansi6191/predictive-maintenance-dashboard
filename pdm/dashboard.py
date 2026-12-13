"""Live dashboard (Streamlit): fleet risk, per-machine sensors, failure probability, alerts.

    API_URL=http://localhost:8000 streamlit run pdm/dashboard.py
"""
from __future__ import annotations

import os

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from pdm.config import SENSORS, UNITS, WATCH_THRESHOLD

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
SERIES = "#257de0"          # categorical slot 1 (one series per chart, so no legend is needed)
INK_MUTED = "#888888"
GRID = "rgba(128,128,128,0.18)"
STATUS_LABEL = {"alert": "🔴 ALERT", "watch": "🟡 WATCH", "ok": "🟢 OK"}   # icon + text, never colour alone

st.set_page_config(page_title="Predictive Maintenance", page_icon="🛠️", layout="wide")


def api_get(path: str, **params):
    resp = requests.get(f"{API_URL}{path}", params=params, timeout=5)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=60)
def model_info() -> dict:
    return api_get("/model")


def line_chart(df: pd.DataFrame, y: str, y_title: str, y_range=None, threshold: float | None = None, height=200):
    fig = go.Figure(go.Scatter(x=df["timestamp"], y=df[y], mode="lines", line=dict(color=SERIES, width=2),
                               connectgaps=False, hovertemplate="%{x|%d %b %H:%M}<br>%{y:.2f}<extra></extra>"))
    if threshold is not None:
        fig.add_hline(y=threshold, line=dict(color=INK_MUTED, width=1.5, dash="dash"),
                      annotation_text=f"alert threshold {threshold:.0%}", annotation_position="top left",
                      annotation_font=dict(color=INK_MUTED, size=11))
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8), showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", hovermode="x unified")
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=INK_MUTED, size=11))
    fig.update_yaxes(title=dict(text=y_title, font=dict(color=INK_MUTED, size=11)), range=y_range,
                     gridcolor=GRID, zeroline=False, tickfont=dict(color=INK_MUTED, size=11))
    return fig


def fleet_table(machines: list[dict]) -> pd.DataFrame:
    rows = []
    for m in machines:
        notes = []
        if m["missing_sensors"]:
            notes.append("missing: " + ", ".join(m["missing_sensors"]))
        if m["invalid_values"]:
            notes.append(f"{m['invalid_values']} out-of-range value(s) dropped")
        if m["drifting"]:
            notes.append("shift vs baseline: " + ", ".join(m["drifting"]))
        rows.append({
            "Machine": m["machine_id"],
            "Status": STATUS_LABEL[m["status"]],
            "Failure probability (24 h)": m["probability"],
            "Machine time": pd.to_datetime(m["timestamp"]).strftime("%d %b %H:%M"),
            "Data quality": "; ".join(notes) or "ok",
        })
    return pd.DataFrame(rows)


@st.fragment(run_every="2s")
def live_view(points: int) -> None:
    try:
        machines, alerts, info = api_get("/machines"), api_get("/alerts", limit=30), model_info()
    except requests.RequestException as exc:
        st.error(f"Cannot reach the API at {API_URL}: {exc}")
        return
    if not machines:
        st.info("Waiting for sensor data… start the simulator (`python -m pdm.stream`).")
        return

    threshold = info["alert_threshold"]
    at_risk = [m for m in machines if m["status"] == "alert"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Machines monitored", len(machines))
    c2.metric("Active alerts", len(at_risk))
    c3.metric("Highest failure risk", f"{max(m['probability'] for m in machines):.0%}")
    c4.metric("Alert threshold", f"{threshold:.0%}", help=f"Fires after {info['alert_consecutive']} consecutive readings above it.")

    st.subheader("Fleet")
    st.dataframe(
        fleet_table(machines), hide_index=True, width="stretch",
        column_config={"Failure probability (24 h)": st.column_config.ProgressColumn(
            min_value=0.0, max_value=1.0, format="percent")},
    )

    machine_id = st.selectbox("Machine detail", [m["machine_id"] for m in machines],
                              index=next((i for i, m in enumerate(machines) if m["status"] == "alert"), 0),
                              key="machine")
    current = next(m for m in machines if m["machine_id"] == machine_id)
    hist = pd.DataFrame(api_get(f"/machines/{machine_id}/history", limit=points))
    hist["timestamp"] = pd.to_datetime(hist["timestamp"])
    hist = pd.concat([hist.drop(columns="readings"), pd.json_normalize(hist["readings"])], axis=1)

    st.markdown(f"**{machine_id} — failure probability** · {STATUS_LABEL[current['status']]}")
    st.plotly_chart(line_chart(hist, "probability", "P(failure ≤ 24 h)", [0, 1], threshold), width="stretch")

    st.markdown("**Live sensors**")
    cols = st.columns(3)
    for i, sensor in enumerate(SENSORS):
        with cols[i % 3]:
            value = current["readings"][sensor]
            shift = current["drift_z"].get(sensor)
            st.caption(f"{sensor.replace('_', ' ')} · "
                       + ("**missing**" if value is None else f"**{value:g} {UNITS[sensor]}**")
                       + (f" · shift {shift:+.1f}σ" if shift is not None else ""))
            st.plotly_chart(line_chart(hist, sensor, UNITS[sensor], height=150), width="stretch", key=f"s-{sensor}")

    st.subheader("Recent alerts")
    if alerts:
        table = pd.DataFrame(alerts)[["timestamp", "machine_id", "status", "probability", "message"]]
        table["timestamp"] = pd.to_datetime(table["timestamp"], format="ISO8601").dt.strftime("%d %b %H:%M")
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={"probability": st.column_config.NumberColumn(format="percent")})
    else:
        st.caption("No alerts yet.")


st.title("🛠️ Predictive Maintenance")
st.caption(f"Live failure risk per machine, refreshed every 2 s · watch band starts at {WATCH_THRESHOLD:.0%} · "
           "machine time is simulated (1 tick = 5 min).")
with st.sidebar:
    st.header("View")
    points = st.slider("History points per chart", 60, 1000, 300, step=20,
                       help="Each point is one 5-minute reading of machine time.")
    st.caption(f"API: {API_URL}")
live_view(points)
