import joblib
import numpy as np
import pandas as pd
import streamlit as st

FEATURES = [
    "target",
    "runs_left",
    "balls_left",
    "wickets_left",
    "current_rr",
    "required_rr",
    "momentum",
    "last_5_wickets",
]

st.set_page_config(page_title="IPL Ball-by-Ball Win Predictor", layout="wide")
st.title("IPL Chase Win Probability — Ball by Ball")


@st.cache_resource
def load_model():
    return joblib.load("win_pipeline.pkl")


@st.cache_data
def load_matches():
    return pd.read_csv("test_matches.csv")


def ensure_features(match_df: pd.DataFrame) -> pd.DataFrame:
    d = match_df.reset_index(drop=True).copy()
    if all(col in d.columns for col in FEATURES):
        return d

    d["runs_scored"] = d["total_runs"].cumsum()
    d["balls_bowled"] = d["valid_balls"].cumsum()
    d["wickets_taken"] = d["wickets"].cumsum()
    d["runs_left"] = d["target"] - d["runs_scored"]
    d["balls_left"] = 120 - d["balls_bowled"]
    d["wickets_left"] = 10 - d["wickets_taken"]
    d["current_rr"] = d["runs_scored"] * 6 / d["balls_bowled"].clip(lower=1)
    d["required_rr"] = d["runs_left"] * 6 / d["balls_left"]
    d["runs_last_30"] = d["total_runs"].rolling(30, min_periods=1).sum()
    d["last_5_wickets"] = d["wickets"].rolling(5, min_periods=1).sum()
    window = np.minimum(np.arange(len(d)) + 1, 30)
    d["momentum"] = d["runs_last_30"] * 6 / window - d["current_rr"]
    d = d[d["balls_left"] > 0].reset_index(drop=True)
    return d


model = load_model()
df = load_matches()

match_ids = df["match_id"].unique()
selected_mid = st.selectbox("Select Match ID", options=match_ids)

m = ensure_features(df[df["match_id"] == selected_mid])
m["win_prob_%"] = model.predict_proba(m[FEATURES])[:, 1] * 100

team = m["batting_team"].iloc[0] if "batting_team" in m.columns else "Chasing Team"
target = int(m["target"].iloc[0])
outcome_text = ""
if "won" in m.columns:
    outcome_text = f" | Actual Result: **{'Won' if m['won'].iloc[0] == 1 else 'Lost'}**"

st.caption(f"**{team}** chasing **{target}**{outcome_text}")

import time
import matplotlib.pyplot as plt

show_cols = [
    c for c in ["balls_bowled", "runs_left", "balls_left", "wickets_left", "current_rr", "required_rr", "win_prob_%"]
    if c in m.columns
]

step = st.slider("Ball step", min_value=1, max_value=len(m), value=1)
play = st.button("▶ Play live")
speed = st.slider("Play speed (seconds per ball)", 0.0, 0.3, 0.05)

metrics_slot = st.empty()
graph_slot = st.empty()
table_slot = st.empty()


def draw_graph(upto):
    shown = m.iloc[:upto]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(shown["balls_bowled"], shown["win_prob_%"], color="tab:green", linewidth=2)
    ax.scatter(shown["balls_bowled"].iloc[-1], shown["win_prob_%"].iloc[-1], color="red", zorder=3)
    ax.axhline(50, color="gray", linestyle="--")
    ax.set_xlim(0, m["balls_bowled"].max())
    ax.set_ylim(0, 100)
    ax.set_xlabel("Balls bowled")
    ax.set_ylabel("Win probability (%)")
    return fig


def render(upto):
    current = m.iloc[upto - 1]
    with metrics_slot.container():
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Balls Bowled", int(current["balls_bowled"]))
        c2.metric("Runs Left", int(current["runs_left"]))
        c3.metric("Wickets Left", int(current["wickets_left"]))
        c4.metric("Win Probability", f"{current['win_prob_%']:.1f}%")

    fig = draw_graph(upto)
    graph_slot.pyplot(fig)
    plt.close(fig)

    table_slot.dataframe(m.iloc[:upto][show_cols], use_container_width=True)


if play:
    for i in range(1, len(m) + 1):
        render(i)
        time.sleep(speed)
else:
    render(step)