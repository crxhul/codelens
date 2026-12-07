"""CodeLens dashboard:  streamlit run app.py"""
import numpy as np
import pandas as pd
import streamlit as st

from codelens.features import annotate_commits, compute_daily
from codelens.pcds import PCDSConfig, score, explain_row, risk_level, DESCRIPTIONS

st.set_page_config(page_title="CodeLens", page_icon="🔍", layout="wide")
st.title("🔍 CodeLens: explainable burnout-risk lens for student developers")
st.caption("A well-being indicator, **not a medical diagnosis**. It uses only commit metadata (time, size, message tone) "
           "from consenting volunteers, with anonymised IDs. No social media is accessed.")


@st.cache_data(show_spinner="Scoring…")
def run(df: pd.DataFrame):
    daily = compute_daily(annotate_commits(df))
    return score(daily, PCDSConfig())


src = st.sidebar.radio("Data source", ["Sample (synthetic)", "Pilot data (local file)", "Upload commits CSV"])
if src == "Upload commits CSV":
    up = st.sidebar.file_uploader("commits.csv (author, ts, message, files, insertions, deletions)", type="csv")
    if up is None:
        st.info("Upload a CSV produced by `python -m codelens.cli extract …`"); st.stop()
    raw = pd.read_csv(up, sep=None, engine="python")
elif src == "Pilot data (local file)":
    import os
    if not os.path.exists("data/commits_all.csv"):
        st.error("data/commits_all.csv not found. Run `python collect.py` first."); st.stop()
    raw = pd.read_csv("data/commits_all.csv")
    st.sidebar.caption("Real pilot volunteers (anonymised IDs V01, V02, ...). Only V09 has enough history for a meaningful chart.")
else:
    raw = pd.read_csv("data/sample_commits.csv")
    st.sidebar.caption("Simulated developers (dev_000, ...), NOT real people.")

if not {"author", "ts"}.issubset(raw.columns):
    st.error("This is not a commits file. Upload **data/commits_all.csv** (it must have the columns 'author' and 'ts'). "
             "Columns found in your file: " + ", ".join(map(str, list(raw.columns)[:12])))
    st.stop()

sc = run(raw)
dev = st.sidebar.selectbox("Developer", sorted(sc["author"].unique()))
g = sc[sc["author"] == dev].reset_index(drop=True)
latest = g.iloc[-1]
last7 = g.tail(7)["R"].mean()

c1, c2, c3 = st.columns(3)
c1.metric("Latest daily risk", f"{latest['R']:.2f}", risk_level(latest["R"]))
c2.metric("Weekly risk (last 7 active days)", f"{last7:.2f}", risk_level(last7))
c3.metric("Active days analysed", len(g))
if risk_level(last7) == "High":
    st.warning("Sustained high strain pattern. Consider a check-in with a mentor/counsellor. "
               "If you feel overwhelmed, please talk to someone you trust or a campus counselling service.")

st.subheader("Risk over time")
chart = g.set_index("date")[["R", "S", "A"]].rename(columns={"R": "Final risk R", "S": "Smoothed behaviour score S", "A": "Anomaly score A"})
st.line_chart(chart)
st.caption("Lines connect active days only: long straight segments span periods with no commits.")

st.subheader("Why? Top reasons for the selected day")
dates = list(g["date"].dt.date)
day = dates[-1] if len(dates) == 1 else st.select_slider("Day", options=dates, value=dates[-1])
row = g[g["date"].dt.date == day].iloc[0]
cfg = PCDSConfig()
reasons = explain_row(row, cfg, top_k=3)
if reasons:
    for r in reasons:
        st.markdown(f"**{r['reason']}**  \n_Contribution to risk (logit units): {r['contribution']:+.2f}_  \n💡 {r['suggestion']}")
else:
    st.success("No feature is above this developer's own usual pattern on this day.")

contrib = pd.Series({DESCRIPTIONS[f][0]: row["contrib_" + f] for f in cfg.features}).sort_values()
st.bar_chart(contrib)
st.caption("Bars are exact Shapley values of the additive burnout logit (positive = raises risk vs. a typical day).")
