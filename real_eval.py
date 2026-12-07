"""Pre-specified real-data evaluation:  python real_eval.py [SURVEY_DATE]     e.g. python real_eval.py 2026-11-28

Design (decided BEFORE looking at results):
  * use only commits up to the survey date (earlier history = personal baseline)
  * score each volunteer on the 14 calendar days before the survey date (the questionnaire asks about the last 2 weeks)
  * a volunteer is ELIGIBLE only with >= 3 active days in that window
  * Spearman correlation between risk and questionnaire score; bootstrap 95% CI. Everything is printed, nothing hidden.
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from codelens.features import compute_daily
from codelens.pcds import PCDSConfig, score

WINDOW_DAYS, MIN_WIN_DAYS = 14, 3


def corr(x, y):
    r, p = spearmanr(x, y)
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(x), len(x))
        if len(set(np.asarray(y)[i])) > 1 and len(set(np.asarray(x)[i])) > 1:
            bs.append(spearmanr(np.asarray(x)[i], np.asarray(y)[i])[0])
    ci = (np.percentile(bs, 2.5), np.percentile(bs, 97.5)) if len(bs) > 100 else (np.nan, np.nan)
    return r, p, ci


def window_means(sc, col, start, end):
    w = sc[(sc.date >= start) & (sc.date <= end)]
    return w.groupby("author")[col].mean()


def main():
    cutoff = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else pd.Timestamp.today().normalize()
    start = cutoff - pd.Timedelta(days=WINDOW_DAYS - 1)
    commits = pd.read_csv("data/commits_all.csv", parse_dates=["ts"])
    commits = commits[commits.ts < cutoff + pd.Timedelta(days=1)]
    survey = pd.read_csv("survey/survey_scores.csv").set_index("author")["survey"]
    daily = compute_daily(commits)
    full = score(daily, PCDSConfig())
    nobase = score(daily, PCDSConfig(personalize=False))

    win = full[(full.date >= start) & (full.date <= cutoff)]
    tab = pd.DataFrame({"window_days": win.groupby("author").size(), "window_commits": win.groupby("author").n_commits.sum(),
                        "R": win.groupby("author").R.mean(), "night": window_means(full, "night", start, cutoff),
                        "frustration": window_means(full, "frustration", start, cutoff),
                        "R_no_personal": window_means(nobase, "R", start, cutoff)})
    tab = tab.reindex(sorted(set(survey.index))).fillna({"window_days": 0, "window_commits": 0})
    tab["history_days"] = full.groupby("author").size().reindex(tab.index).fillna(0)
    last = full.groupby("author").date.max().reindex(tab.index)
    tab["last_commit"] = last.dt.date
    tab["days_since_last"] = (cutoff - last).dt.days
    tab["survey"] = survey
    tab["eligible"] = tab.window_days >= MIN_WIN_DAYS
    pd.set_option("display.width", 200)
    print(f"\nSurvey date {cutoff.date()}  | window {start.date()} .. {cutoff.date()}  | eligible = >= {MIN_WIN_DAYS} active days in window\n")
    print(tab.round(3).to_string())
    tab.to_csv("results/real_data_table.csv")
    el = tab[tab.eligible].dropna(subset=["R", "survey"])
    n = len(el)
    hist = tab.history_days
    w28 = full[(full.date >= cutoff - pd.Timedelta(days=27)) & (full.date <= cutoff)].groupby("author").size().reindex(tab.index).fillna(0)
    lines = [f"== Data-sparsity summary (survey date {cutoff.date()}) ==",
             f"Volunteers with a questionnaire score:            {len(tab)}",
             f"  with ANY matched commits:                       {int((hist > 0).sum())}",
             f"  with >= 7 active days in total (baseline OK):   {int((hist >= 7).sum())}",
             f"  with >= 1 active day in the 14-day window:      {int((tab.window_days >= 1).sum())}",
             f"  with >= 3 active days in the 14-day window:     {int((tab.window_days >= 3).sum())}  <- ELIGIBLE",
             f"  with >= 3 active days in the last 28 days:      {int((w28 >= 3).sum())}",
             f"Median total active days (those with commits):    {hist[hist > 0].median() if (hist > 0).any() else 0:.0f}"]
    print("\n" + "\n".join(lines))
    open("results/data_sparsity.txt", "w").write("\n".join(lines) + "\n")
    if n < 5:
        print("\nToo few eligible volunteers for ANY correlation (need >= 5, ideally >= 12). Do NOT report a correlation.\n"
              "Report this as a data-sparsity finding and use the case-study framing instead.")
        return
    print(f"\n== Spearman correlation with questionnaire score (n={n}) ==")
    for name, col in [("PCDS (full)", "R"), ("PCDS without personal baseline", "R_no_personal"),
                      ("Night-ratio only", "night"), ("Sentiment only", "frustration")]:
        r, p, ci = corr(el[col].values, el["survey"].values)
        print(f"{name:34s} rho={r:+.3f}  p={p:.3f}  95% bootstrap CI=({ci[0]:+.2f}, {ci[1]:+.2f})")
    if n < 12:
        print("\nn < 12: treat as EXPLORATORY. Do not claim significance or superiority; report the CIs.")


if __name__ == "__main__":
    main()
