"""Baselines, ablations, correlation with survey scores, leave-one-out weight validation."""
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

from .features import FEATURES
from .pcds import PCDSConfig, fit_weights, score, DEFAULT_WEIGHTS


def dev_level(scored, col, last_days=14):
    return scored.groupby("author").apply(lambda g: g.tail(last_days)[col].mean(), include_groups=False)


def spearman(pred: pd.Series, survey: pd.Series):
    c = pred.index.intersection(survey.index)
    r, p = spearmanr(pred[c], survey[c])
    return float(r), float(p)


def baseline_scores(daily):
    """Non-personalised comparison methods (developer-level predictions)."""
    d = daily.copy()
    out = {}
    out["Night-ratio only"] = dev_level(d.rename(columns={"night": "x"}), "x")
    out["Sentiment only"] = dev_level(d.rename(columns={"frustration": "x"}), "x")
    X = (d[FEATURES] - d[FEATURES].min()) / (d[FEATURES].max() - d[FEATURES].min() + 1e-9)
    s = -IsolationForest(n_estimators=100, random_state=0).fit(X).score_samples(X)
    d["x"] = s
    out["IsolationForest only (raw)"] = dev_level(d, "x")
    return out


def run_methods(daily, survey, last_days=14, weights=None):
    base = PCDSConfig(weights=weights or dict(DEFAULT_WEIGHTS))
    res = {}
    for k, v in baseline_scores(daily).items():
        res[k] = spearman(v, survey)
    res["Fixed-weight PCDS, no personal baseline"] = spearman(
        dev_level(score(daily, replace(base, personalize=False)), "R", last_days), survey)
    res["PCDS (full)"] = spearman(dev_level(score(daily, base), "R", last_days), survey)
    return res


def run_ablation(daily, survey, last_days=14, weights=None):
    base = PCDSConfig(weights=weights or dict(DEFAULT_WEIGHTS))
    res = {"Full PCDS": spearman(dev_level(score(daily, base), "R", last_days), survey)}
    for f in FEATURES:
        cfg = replace(base, features=tuple(x for x in FEATURES if x != f))
        res[f"- {f}"] = spearman(dev_level(score(daily, cfg), "R", last_days), survey)
    res["- personal baseline"] = spearman(dev_level(score(daily, replace(base, personalize=False)), "R", last_days), survey)
    res["- Isolation Forest"] = spearman(dev_level(score(daily, replace(base, use_if=False)), "R", last_days), survey)
    res["- EWMA smoothing"] = spearman(dev_level(score(daily, replace(base, use_ewma=False)), "R", last_days), survey)
    return res


def loocv_weights(daily, survey, last_days=14):
    """Honest evaluation of learned weights: fit on N-1 developers, predict the held-out one."""
    cfg0 = PCDSConfig()
    authors = [a for a in survey.index if a in set(daily["author"])]
    preds = {}
    for a in authors:
        tr = [x for x in authors if x != a]
        w = fit_weights(daily[daily["author"].isin(tr)], survey[tr], cfg0)
        sc = score(daily[daily["author"] == a], PCDSConfig(weights=w, use_if=False))
        preds[a] = sc.tail(last_days)["S"].mean()
    return spearman(pd.Series(preds), survey)


def daily_auc(scored, truth, thresh=0.4):
    t = truth.copy(); t["date"] = pd.to_datetime(t["date"])
    m = scored.merge(t, on=["author", "date"])
    y = (m["s_true"] > thresh).astype(int)
    return float(roc_auc_score(y, m["R"])) if 0 < y.sum() < len(y) else float("nan")
