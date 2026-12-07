"""PCDS: Personalised Circadian Deviation Score.

  z_{i,t} = clip( (x_{i,t} - med_i) / max(1.4826*MAD_i, floor_i), -zc, zc )   (own rolling past baseline)
  g_t     = b + sum_i w_i z_{i,t}                B_t = sigmoid(g_t)
  S_t     = lam*B_t + (1-lam)*S_{t-1}            (EWMA over the developer's active days)
  A_t     = rescaled Isolation-Forest anomaly score on clip(z,0,zc)/zc   (upward deviations only)
  R_t     = alpha*S_t + (1-alpha)*A_t            in [0,1]

Explanation: contribution_i = w_i (z_i - E[z_i]) is the EXACT Shapley value of feature i for the
additive logit g (see THEOREMS.md, Theorem 3).
"""
from dataclasses import dataclass, field, replace
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge

from .features import FEATURES

DEFAULT_WEIGHTS = dict(night=0.50, session=0.35, streak=0.30, rework=0.30, low_effort=0.25, frustration=0.50)
SCALE_FLOOR = dict(night=0.10, session=1.0, streak=1.0, rework=0.10, low_effort=0.10, frustration=0.10)

DESCRIPTIONS = {
    "night": ("Late-night work", "Reduce after-midnight sessions; set a hard stop time and protect 7-8h sleep."),
    "session": ("Long unbroken coding sessions", "Use 50/10 work-break blocks; stand up, hydrate, step away from the screen."),
    "streak": ("Many days in a row without rest", "Schedule at least one fully offline rest day per week."),
    "rework": ("Frequent rewrites / fix-revert cycles", "Pause and re-plan the task; pair with a mentor or peer for a fresh view."),
    "low_effort": ("Low-effort commit messages", "A sign of fatigue: take a short break, then batch work into meaningful commits."),
    "frustration": ("Frustrated tone in commit messages", "Talk to a mentor or friend about the blocker; frustration shared is frustration halved."),
}


@dataclass
class PCDSConfig:
    features: tuple = tuple(FEATURES)
    weights: dict = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    bias: float = -1.0
    zclip: float = 4.0
    window: int = 28          # rolling baseline window (active days)
    min_history: int = 7      # below this, fall back to population baseline (cold start)
    lam: float = 0.3
    alpha: float = 0.7
    personalize: bool = True
    use_ewma: bool = True
    use_if: bool = True
    if_min_rows: int = 20
    n_estimators: int = 100
    seed: int = 42
    s_lo: float = 0.40        # IF score rescaling: A = clip((s - s_lo)/(s_hi - s_lo), 0, 1)
    s_hi: float = 0.80


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _mad(x):
    med = np.median(x)
    return med, np.median(np.abs(x - med))


def compute_z(daily: pd.DataFrame, cfg: PCDSConfig):
    """Robust z-scores against each developer's OWN causal rolling baseline (population on cold start)."""
    out = daily.sort_values(["author", "date"]).reset_index(drop=True).copy()
    feats = list(cfg.features)
    pop = {f: _mad(out[f].values) for f in feats}
    Z = np.zeros((len(out), len(feats)))
    BASE = np.zeros_like(Z)
    for _, idx in out.groupby("author").indices.items():
        for j, f in enumerate(feats):
            x = out[f].values[idx]
            for i in range(len(x)):
                if cfg.personalize and i >= cfg.min_history:
                    med, mad = _mad(x[max(0, i - cfg.window):i])
                else:
                    med, mad = pop[f]
                scale = max(1.4826 * mad, SCALE_FLOOR[f])
                Z[idx[i], j] = np.clip((x[i] - med) / scale, -cfg.zclip, cfg.zclip)
                BASE[idx[i], j] = med
    for j, f in enumerate(feats):
        out["z_" + f] = Z[:, j]
        out["base_" + f] = BASE[:, j]
    return out


def _if_scores(out: pd.DataFrame, cfg: PCDSConfig):
    feats = list(cfg.features)
    X = np.clip(out[["z_" + f for f in feats]].values, 0, cfg.zclip) / cfg.zclip
    A = np.zeros(len(out))
    pop_model = IsolationForest(n_estimators=cfg.n_estimators, random_state=cfg.seed).fit(X)
    for _, idx in out.groupby("author").indices.items():
        model = IsolationForest(n_estimators=cfg.n_estimators, random_state=cfg.seed).fit(X[idx]) \
            if len(idx) >= cfg.if_min_rows else pop_model
        s = -model.score_samples(X[idx])           # in (0,1): higher = more anomalous
        A[idx] = np.clip((s - cfg.s_lo) / (cfg.s_hi - cfg.s_lo), 0, 1)
    return A


def score(daily: pd.DataFrame, cfg: PCDSConfig = None) -> pd.DataFrame:
    cfg = cfg or PCDSConfig()
    feats = list(cfg.features)
    out = compute_z(daily, cfg)
    w = np.array([cfg.weights.get(f, 0.0) for f in feats])
    Zc = out[["z_" + f for f in feats]].values
    out["logit"] = cfg.bias + Zc @ w
    out["B"] = sigmoid(out["logit"])
    ref = Zc.mean(axis=0)                              # E[z_i] over the reference population
    for j, f in enumerate(feats):
        out["contrib_" + f] = w[j] * (Zc[:, j] - ref[j])
    out.attrs["ref_z"] = dict(zip(feats, ref))
    out.attrs["cfg"] = cfg

    S = np.zeros(len(out))
    for _, idx in out.groupby("author").indices.items():
        b = out["B"].values[idx]
        if cfg.use_ewma:
            s = np.zeros_like(b); s[0] = b[0]
            for t in range(1, len(b)):
                s[t] = cfg.lam * b[t] + (1 - cfg.lam) * s[t - 1]
        else:
            s = b
        S[idx] = s
    out["S"] = S
    out["A"] = _if_scores(out, cfg) if cfg.use_if else 0.0
    out["R"] = cfg.alpha * out["S"] + (1 - cfg.alpha) * out["A"] if cfg.use_if else out["S"]
    return out


# ---------------------------------------------------------------- explanation
def explain_row(row: pd.Series, cfg: PCDSConfig, top_k: int = 3):
    """Top positive drivers of risk with plain-language reasons + wellness tip."""
    items = []
    for f in cfg.features:
        c = row["contrib_" + f]
        if c > 0:
            name, tip = DESCRIPTIONS[f]
            text = f"{name}: today {row[f]:.2f} vs your usual {row['base_' + f]:.2f}"
            items.append(dict(feature=f, contribution=float(c), reason=text, suggestion=tip))
    return sorted(items, key=lambda d: -d["contribution"])[:top_k]


def shapley_bruteforce(z, ref, w):
    """Exact Shapley values of v(S)=sum_{i in S} w_i z_i + sum_{i not in S} w_i ref_i (verifies Theorem 3)."""
    n = len(z)
    v = lambda S: sum(w[i] * (z[i] if i in S else ref[i]) for i in range(n))
    phi = np.zeros(n)
    for i in range(n):
        others = [j for j in range(n) if j != i]
        for k in range(n):
            for S in combinations(others, k):
                wt = factorial(k) * factorial(n - k - 1) / factorial(n)
                phi[i] += wt * (v(set(S) | {i}) - v(set(S)))
    return phi


# ---------------------------------------------------------------- weight learning
def developer_means(scored: pd.DataFrame, cfg: PCDSConfig, last_days: int = 14):
    feats = list(cfg.features)
    rows = {}
    for a, g in scored.groupby("author"):
        rows[a] = g.tail(last_days)[["z_" + f for f in feats]].mean().values
    return pd.DataFrame(rows, index=["z_" + f for f in feats]).T


def fit_weights(daily: pd.DataFrame, survey: pd.Series, cfg: PCDSConfig = None, ridge: float = 1.0):
    """Non-negative ridge of survey score on developer-level mean z. Use cross-validation (evaluate.loocv)!"""
    cfg = cfg or PCDSConfig()
    z = compute_z(daily, cfg)
    feats = list(cfg.features)
    Zdev = pd.DataFrame({a: g.tail(14)[["z_" + f for f in feats]].mean().values
                         for a, g in z.groupby("author")}).T
    Zdev.columns = feats
    common = Zdev.index.intersection(survey.index)
    y = (survey[common] - survey[common].mean()) / (survey[common].std() + 1e-9)
    m = Ridge(alpha=ridge, positive=True).fit(Zdev.loc[common].values, y.values)
    coef = np.maximum(m.coef_, 0)
    if coef.sum() == 0:
        return dict(cfg.weights)
    total = sum(DEFAULT_WEIGHTS.values())
    return {f: float(c / coef.sum() * total) for f, c in zip(feats, coef)}


def risk_level(r: float) -> str:
    return "High" if r >= 0.60 else ("Moderate" if r >= 0.40 else "Low")
