"""Per-developer, per-day behavioural features from commit metadata.

FEATURES (all >= 0, higher = more strain-like):
  night       circadian-weighted night-work index  (mean of smooth weight w(h) over commits)
  session     longest uninterrupted work session of the day, hours (gap > 2h splits sessions)
  streak      consecutive active days ending today (no rest day)
  rework      0.5*file re-edit ratio (same file re-touched within 48h) + 0.5*fix/revert/wip msgs
  low_effort  share of low-effort commit messages ("update", "asdf", ...)
  frustration mean Hinglish-aware frustration score of commit messages
"""
import re

import numpy as np
import pandas as pd

from .nlp import frustration_score

FEATURES = ["night", "session", "streak", "rework", "low_effort", "frustration"]
NIGHT_CENTRE, NIGHT_SIGMA = 2.5, 2.5      # w(h) peaks at 2:30 AM, smooth fall-off
SESSION_GAP_H, SESSION_LEAD_H, SESSION_CAP_H = 2.0, 0.5, 16.0

_REWORK_RE = re.compile(r"\b(fix|fixes|fixed|revert|reverts|wip|oops|typo|hotfix|again|undo|rollback|redo)\b", re.I)
_LOW_SET = {"update", "updates", "changes", "change", "asdf", "test", "tmp", "temp", "commit", "final",
            "done", "fix", "wip", "minor", "stuff", "abc", "xyz", "ok", "aaa", "misc", "save", "final final"}


def night_weight(hour):
    """Smooth circadian weight in (0,1]: ~1 at 2:30 AM, ~0.4 at 11 PM, ~0 at midday."""
    h = np.asarray(hour, dtype=float)
    d = np.abs(((h - NIGHT_CENTRE + 12) % 24) - 12)   # circular distance in hours
    return np.exp(-0.5 * (d / NIGHT_SIGMA) ** 2)


def is_low_effort(msg: str) -> bool:
    m = str(msg).strip().lower()
    return len(m) < 8 or m in _LOW_SET or not re.search(r"[a-z]", m) or bool(re.fullmatch(r"(.)\1{2,}", m))


def annotate_commits(commits: pd.DataFrame) -> pd.DataFrame:
    """Add per-commit columns. If 'message'/'files' are absent (scrubbed export), precomputed columns are kept."""
    df = commits.copy()
    df["ts"] = pd.to_datetime(df["ts"])
    df = df.sort_values(["author", "ts"]).reset_index(drop=True)
    df["night_w"] = night_weight(df["ts"].dt.hour + df["ts"].dt.minute / 60.0)
    if "message" in df:
        df["low_effort"] = df["message"].apply(is_low_effort).astype(float)
        df["msg_rework"] = df["message"].apply(lambda m: 1.0 if _REWORK_RE.search(str(m)) else 0.0)
        df["frustration"] = df["message"].apply(frustration_score)
    if "files" in df:
        touches, reedits = [], []
        for _, g in df.groupby("author", sort=False):
            last = {}
            for ts, files in zip(g["ts"], g["files"].fillna("")):
                fl = [f for f in str(files).split("|") if f]
                touches.append(len(fl))
                reedits.append(sum(1 for f in fl if f in last and (ts - last[f]).total_seconds() <= 48 * 3600))
                for f in fl:
                    last[f] = ts
        df["file_touches"], df["file_reedits"] = touches, reedits
    return df


def scrub(annotated: pd.DataFrame) -> pd.DataFrame:
    """Privacy mode: drop raw messages and file names, keep only derived numbers."""
    return annotated.drop(columns=[c for c in ("message", "files", "repo") if c in annotated.columns])


def compute_daily(commits: pd.DataFrame) -> pd.DataFrame:
    df = commits if "night_w" in commits else annotate_commits(commits)
    df = df.copy()
    df["ts"] = pd.to_datetime(df["ts"])
    rows = []
    for author, g in df.sort_values("ts").groupby("author"):
        times = g["ts"].tolist()
        # sessions over the whole timeline (a 11pm-3am session belongs to the day it started)
        sess = []
        start = prev = times[0]
        for t in times[1:]:
            if (t - prev).total_seconds() / 3600 > SESSION_GAP_H:
                sess.append((start, prev)); start = t
            prev = t
        sess.append((start, prev))
        sess_by_day = {}
        for s, e in sess:
            d = min(SESSION_CAP_H, (e - s).total_seconds() / 3600 + SESSION_LEAD_H)
            sess_by_day[s.date()] = max(sess_by_day.get(s.date(), 0.0), d)

        g = g.assign(date=g["ts"].dt.date)
        streak, prev_date = 0, None
        for date, gd in g.groupby("date"):
            streak = streak + 1 if prev_date is not None and (date - prev_date).days == 1 else 1
            prev_date = date
            touches = gd["file_touches"].sum() if "file_touches" in gd else 0
            msg_rw = gd["msg_rework"].mean() if "msg_rework" in gd else 0.0
            if touches > 0:
                rework = 0.5 * gd["file_reedits"].sum() / touches + 0.5 * msg_rw
            else:
                rework = msg_rw
            rows.append(dict(
                author=author, date=pd.Timestamp(date), n_commits=len(gd),
                lines=float(gd.get("insertions", pd.Series([0])).sum() + gd.get("deletions", pd.Series([0])).sum()),
                night=gd["night_w"].mean(), session=sess_by_day.get(date, SESSION_LEAD_H),
                streak=float(streak), rework=float(rework),
                low_effort=gd["low_effort"].mean(), frustration=gd["frustration"].mean()))
    return pd.DataFrame(rows).sort_values(["author", "date"]).reset_index(drop=True)
