"""Privacy-preserving commit-metadata extraction from LOCAL git clones (no API, no rate limits).

Only consenting volunteers should be analysed. Pass a volunteers CSV
(volunteer_id,emails) to keep ONLY listed people and replace emails by their id.
Without it, authors are replaced by a salted hash.
"""
import hashlib
import subprocess
from datetime import datetime

import pandas as pd

SEP = "\x1f"
COLS = ["author", "ts", "message", "files", "insertions", "deletions", "repo"]


def _load_volunteers(path):
    if not path:
        return None
    df = pd.read_csv(path)
    mapping = {}
    for _, r in df.iterrows():
        for e in str(r["emails"]).split(";"):
            if e.strip():
                mapping[e.strip().lower()] = str(r["volunteer_id"])
    return mapping


def extract_repo(path, volunteers=None, salt="codelens", since=None):
    cmd = ["git", "-C", path, "log", "--no-merges", "--date=iso-strict",
           f"--pretty=format:@@{SEP}%ae{SEP}%ad{SEP}%s", "--numstat"]
    if since:
        cmd.append(f"--since={since}")
    out = subprocess.run(cmd, capture_output=True, text=True, check=True,
                         encoding="utf-8", errors="replace").stdout
    rows, cur = [], None
    for line in out.splitlines():
        if line.startswith("@@" + SEP):
            if cur:
                rows.append(cur)
            _, email, date, subject = line.split(SEP, 3)
            email = email.strip().lower()
            if volunteers is not None:
                author = volunteers.get(email)
            else:
                author = "dev_" + hashlib.sha1((salt + email).encode()).hexdigest()[:8]
            if author is None:
                cur = None
                continue
            ts = datetime.fromisoformat(date).replace(tzinfo=None)  # author's LOCAL time
            cur = dict(author=author, ts=ts, message=subject, files=[], insertions=0, deletions=0)
        elif cur is not None and line.strip():
            parts = line.split("\t")
            if len(parts) == 3:
                cur["insertions"] += int(parts[0]) if parts[0].isdigit() else 0
                cur["deletions"] += int(parts[1]) if parts[1].isdigit() else 0
                cur["files"].append(parts[2])
    if cur:
        rows.append(cur)
    if not rows:
        return pd.DataFrame(columns=COLS)
    df = pd.DataFrame(rows)
    df["files"] = df["files"].apply(lambda f: "|".join(f))
    df["repo"] = path.rstrip("/").split("/")[-1]
    return df[COLS]


def extract_many(paths, volunteers_csv=None, salt="codelens", since=None):
    vol = _load_volunteers(volunteers_csv)
    frames = [extract_repo(p, vol, salt, since) for p in paths]
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLS)
