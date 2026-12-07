"""Command-line interface.

  python -m codelens.cli extract REPO [REPO ...] --volunteers survey/volunteers.csv --scrub -o data/commits.csv
  python -m codelens.cli score    data/commits.csv -o results/scores.csv
  python -m codelens.cli evaluate data/commits.csv survey/survey_scores.csv     (REAL data: methods, ablation, LOOCV)
"""
import argparse
import json

import pandas as pd

from .features import annotate_commits, compute_daily, scrub
from .pcds import PCDSConfig, score, fit_weights


def _load(path):
    df = pd.read_csv(path)
    return compute_daily(annotate_commits(df))


def main():
    ap = argparse.ArgumentParser(prog="codelens")
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract"); e.add_argument("repos", nargs="+"); e.add_argument("-o", "--out", default="data/commits.csv")
    e.add_argument("--volunteers"); e.add_argument("--since"); e.add_argument("--salt", default="codelens")
    e.add_argument("--scrub", action="store_true", help="drop raw messages/file names after computing derived numbers")

    s = sub.add_parser("score"); s.add_argument("commits"); s.add_argument("-o", "--out", default="results/scores.csv")
    s.add_argument("--weights", help="JSON file of learned weights")

    v = sub.add_parser("evaluate"); v.add_argument("commits"); v.add_argument("survey", help="CSV: author,survey (higher = more burnout)")

    a = ap.parse_args()
    if a.cmd == "extract":
        from .extract import extract_many
        df = extract_many(a.repos, a.volunteers, a.salt, a.since)
        if a.scrub:
            df = scrub(annotate_commits(df))
        df.to_csv(a.out, index=False)
        print(f"{len(df)} commits, {df['author'].nunique()} developers -> {a.out}")
    elif a.cmd == "score":
        daily = _load(a.commits)
        cfg = PCDSConfig(weights=json.load(open(a.weights))) if a.weights else PCDSConfig()
        sc = score(daily, cfg); sc.to_csv(a.out, index=False)
        print(f"scored {len(sc)} developer-days -> {a.out}")
    elif a.cmd == "evaluate":
        from . import evaluate as ev
        daily = _load(a.commits)
        sv = pd.read_csv(a.survey).set_index("author")["survey"]
        print("== Methods (Spearman rho, p) ==");  [print(f"{k:45s} {r:+.3f}  p={p:.3f}") for k, (r, p) in ev.run_methods(daily, sv).items()]
        print("== Ablation ==");                   [print(f"{k:45s} {r:+.3f}  p={p:.3f}") for k, (r, p) in ev.run_ablation(daily, sv).items()]
        r, p = ev.loocv_weights(daily, sv); print(f"== LOOCV learned weights: rho={r:+.3f} p={p:.3f}")
        w = fit_weights(daily, sv); json.dump(w, open("results/learned_weights.json", "w"), indent=2); print("weights ->", w)


if __name__ == "__main__":
    main()
