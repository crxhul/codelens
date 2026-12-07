"""Synthetic developer histories with a KNOWN latent burnout level.

PURPOSE: unit tests, dashboard demo, and a sanity check while real survey data is being collected.
NEVER report these numbers as real-world results. The paper's main results must come from
consenting volunteers + a validated burnout questionnaire.

Design: ~35% healthy-or-not "night owls" (high night work at baseline) so that fixed night-time
rules are confounded; burnout level L drives a ramp-up of strain signals over the last 25 days;
some low-L developers have a short one-off "crunch" (hackathon) to test robustness.
"""
import numpy as np
import pandas as pd

NEUTRAL = ["add login page", "refactor database layer", "update readme with setup steps", "implement search endpoint",
           "add unit tests for parser", "improve error handling", "clean up navbar styling", "add pagination to list view",
           "optimise image loading", "integrate payment api", "write documentation for api routes", "add form validation"]
FRUSTRATED = ["fix again wtf why is this broken", "ugh finally fixed this stupid bug", "I hate this deadline, still broken",
              "give up, revert everything", "why does nothing work!!", "fix fix fix, so annoying", "tired, still stuck on this mess"]
HINGLISH = ["bakwas error fix kiya finally", "yaar kuch nahi chal raha, revert", "thak gaya bhai, bug fix again",
            "pagal ho gaya hu isse, faltu bug", "dimag kharab ho gaya, phir se fix", "kab tak chalega ye bakwas error"]
LOWEFF = ["update", "asdf", "changes", "wip", "fix", "test", "final", "tmp", "ok", "stuff"]


def _hours_mix(rng, peak, s, n):
    h = rng.normal(peak + 4.0 * s, 2.0, n) % 24
    late = rng.random(n) < 0.35 * s
    h[late] = rng.uniform(0, 5, late.sum())
    return h


def generate(n_dev=40, days=70, seed=0, start="2026-08-01"):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(start)
    commits, survey, truth = [], [], []
    for d in range(n_dev):
        name = f"dev_{d:03d}"
        owl = rng.random() < 0.35
        peak = rng.normal(23.0, 1.2) if owl else rng.normal(14.5, 2.0)
        L = float(np.clip(rng.beta(1.6, 2.2), 0, 1))
        pool = [f"src/mod{k}/file{k}.py" for k in range(14)]
        crunch = set(rng.choice(np.arange(10, days - 30), 2, replace=False)) if (L < 0.4 and rng.random() < 0.5) else set()
        crunch = crunch | {c + 1 for c in crunch}
        for t in range(days):
            ramp = np.clip((t - (days - 25)) / 25.0, 0, 1)
            s = L * ramp
            s_eff = max(s, 0.55 if t in crunch else 0.0)
            if rng.random() > 0.55 + 0.38 * s_eff:
                continue
            n = max(1, rng.poisson(2.5 + 3.0 * s_eff))
            hours = _hours_mix(rng, peak, s_eff, n)
            if rng.random() < 0.55 * s_eff:                     # marathon session: commits every ~1.2h
                st = rng.uniform(9, 22)
                hours = np.concatenate([hours, (st + 1.2 * np.arange(rng.integers(4, 9))) % 24])
            focus = pool[: max(3, int(14 - 9 * s_eff))]          # rework: fewer files re-edited more
            for h in hours:
                u = rng.random()
                pf, pl = 0.03 + 0.45 * s_eff, 0.08 + 0.38 * s_eff
                if u < pf / 2:       msg = rng.choice(FRUSTRATED)
                elif u < pf:         msg = rng.choice(HINGLISH)
                elif u < pf + pl:    msg = rng.choice(LOWEFF)
                else:                msg = rng.choice(NEUTRAL)
                files = list(rng.choice(focus, rng.integers(1, 4), replace=False))
                ts = start + pd.Timedelta(days=t) + pd.Timedelta(hours=float(h))
                commits.append(dict(author=name, ts=ts, message=msg, files="|".join(files),
                                    insertions=int(rng.integers(1, 80)), deletions=int(rng.integers(0, 40)), repo="synthetic"))
            truth.append(dict(author=name, date=(start + pd.Timedelta(days=t)).normalize(), s_true=s_eff))
        survey.append(dict(author=name, survey=float(np.clip(100 * L + rng.normal(0, 9), 0, 100)), latent=L, owl=owl))
    return pd.DataFrame(commits), pd.DataFrame(survey).set_index("author"), pd.DataFrame(truth)
