import os, subprocess, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

from codelens.features import annotate_commits, compute_daily, night_weight, FEATURES
from codelens.nlp import frustration_score
from codelens.pcds import PCDSConfig, score, shapley_bruteforce, SCALE_FLOOR
from codelens.synthetic import generate
from codelens.extract import extract_repo


def small():
    commits, survey, truth = generate(n_dev=6, days=45, seed=3)
    return compute_daily(annotate_commits(commits))


class TestTheorems(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.daily = small()
        cls.cfg = PCDSConfig()
        cls.sc = score(cls.daily, cls.cfg)

    def test_t1_boundedness(self):
        for c in ("B", "S", "A", "R"):
            self.assertTrue(((self.sc[c] >= 0) & (self.sc[c] <= 1)).all(), c)

    def test_t1_monotonicity(self):
        # raising a feature on a developer's LAST day (baseline is causal => unchanged) cannot lower the score
        a = self.daily["author"].iloc[0]
        idx = self.daily[self.daily["author"] == a].index[-1]
        cfg = PCDSConfig(use_if=False)
        base = score(self.daily, cfg)
        for f in FEATURES:
            d2 = self.daily.copy(); d2.loc[idx, f] += 1.0
            s2 = score(d2, cfg)
            r0 = base[(base.author == a)].iloc[-1]; r1 = s2[(s2.author == a)].iloc[-1]
            self.assertGreaterEqual(r1["S"], r0["S"] - 1e-12, f)

    def test_t2_lipschitz(self):
        a = self.daily["author"].iloc[0]
        idx = self.daily[self.daily["author"] == a].index[-1]
        cfg = PCDSConfig(use_if=False)
        base = score(self.daily, cfg)
        for f, delta in (("night", 0.5), ("session", 3.0), ("frustration", 0.4)):
            d2 = self.daily.copy(); d2.loc[idx, f] += delta
            s2 = score(d2, cfg)
            diff = abs(s2[s2.author == a].iloc[-1]["S"] - base[base.author == a].iloc[-1]["S"])
            bound = cfg.lam * 0.25 * cfg.weights[f] * delta / SCALE_FLOOR[f]
            self.assertLessEqual(diff, bound + 1e-12, f)

    def test_t3_shapley_exact(self):
        w = np.array([self.cfg.weights[f] for f in FEATURES])
        Z = self.sc[["z_" + f for f in FEATURES]].values
        ref = Z.mean(axis=0)
        for i in (0, 10, 25):
            phi = shapley_bruteforce(Z[i], ref, w)
            closed = np.array([self.sc.iloc[i]["contrib_" + f] for f in FEATURES])
            np.testing.assert_allclose(phi, closed, atol=1e-10)
        # efficiency: contributions sum to g(z) - g(E z)
        i = 5
        np.testing.assert_allclose(
            sum(self.sc.iloc[i]["contrib_" + f] for f in FEATURES), w @ (Z[i] - ref), atol=1e-10)

    def test_personal_baseline_helps_owls(self):
        # a developer who ALWAYS works at 2am should not be flagged for it
        days = pd.date_range("2026-01-01", periods=40)
        rows = [dict(author="owl", date=d, n_commits=3, lines=10., night=0.95, session=2.0, streak=float(i % 5 + 1),
                     rework=0.1, low_effort=0.1, frustration=0.05) for i, d in enumerate(days)]
        rows += [dict(author="norm", date=d, n_commits=3, lines=10., night=0.05, session=2.0, streak=float(i % 5 + 1),
                      rework=0.1, low_effort=0.1, frustration=0.05) for i, d in enumerate(days)]
        sc = score(pd.DataFrame(rows), PCDSConfig(use_if=False))
        # only the cold-start days (population baseline) differ; their EWMA influence decays as (1-lam)^k
        gap = abs(sc[sc.author == "owl"]["S"].iloc[-1] - sc[sc.author == "norm"]["S"].iloc[-1])
        self.assertLess(gap, 1e-4)
        # ...whereas WITHOUT personalisation the owl is flagged much higher
        raw = score(pd.DataFrame(rows), PCDSConfig(use_if=False, personalize=False))
        self.assertGreater(raw[raw.author == "owl"]["S"].iloc[-1], raw[raw.author == "norm"]["S"].iloc[-1] + 0.1)


class TestComponents(unittest.TestCase):
    def test_night_weight(self):
        self.assertGreater(night_weight(2.5), 0.99)
        self.assertLess(night_weight(13), 0.01)
        self.assertGreater(night_weight(23), night_weight(20))

    def test_hinglish_frustration(self):
        calm = frustration_score("add login page with validation")
        hing = frustration_score("yaar kuch nahi chal raha, bakwas error, thak gaya")
        eng = frustration_score("ugh why is this stupid thing broken again!!")
        self.assertGreater(hing, calm + 0.3)
        self.assertGreater(eng, calm + 0.3)

    def test_extract_git(self):
        with tempfile.TemporaryDirectory() as d:
            env = dict(os.environ, GIT_AUTHOR_NAME="A", GIT_AUTHOR_EMAIL="a@x.com",
                       GIT_COMMITTER_NAME="A", GIT_COMMITTER_EMAIL="a@x.com")
            run = lambda *c, **e: subprocess.run(c, cwd=d, env={**env, **e}, check=True, capture_output=True)
            run("git", "init", "-q")
            for i, (hh, msg) in enumerate([("01:30:00", "wip"), ("14:00:00", "add feature properly")]):
                with open(os.path.join(d, "f.txt"), "a") as fh:
                    fh.write(f"line{i}\n")
                run("git", "add", "."); date = f"2026-08-0{i+1}T{hh}+05:30"
                run("git", "commit", "-q", "-m", msg, GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
            df = extract_repo(d)
            self.assertEqual(len(df), 2)
            self.assertTrue(df["author"].str.startswith("dev_").all())   # anonymised
            self.assertEqual(sorted(df["ts"].dt.hour.tolist()), [1, 14])  # local author time kept
            self.assertTrue((df["files"] == "f.txt").all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
