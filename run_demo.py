"""One-command demo on SYNTHETIC data: python run_demo.py"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from codelens.features import annotate_commits, compute_daily
from codelens.synthetic import generate
from codelens.pcds import PCDSConfig, score
from codelens import evaluate as ev

os.makedirs("results", exist_ok=True)
SEEDS = range(5)
rows_m, rows_a, aucs = [], [], []
for seed in SEEDS:
    commits, survey, truth = generate(n_dev=40, seed=seed)
    daily = compute_daily(annotate_commits(commits))
    rows_m.append({k: v[0] for k, v in ev.run_methods(daily, survey["survey"]).items()})
    rows_a.append({k: v[0] for k, v in ev.run_ablation(daily, survey["survey"]).items()})
    aucs.append(ev.daily_auc(score(daily, PCDSConfig()), truth))
    print(f"seed {seed} done", flush=True)

m = pd.DataFrame(rows_m); a = pd.DataFrame(rows_a)
mm = pd.DataFrame({"mean_spearman": m.mean(), "std": m.std()}).round(3)
am = pd.DataFrame({"mean_spearman": a.mean(), "std": a.std()}).round(3)
mm.to_csv("results/synthetic_method_comparison.csv"); am.to_csv("results/synthetic_ablation.csv")
print("\n== Method comparison (SYNTHETIC, Spearman vs latent survey) ==\n", mm)
print("\n== Ablation ==\n", am)
print(f"\nDaily AUROC (burn-phase detection), mean over seeds: {np.nanmean(aucs):.3f}")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
mm["mean_spearman"].plot.barh(ax=ax[0], xerr=mm["std"], color="#4C78A8"); ax[0].set_title("Methods (synthetic data)")
am["mean_spearman"].iloc[::-1].plot.barh(ax=ax[1], xerr=am["std"].iloc[::-1], color="#F58518"); ax[1].set_title("Ablation (synthetic data)")
for x in ax: x.set_xlabel("Spearman rho vs. survey score")
plt.tight_layout(); plt.savefig("results/synthetic_comparison.png", dpi=150)
print("saved results/")
