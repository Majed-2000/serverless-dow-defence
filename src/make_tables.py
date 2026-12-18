"""Summary tables and figure from the experiment outputs in results/.

Usage (from the repository root): python src/make_tables.py
Reads results/ortega_runs.csv and/or results/az19_runs.csv / results/az21_runs.csv if present.
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pd.set_option("display.width", 200)
ORDER = ["B1", "B1-tight", "B3", "B2", "P-B", "P"]
NAMES = {"B1": "B1 static limit", "B1-tight": "B1 tight", "B3": "B3 EWMA", "B2": "B2 Mahalanobis",
         "P-B": "P-B behaviour only", "P": "P proposed"}
COL = {"B1": "#f2a600", "B1-tight": "#f9cf6b", "B3": "#8b5cf6", "B2": "#f47230", "P-B": "#00b894", "P": "#257de0"}

if os.path.exists("results/ortega_runs.csv"):
    o = pd.read_csv("results/ortega_runs.csv"); o["r"] = o.r.astype(str)
    o["cost_saved_pct"] = 100 * o.cost_saved / o.attack_cost_R0
    rates = [r for r in ["9", "18", "36", "72", "native"] if r in set(o.r)]
    for tgt in sorted(set(o.target)):
        t = o[(o.k == o.k.max()) & (o.target == tgt)].pivot_table(
            index="r", columns="defence", values="cost_saved_pct", aggfunc="mean").loc[rates, ORDER]
        t.columns = [NAMES[c] for c in t.columns]
        print(f"\nDataset A, k = {o.k.max()}, target = {tgt}: attack cost saved (%)\n", t.round(1))
        t.to_csv(f"results/table_A_cost_saved_{tgt}.csv")
    side = o[o.k == o.k.max()].groupby("defence")[["legit_blocked_pct", "false_alarm_rate_pct"]].mean().loc[ORDER]
    side.index = [NAMES[i] for i in side.index]
    print("\nDataset A: impact on legitimate clients\n", side.round(3))
    side.to_csv("results/table_A_legitimate.csv")

for ds in ("az19", "az21"):
    path = f"results/{ds}_runs.csv"
    if not os.path.exists(path):
        continue
    b = pd.read_csv(path); b["attack"] = b.attack.astype(str)
    tab = b.pivot_table(index=["target", "attack"], columns="defence", values="cost_saved_pct", aggfunc="mean")[ORDER]
    tab.columns = [NAMES[c] for c in tab.columns]
    tab.insert(0, "attack cost without protection (USD/week)",
               b[b.defence == "R0"].groupby(["target", "attack"]).attack_cost_R0.mean())
    print(f"\n{ds}: attack cost saved (%)\n", tab.round(2))
    tab.to_csv(f"results/table_{ds}_cost_saved.csv")
    low = b[b.attack != "blast"]
    side = low.groupby("defence")[["legit_blocked_pct", "false_alarm_apps_pct", "detection_rate",
                                   "ttd_median_h", "overhead_usd"]].mean().loc[ORDER]
    side["detection_rate"] *= 100
    side.index = [NAMES[i] for i in side.index]
    side.columns = ["legitimate invocations blocked (%)", "clean applications with false alarm (%)",
                    "attacked applications detected (%)", "median time to detection (h)", "operating cost (USD/week)"]
    print(f"\n{ds}, low-rate scenarios: detection and impact on legitimate users\n", side.round(4))
    side.to_csv(f"results/table_{ds}_detection.csv")
    levels = [a for a in ["0.05", "0.1", "0.2", "blast"] if a in set(b.attack)]
    exp_ = b[b.target == "expensive"].pivot_table(index="attack", columns="defence", values="cost_saved_pct",
                                                  aggfunc="mean").loc[levels, ORDER]
    ax = exp_.plot.bar(figsize=(8, 3.2), color=[COL[c] for c in ORDER], width=0.8)
    ax.set_xticklabels([{"0.05": "5%", "0.1": "10%", "0.2": "20%", "blast": "flood"}[a] for a in levels], rotation=0)
    ax.set_xlabel("attack rate (share of application traffic)"); ax.set_ylabel("attack cost saved (%)")
    ax.legend([NAMES[c] for c in ORDER], fontsize=7, ncol=3, frameon=False)
    ax.spines[["top", "right"]].set_visible(False); plt.tight_layout()
    plt.savefig(f"results/fig_{ds}_expensive.png", dpi=300); plt.close()
    print(f"saved results/fig_{ds}_expensive.png")
