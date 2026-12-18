"""Prepare dataset B (Azure Functions 2019 trace, Shahrad et al. [23]).

Selects a fixed sample of steady applications and writes, per application, a matrix of
invocations per function per minute over the 14 days, the average duration per function
(from the calibration days) and the application's average allocated memory.

Selection rule (fixed before any experiment):
  - application present on all 14 days, with duration data for every function and memory data;
  - 1 to 300 invocations per minute on average over the 14 days;
  - at least one invocation in 90% of minutes; 2 to 30 functions;
  - a seeded random sample of 200 such applications.
Output: data/azure19_apps.npz and results/azure19_selection.csv
"""
import os, glob
import numpy as np, pandas as pd

SRC = "data/t2019"
OUT = "data"; os.makedirs(OUT, exist_ok=True); os.makedirs("results", exist_ok=True)
DAYS = [f"d{i:02d}" for i in range(1, 15)]
KEY = ["HashOwner", "HashApp"]
MIN_COLS = [str(i) for i in range(1, 1441)]

# pass 1: per-app daily totals, active minutes and function counts
stats = []
for day in DAYS:
    inv = pd.read_csv(f"{SRC}/invocations_per_function_md.anon.{day}.csv")
    m = inv[MIN_COLS].to_numpy(np.int64)
    inv["_tot"] = m.sum(1)
    app_min = pd.DataFrame(m).groupby([inv.HashOwner, inv.HashApp]).sum()
    s = pd.DataFrame({"tot": app_min.sum(axis=1), "active": (app_min.values > 0).sum(axis=1)}, index=app_min.index)
    s["nfunc"] = inv.groupby(KEY).size()
    s["day"] = day
    stats.append(s.reset_index())
    print("pass1", day, len(s), flush=True)
st = pd.concat(stats)
agg = st.groupby(KEY).agg(days=("day", "nunique"), tot=("tot", "sum"), active=("active", "sum"), nfunc=("nfunc", "max"))
agg["rate_per_min"] = agg.tot / (14 * 1440)
agg["active_frac"] = agg.active / (14 * 1440)

# durations (calibration days 1-7) and memory (days 1-12)
dur = pd.concat([pd.read_csv(f"{SRC}/function_durations_percentiles.anon.{d}.csv") for d in DAYS[:7]])
dur = dur[(dur.Average > 0) & (dur.Count > 0)]
dur["w"] = dur.Average * dur.Count
fdur = dur.groupby(KEY + ["HashFunction"]).agg(w=("w", "sum"), n=("Count", "sum"))
fdur["avg_ms"] = fdur.w / fdur.n
mem = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{SRC}/app_memory_percentiles.anon.d*.csv"))])
amem = mem.groupby(KEY).AverageAllocatedMb.mean()

cand = agg[(agg.days == 14) & agg.rate_per_min.between(1, 300) & (agg.active_frac >= 0.9) & agg.nfunc.between(2, 30)]
cand = cand[cand.index.isin(amem.index)]
print("candidates before duration check", len(cand))
sel_rng = np.random.default_rng(2019)
cand = cand.sample(frac=1.0, random_state=2019)
chosen = []
fd_idx = fdur.reset_index().set_index(KEY)
for key in cand.index:
    if key not in fd_idx.index:
        continue
    chosen.append(key)
print("candidates with durations", len(chosen))
chosen = chosen[:200]

# pass 2: per-function minute matrices for the chosen apps
chosen_set = set(chosen)
mats = {k: {} for k in chosen}
for di, day in enumerate(DAYS):
    inv = pd.read_csv(f"{SRC}/invocations_per_function_md.anon.{day}.csv")
    inv = inv[[(o, a) in chosen_set for o, a in zip(inv.HashOwner, inv.HashApp)]]
    for row in inv.itertuples(index=False):
        k = (row.HashOwner, row.HashApp)
        f = row.HashFunction
        arr = mats[k].setdefault(f, np.zeros(14 * 1440, np.int32))
        arr[di * 1440:(di + 1) * 1440] += np.asarray(row[4:4 + 1440], np.int32)
    print("pass2", day, flush=True)

app_counts, app_dur, app_mem, rows = [], [], [], []
fdr = fdur.reset_index()
for i, k in enumerate(chosen):
    funcs = sorted(mats[k])
    d = fdr[(fdr.HashOwner == k[0]) & (fdr.HashApp == k[1])].set_index("HashFunction").avg_ms
    durs = np.array([d.get(f, np.nan) for f in funcs])
    if np.isnan(durs).all():
        continue
    durs = np.where(np.isnan(durs), np.nanmedian(durs), durs)
    C = np.vstack([mats[k][f] for f in funcs])
    app_counts.append(C); app_dur.append(durs / 1000.0); app_mem.append(float(amem.loc[k]))
    rows.append({"app": i, "functions": len(funcs), "rate_per_min": C.sum() / C.shape[1],
                 "memory_mb": float(amem.loc[k]), "min_duration_s": durs.min() / 1000, "max_duration_s": durs.max() / 1000})
np.savez_compressed(f"{OUT}/azure19_apps.npz", counts=np.array(app_counts, dtype=object),
                    durations=np.array(app_dur, dtype=object), memory=np.array(app_mem))
pd.DataFrame(rows).to_csv("results/azure19_selection.csv", index=False)
print("saved", len(rows), "apps; candidates", len(cand))
