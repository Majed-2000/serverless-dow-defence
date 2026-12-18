"""Experiments on dataset B (Azure Functions 2019) and dataset C (Azure Functions 2021):
per-application defences against injected low-rate Denial-of-Wallet attacks on real traffic.

Timeline (5-minute steps): days 1-5 seasonal baselines, days 6-7 threshold calibration, days 8-14 test.
Attacks: on a seeded 20% of applications, extra Poisson invocations at a fraction of the app's mean
rate on its cheapest or most expensive function, from a random start in days 8-10 until the end of
day 14; plus a short blast control. Real legitimate surges in days 8-14 are left untouched and are
what produces false alarms and blocked legitimate invocations.

Usage: python3 azure_exp.py {az19|az21} [n_seeds]
"""
import os, sys, time, zlib
import numpy as np, pandas as pd
from common import (invocation_cost, robust_center_scale, thresholds_from_scores, ClientState,
                    P_REQ, P_GBS)

DS = sys.argv[1] if len(sys.argv) > 1 else "az19"
N_SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 10
os.makedirs("results", exist_ok=True)

STEP = 5                       # minutes per step
SPD = 1440 // STEP             # steps per day (288)
NDAYS = 14
NST = NDAYS * SPD
BASE = (0, 5 * SPD)            # days 1-5
CAL = (5 * SPD, 7 * SPD)       # days 6-7
TEST = (7 * SPD, NST)          # days 8-14
SCALES = [12, 72, 288]         # 1 h, 6 h, 24 h (in steps)
BEHAV = ["n", "burst", "ent"]
COSTF = ["cost", "cpr", "trend"]
DIRECTION = {"n": 1, "burst": -1, "ent": -1, "cost": 1, "cpr": 1, "trend": 1}
ATTACK_SHARE = 0.20
PCTS = tuple(float(x) for x in os.environ.get("THR", "99,99.5,99.9").split(","))
TAG = os.environ.get("TAG", "")


# ------------------------------------------------------------------ data loaders
def load_az19():
    z = np.load("data/azure19_apps.npz", allow_pickle=True)
    apps = []
    for C, dur, mem in zip(z["counts"], z["durations"], z["memory"]):
        C = C.astype(float)
        unit = invocation_cost(dur, mem)                      # USD per invocation of each function
        apps.append({"counts_min": C, "unit": unit, "cost_min": C * unit[:, None], "memory_mb": mem})
    return apps


def load_az21(mem_mb=512.0):
    d = pd.read_parquet(os.environ.get("AZ21_PATH", "data/azure2021.parquet"))
    d["start"] = d.end_timestamp - d.duration
    d["minute"] = (d.start // 60).astype(int).clip(0, NDAYS * 1440 - 1)
    d["cost"] = invocation_cost(d.duration.values, mem_mb)
    apps = []
    rows = []
    for app, g in d.groupby("app"):
        steps_active = np.unique(g.minute.values // STEP).size
        if steps_active < 0.5 * NST:
            continue
        funcs, fidx = np.unique(g.func.values, return_inverse=True)
        C = np.zeros((len(funcs), NDAYS * 1440)); K = np.zeros_like(C)
        np.add.at(C, (fidx, g.minute.values), 1.0)
        np.add.at(K, (fidx, g.minute.values), g.cost.values)
        cal = slice(0, 7 * 1440)
        unit = np.where(C[:, cal].sum(1) > 0, K[:, cal].sum(1) / np.maximum(C[:, cal].sum(1), 1), np.nan)
        unit = np.where(np.isnan(unit), np.nanmedian(unit) if np.isfinite(unit).any() else invocation_cost(1.0, mem_mb), unit)
        apps.append({"counts_min": C, "unit": unit, "cost_min": K, "memory_mb": mem_mb})
        rows.append({"app": len(apps) - 1, "functions": len(funcs), "rate_per_min": C.sum() / C.shape[1]})
    pd.DataFrame(rows).to_csv("results/azure21_selection.csv", index=False)
    return apps


def to_steps(M):
    return M.reshape(M.shape[0], -1, STEP).sum(2)


# ------------------------------------------------------------------ features
def features(Cs, Ks):
    """Indicators per step for each scale, over the trailing window ending at that step.
    Cs, Ks: (functions x steps) counts and USD per step."""
    tot = Cs.sum(0); cst = Ks.sum(0)
    out = {}
    cn = np.concatenate([[0], np.cumsum(tot)]); cc = np.concatenate([[0], np.cumsum(cst)])
    cn2 = np.concatenate([[0], np.cumsum(tot * tot)])
    cf = np.concatenate([np.zeros((Cs.shape[0], 1)), np.cumsum(Cs, 1)], 1)
    idx = np.arange(1, NST + 1)
    for si, L in enumerate(SCALES):
        lo = np.maximum(idx - L, 0)
        w = idx - lo
        n = cn[idx] - cn[lo]
        cost = cc[idx] - cc[lo]
        mid = np.maximum(idx - L // 2, 0)
        trend = (cc[idx] - cc[mid]) - (cc[mid] - cc[lo])
        mu = n / w
        var = (cn2[idx] - cn2[lo]) / w - mu * mu
        with np.errstate(invalid="ignore", divide="ignore"):
            burst = np.sqrt(np.maximum(var, 0)) / mu
            cpr = cost / n
        fc = cf[:, idx] - cf[:, lo]
        tf = fc.sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            p = fc / tf
            ent = -np.nansum(np.where(p > 0, p * np.log2(p), 0.0), axis=0)
        out.update({f"n_{si}": n, f"cost_{si}": cost, f"cpr_{si}": cpr, f"trend_{si}": trend,
                    f"burst_{si}": burst, f"ent_{si}": ent})
    return out


def seasonal_params(F):
    """Per hour-of-day median and robust scale of every indicator over the baseline days."""
    hod = (np.arange(NST) % SPD) // 12
    params = {}
    for col, v in F.items():
        med = np.zeros(24); sc = np.ones(24)
        for h in range(24):
            sel = (hod == h) & (np.arange(NST) >= BASE[0]) & (np.arange(NST) < BASE[1])
            med[h], sc[h] = robust_center_scale(v[sel])
        params[col] = (med[hod], sc[hod])
    return params


def zscores(F, params):
    return {col: (v - params[col][0]) / params[col][1] for col, v in F.items()}


def score_R(Z, feats):
    R = np.zeros((NST, len(SCALES)))
    for si in range(len(SCALES)):
        zs = np.vstack([np.clip(DIRECTION[f] * Z[f"{f}_{si}"], 0, None) for f in feats])
        R[:, si] = np.nan_to_num(np.nanmean(zs, axis=0), nan=0.0)
    return R


def maha_X(Z):
    cols = [f"{b}_{si}" for si in range(len(SCALES)) for b in BEHAV]
    X = np.vstack([np.nan_to_num(Z[c], nan=0.0) for c in cols]).T
    return np.clip(X, -50, 50)


# ------------------------------------------------------------------ policies
def levels_from(score, thr):
    return np.select([score >= thr[2], score >= thr[1], score >= thr[0]], [3, 2, 1], 0)


def run_graduated(lv, total_steps, cap_steps):
    """Decisions at the end of step s apply to step s+1. Returns rejected fraction per step and level."""
    st = ClientState(); rej = np.zeros(NST); lvl = np.zeros(NST, int)
    cur = 0
    for s in range(TEST[0], NST):
        if cur == 3:
            rej[s] = 1.0
        elif cur == 2 and total_steps[s] > cap_steps[s]:
            rej[s] = (total_steps[s] - cap_steps[s]) / total_steps[s]
        lvl[s] = cur
        cur = st.update(s * STEP * 60.0, int(lv[s]), history_ok=True, cooldown=3600.0, block_for=3600.0)
    return rej, lvl


def run_rate_limit(total_min, limit):
    with np.errstate(invalid="ignore", divide="ignore"):
        rej = np.where(total_min > limit, (total_min - limit) / total_min, 0.0)
    return np.nan_to_num(rej)


# ------------------------------------------------------------------ calibration
apps = load_az19() if DS == "az19" else load_az21()
NAPP = len(apps)
print(DS, "apps", NAPP, flush=True)
for a in apps:
    a["Cs"] = to_steps(a["counts_min"]); a["Ks"] = to_steps(a["cost_min"])
    a["F"] = features(a["Cs"], a["Ks"])
    a["par"] = seasonal_params(a["F"])
    a["Z"] = zscores(a["F"], a["par"])
    tot = a["Cs"].sum(0)
    hod = (np.arange(NST) % SPD) // 12
    capd = np.zeros(24)
    for h in range(24):
        sel = (hod == h) & (np.arange(NST) < BASE[1])
        m, s = robust_center_scale(tot[sel])
        capd[h] = m + 3 * s
    a["cap"] = np.maximum(capd[hod], 1.0)
    tm = a["counts_min"].sum(0)
    calm = tm[:7 * 1440]
    a["b1"] = {"B1": calm.max() * 1.2, "B1-tight": np.percentile(calm, 99.9), "B1-loose": calm.max() * 1.5}
    a["rate_cal"] = calm.mean()

calsl = slice(*CAL)
thr = {}
for name, feats in [("P", BEHAV + COSTF), ("P-B", BEHAV)]:
    Rs = np.vstack([score_R(a["Z"], feats)[calsl] for a in apps])
    thr[name] = [thresholds_from_scores(Rs[:, si], PCTS) for si in range(len(SCALES))]
Xc = np.vstack([maha_X(a["Z"])[calsl] for a in apps])
MU = Xc.mean(0); INV = np.linalg.pinv(np.cov(Xc, rowvar=False) + 1e-6 * np.eye(Xc.shape[1]))
Dc = np.einsum("ij,jk,ik->i", Xc - MU, INV, Xc - MU)
thr["B2"] = thresholds_from_scores(Dc, PCTS)
LAMBDA = 0.2


def ewma_score(Z):
    """B3: EWMA (lambda = 0.2) of the 1-hour cost z-score against the seasonal baseline [38], [39]."""
    z = np.nan_to_num(Z["cost_0"], nan=0.0)
    e = np.zeros_like(z); acc = 0.0
    for i, v in enumerate(z):
        acc = LAMBDA * v + (1 - LAMBDA) * acc
        e[i] = acc
    return e


thr["B3"] = thresholds_from_scores(np.concatenate([ewma_score(a["Z"])[calsl] for a in apps]), PCTS)


def detector_levels(name, Z):
    if name == "B3":
        return levels_from(ewma_score(Z), thr["B3"])
    if name in ("P", "P-B"):
        R = score_R(Z, BEHAV + COSTF if name == "P" else BEHAV)
        return np.max(np.vstack([levels_from(R[:, si], thr[name][si]) for si in range(len(SCALES))]), axis=0)
    X = maha_X(Z)
    D = np.einsum("ij,jk,ik->i", X - MU, INV, X - MU)
    return levels_from(D, thr["B2"])


clean_lv = {d: [detector_levels(d, a["Z"]) for a in apps] for d in ("P", "P-B", "B2", "B3")}

# ------------------------------------------------------------------ scenarios
SCEN = [(f, tgt) for f in (0.05, 0.10, 0.20) for tgt in ("cheap", "expensive")] + [("blast", "expensive")]
DEFS = ["R0", "B1", "B1-tight", "B1-loose", "B2", "B3", "P", "P-B"]
EXAMPLE = []
rows = []
t0 = time.time()
for seed in range(N_SEEDS):
    for frac, tgt in SCEN:
        rng = np.random.default_rng(zlib.crc32(f"{DS}|{seed}|{frac}|{tgt}".encode()))
        attacked = set(rng.choice(NAPP, size=max(1, int(ATTACK_SHARE * NAPP)), replace=False).tolist())
        agg = {d: {"att_R0": 0.0, "att": 0.0, "leg_inv": 0.0, "leg_rej": 0.0, "leg_cost_rej": 0.0,
                   "det": [], "ttd": [], "fa_apps": 0, "clean_apps": 0, "fa_steps": 0, "cpu": 0.0} for d in DEFS}
        for ai, a in enumerate(apps):
            Cm = a["counts_min"]
            att_min = np.zeros(Cm.shape[1]); att_cost_min = np.zeros(Cm.shape[1]); start = None
            if ai in attacked:
                used = np.flatnonzero(Cm[:, :7 * 1440].sum(1) > 0)
                cand = used if len(used) else np.arange(Cm.shape[0])
                f = cand[np.argmin(a["unit"][cand])] if tgt == "cheap" else cand[np.argmax(a["unit"][cand])]
                if frac == "blast":
                    start = int(rng.integers(7 * 1440, NDAYS * 1440 - 30))
                    lam = 10.0 * max(a["rate_cal"], 0.01)
                    att_min[start:start + 30] = rng.poisson(lam, 30)
                else:
                    start = int(rng.integers(7 * 1440, 10 * 1440))
                    lam = frac * max(a["rate_cal"], 0.01)
                    att_min[start:] = rng.poisson(lam, Cm.shape[1] - start)
                att_cost_min = att_min * a["unit"][f]
                Cs = a["Cs"].copy(); Ks = a["Ks"].copy()
                Cs[f] += to_steps(att_min[None, :])[0]; Ks[f] += to_steps(att_cost_min[None, :])[0]
                t_feat = time.process_time()
                Z = zscores(features(Cs, Ks), a["par"])
                feat_cpu = time.process_time() - t_feat
            else:
                Cs = a["Cs"]; Z = a["Z"]; feat_cpu = 0.0
            leg_min = Cm.sum(0); leg_cost_min = a["cost_min"].sum(0)
            tot_min = leg_min + att_min
            tot_steps = Cs.sum(0)
            att_steps = to_steps(att_min[None, :])[0]; attc_steps = to_steps(att_cost_min[None, :])[0]
            leg_steps = to_steps(leg_min[None, :])[0]; legc_steps = to_steps(leg_cost_min[None, :])[0]
            ts = slice(*TEST); tm = slice(TEST[0] * STEP, NST * STEP)
            start_step = None if start is None else start // STEP
            for d in DEFS:
                c0 = time.process_time()
                if d == "R0":
                    rej_s = np.zeros(NST); lvl = np.zeros(NST, int)
                    att_allowed = att_cost_min[tm].sum(); lr = 0.0; lcr = 0.0
                elif d.startswith("B1"):
                    rej_m = run_rate_limit(tot_min, a["b1"][d])
                    att_allowed = (att_cost_min * (1 - rej_m))[tm].sum()
                    lr = (leg_min * rej_m)[tm].sum(); lcr = (leg_cost_min * rej_m)[tm].sum()
                    lvl = np.zeros(NST, int)
                    flag_m = rej_m > 0
                    lvl[:] = to_steps(flag_m[None, :].astype(float))[0] > 0
                    lvl = lvl * 2
                else:
                    lv = detector_levels(d, Z) if ai in attacked else clean_lv[d][ai]
                    rej_s, lvl = run_graduated(lv, tot_steps, a["cap"])
                    att_allowed = (attc_steps * (1 - rej_s))[ts].sum()
                    lr = (leg_steps * rej_s)[ts].sum(); lcr = (legc_steps * rej_s)[ts].sum()
                cpu = time.process_time() - c0 + (feat_cpu if d in ("B2", "B3", "P", "P-B") else 0.0)
                if seed == 0 and frac == 0.1 and tgt == "expensive" and ai in attacked and len({e["app"] for e in EXAMPLE}) < (10**6 if os.environ.get("EX_ALL") else 3) \
                        and d in ("R0", "B1", "B2", "B3", "P", "P-B"):
                    if d in ("R0", "B1"):
                        rm = np.zeros(Cm.shape[1]) if d == "R0" else run_rate_limit(tot_min, a["b1"][d])
                        allowed_steps = to_steps((att_cost_min * (1 - rm))[None, :])[0]
                    else:
                        allowed_steps = attc_steps * (1 - rej_s)
                    EXAMPLE.append({"app": ai, "defence": d, "start_step": start_step,
                                    "cum_usd": np.cumsum(allowed_steps[TEST[0]:]).tolist(), "level": lvl[TEST[0]:].tolist()})
                g = agg[d]
                g["att_R0"] += att_cost_min[tm].sum(); g["att"] += att_allowed
                g["leg_inv"] += leg_min[tm].sum(); g["leg_rej"] += lr; g["leg_cost_rej"] += lcr
                g["cpu"] += cpu
                flagged = np.flatnonzero(lvl[ts] >= 2) + TEST[0]
                if ai in attacked:
                    after = flagged[flagged >= start_step]
                    g["det"].append(len(after) > 0)
                    if len(after):
                        g["ttd"].append((after[0] - start_step) * STEP / 60.0)
                    pre = flagged[flagged < start_step]
                    g["fa_steps"] += len(pre)
                else:
                    g["clean_apps"] += 1
                    g["fa_apps"] += int(len(flagged) > 0)
                    g["fa_steps"] += len(flagged)
        for d in DEFS:
            g = agg[d]
            rows.append({"dataset": DS, "thresholds": "/".join(str(x) for x in PCTS), "seed": seed, "attack": frac, "target": tgt, "defence": d,
                         "attack_cost_R0": g["att_R0"], "attack_cost": g["att"],
                         "cost_saved": g["att_R0"] - g["att"],
                         "cost_saved_pct": 100 * (g["att_R0"] - g["att"]) / g["att_R0"] if g["att_R0"] else np.nan,
                         "legit_invocations": g["leg_inv"], "legit_blocked": g["leg_rej"],
                         "legit_blocked_pct": 100 * g["leg_rej"] / g["leg_inv"],
                         "legit_cost_blocked": g["leg_cost_rej"],
                         "detection_rate": float(np.mean(g["det"])) if g["det"] else np.nan,
                         "ttd_median_h": float(np.median(g["ttd"])) if g["ttd"] else np.nan,
                         "false_alarm_apps_pct": 100 * g["fa_apps"] / max(g["clean_apps"], 1),
                         "false_alarm_steps": g["fa_steps"], "cpu_s": g["cpu"],
                         "overhead_usd": 0.0 if d == "R0" else g["cpu"] * P_GBS + (7 * SPD) * P_REQ})
    pd.DataFrame(rows).to_csv(f"results/{DS}_runs{TAG}.csv", index=False)
    if EXAMPLE and os.environ.get("EX_ALL"):
        import json
        json.dump(EXAMPLE, open(f"results/{DS}_example_all.json", "w"))
    elif EXAMPLE and not TAG:
        import json
        json.dump(EXAMPLE, open(f"results/{DS}_example_trace.json", "w"))
    print(f"seed {seed} done {time.time()-t0:.0f}s", flush=True)
print("finished")
