"""Experiments on dataset A (Ortega-Candel et al.): per-client (IP) defences under
time-aligned replay with low-rate (thinned) attack variants.

Scenario factors: attacker requests per IP in the 3-hour window (r), number of attacking IPs (k),
and target (all functions, as in the dataset, or the five most expensive functions).
Defences: R0, B1 (static per-client + global rate limit; default/tight/loose), B2 (Mahalanobis on
behaviour features), P (behaviour + cost indicators), P-B (behaviour only).

Usage: python3 ortega_exp.py [n_seeds] [memory_mb] [outfile]
"""
import os, sys, time, zlib
from collections import deque, defaultdict
import numpy as np, pandas as pd
from common import (invocation_cost, robust_center_scale, entropy_bits, thresholds_from_scores,
                    raw_level, ClientState, P_REQ, P_GBS)

SRC = "data/ortega_dow.csv"
N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
MEM_MB = float(sys.argv[2]) if len(sys.argv) > 2 else 512.0
OUTFILE = sys.argv[3] if len(sys.argv) > 3 else f"results/ortega_runs_mem{int(MEM_MB)}.csv"
os.makedirs("results", exist_ok=True)

SCALES = [300.0, 1800.0, 7200.0]         # 5 min, 30 min, 2 h
WINDOW = 3 * 3600.0                      # length of the legitimate window
HISTORY_OK = 1800.0                      # a client needs 30 min of history before it can be blocked
THROTTLE_WIN = 300.0
PCTS = tuple(float(x) for x in os.environ.get("THR", "99,99.5,99.9").split(","))
BEHAV = ["n", "cv", "ent"]
COSTF = ["cost", "cpr", "trend"]
DIRECTION = {"n": 1, "cv": -1, "ent": -1, "cost": 1, "cpr": 1, "trend": 1}

# ------------------------------------------------------------------ load data
raw = pd.read_csv(SRC)
raw["ts"] = pd.to_datetime(raw.timestamp.str.rstrip("Z"), format="ISO8601")
raw["cost"] = invocation_cost(raw.FunctionDuration.values / 1000.0, MEM_MB)
LEG = raw[~raw.bot].copy()
ATT = raw[raw.bot].copy()
T0 = pd.Timestamp("2022-01-01 01:00:00")
LEG["t"] = (LEG.ts - T0).dt.total_seconds()
LEG = LEG[(LEG.t >= 0) & (LEG.t < WINDOW + 120)]
ATT["t_abs"] = (ATT.ts - ATT.ts.min()).dt.total_seconds()
ATT_SPAN = ATT.t_abs.max()
func_cost = raw.groupby("FunctionId").cost.first()
TOP5 = func_cost.sort_values(ascending=False).index[:5].values
legit_ips = LEG.IP.unique()


# ------------------------------------------------------------ scenario builder
def build_attack(rng, r, k, target):
    """Time-aligned replay: a random 3-hour segment of the attack period is shifted onto the
    legitimate window; k attacking IPs are kept, each thinned to r requests (None = native)."""
    s = rng.uniform(0, ATT_SPAN - WINDOW)
    seg = ATT[(ATT.t_abs >= s) & (ATT.t_abs < s + WINDOW)].copy()
    seg["t"] = seg.t_abs - s
    counts = seg.IP.value_counts()
    pool = counts.index.values if r is None else counts[counts >= r].index.values
    ips = rng.choice(pool, size=min(k, len(pool)), replace=False)
    seg = seg[seg.IP.isin(ips)]
    if r is not None:
        keep = np.concatenate([rng.choice(ix, size=r, replace=False) for ix in seg.groupby("IP").indices.values()])
        seg = seg.iloc[np.sort(keep)]
    if target == "expensive":
        seg["FunctionId"] = rng.choice(TOP5, size=len(seg))
        seg["cost"] = func_cost.loc[seg.FunctionId].values
    return seg[["t", "IP", "FunctionId", "cost"]].assign(label=1)


def to_stream(df):
    df = df.sort_values("t", kind="stable").reset_index(drop=True)
    codes, uniq = pd.factorize(df.IP)
    return {"t": df.t.values.astype(float), "c": codes, "f": df.FunctionId.values.astype(int),
            "cost": df.cost.values.astype(float), "y": df.label.values.astype(int), "nclients": len(uniq)}


# ------------------------------------------------------------- features
def compute_features(S):
    """Indicators of Table 11 for every request, over each scale, using that client's arrivals in (t-L, t]."""
    n_ev = len(S["t"])
    F = {f"{name}_{i}": np.full(n_ev, np.nan) for i in range(len(SCALES)) for name in BEHAV + COSTF}
    order = np.argsort(S["c"], kind="stable")
    cs = S["c"][order]
    bounds = np.flatnonzero(np.diff(cs)) + 1
    for idx in np.split(order, bounds):
        idx = idx[np.argsort(S["t"][idx], kind="stable")]
        t = S["t"][idx]; cost = S["cost"][idx]; fn = S["f"][idx]
        m = len(t)
        ccost = np.concatenate([[0.0], np.cumsum(cost)])
        dt = np.diff(t)
        cd = np.concatenate([[0.0, 0.0], np.cumsum(dt)])
        cd2 = np.concatenate([[0.0, 0.0], np.cumsum(dt * dt)])
        ar = np.arange(m)
        for si, L in enumerate(SCALES):
            st = np.searchsorted(t, t - L, side="right")
            n = ar - st + 1
            F[f"n_{si}"][idx] = n
            wc = ccost[ar + 1] - ccost[st]
            F[f"cost_{si}"][idx] = wc
            F[f"cpr_{si}"][idx] = wc / n
            mid = np.searchsorted(t, t - L / 2, side="right")
            F[f"trend_{si}"][idx] = (ccost[ar + 1] - ccost[mid]) - (ccost[mid] - ccost[st])
            k = n - 1  # number of inter-arrival gaps inside the window
            sd = cd[ar + 1] - cd[st + 1]
            sd2 = cd2[ar + 1] - cd2[st + 1]
            with np.errstate(invalid="ignore", divide="ignore"):
                mu = sd / k
                var = sd2 / k - mu * mu
                cv = np.sqrt(np.maximum(var, 0)) / mu
            cv[(k < 2) | ~np.isfinite(cv)] = np.nan
            F[f"cv_{si}"][idx] = cv
            ent = np.empty(m)
            for j in range(m):
                ent[j] = entropy_bits(np.bincount(fn[st[j]:j + 1]))
            F[f"ent_{si}"][idx] = ent
    return pd.DataFrame(F)


def fit_scorers(Fcal):
    """Robust normalisation parameters and thresholds from the calibration (legitimate-only) stream."""
    norm = {col: robust_center_scale(Fcal[col].values) for col in Fcal.columns}
    sc = {}
    for name, feats in [("P", BEHAV + COSTF), ("P-B", BEHAV)]:
        R = score_sum(Fcal, norm, feats)
        sc[name] = {"feats": feats, "thr": [thresholds_from_scores(R[:, i], PCTS) for i in range(len(SCALES))]}
    # B2: Mahalanobis on behaviour features across scales
    cols = [f"{b}_{i}" for i in range(len(SCALES)) for b in BEHAV]
    X = maha_matrix(Fcal, cols, norm)
    mu = X.mean(0); cov = np.cov(X, rowvar=False) + 1e-6 * np.eye(X.shape[1])
    inv = np.linalg.pinv(cov)
    D = maha(X, mu, inv)
    sc["B2"] = {"cols": cols, "mu": mu, "inv": inv, "thr": thresholds_from_scores(D, PCTS)}
    sc["B3"] = {"thr": thresholds_from_scores(ewma_client(Fcal, norm, CAL_CODES), PCTS)}
    return norm, sc


LAMBDA = 0.2
CAL_CODES = None


def ewma_client(F, norm, codes):
    """B3: per-client EWMA (lambda = 0.2) over its own events of the 30-minute cost z-score [38], [39]."""
    med, s = norm["cost_1"]
    z = (F["cost_1"].values - med) / s
    out = np.zeros(len(z)); acc = {}
    for i, (c, v) in enumerate(zip(codes, z)):
        a = LAMBDA * v + (1 - LAMBDA) * acc.get(c, 0.0)
        acc[c] = a; out[i] = a
    return out


def score_sum(F, norm, feats):
    """R_{k,w}: mean of the positive, direction-adjusted robust z-scores (equal weights), per scale."""
    out = np.zeros((len(F), len(SCALES)))
    for si in range(len(SCALES)):
        zs = []
        for f in feats:
            col = f"{f}_{si}"
            med, s = norm[col]
            z = DIRECTION[f] * (F[col].values - med) / s
            zs.append(np.clip(z, 0, None))
        Z = np.vstack(zs)
        out[:, si] = np.nanmean(np.where(np.isnan(Z), np.nan, Z), axis=0)
    return np.nan_to_num(out, nan=0.0)


def maha_matrix(F, cols, norm):
    X = np.empty((len(F), len(cols)))
    for j, col in enumerate(cols):
        v = F[col].values.copy()
        v[np.isnan(v)] = norm[col][0]
        X[:, j] = np.log1p(np.maximum(v, 0))
    return X


def maha(X, mu, inv):
    D = X - mu
    return np.einsum("ij,jk,ik->i", D, inv, D)


def detector_levels(name, F, norm, sc, codes=None):
    if name == "B3":
        e = ewma_client(F, norm, codes); thr = sc["B3"]["thr"]
        return np.select([e >= thr[2], e >= thr[1], e >= thr[0]], [3, 2, 1], 0)
    if name in ("P", "P-B"):
        R = score_sum(F, norm, sc[name]["feats"])
        lv = np.zeros(len(F), int)
        for si in range(len(SCALES)):
            thr = sc[name]["thr"][si]
            lv = np.maximum(lv, np.select([R[:, si] >= thr[2], R[:, si] >= thr[1], R[:, si] >= thr[0]], [3, 2, 1], 0))
        return lv
    b = sc["B2"]
    D = maha(maha_matrix(F, b["cols"], norm), b["mu"], b["inv"])
    thr = b["thr"]
    return np.select([D >= thr[2], D >= thr[1], D >= thr[0]], [3, 2, 1], 0)


# -------------------------------------------------------------- policies
def run_graduated(S, levels, throttle_cap):
    n = len(S["t"]); allow = np.ones(n, bool); lvl_out = np.zeros(n, int)
    states = defaultdict(ClientState); first_seen = {}; allowed_q = defaultdict(deque)
    for i in range(n):
        t = S["t"][i]; c = S["c"][i]
        first_seen.setdefault(c, t)
        st = states[c]
        L = st.update(t, int(levels[i]), history_ok=(t - first_seen[c] >= HISTORY_OK))
        lvl_out[i] = L
        q = allowed_q[c]
        while q and q[0] <= t - THROTTLE_WIN:
            q.popleft()
        if L == 3:
            allow[i] = False
        elif L == 2 and len(q) >= throttle_cap:
            allow[i] = False
        if allow[i]:
            q.append(t)
    return allow, lvl_out


def run_rate_limit(S, per_client, global_limit):
    n = len(S["t"]); allow = np.ones(n, bool)
    q = defaultdict(deque); gq = deque()
    for i in range(n):
        t = S["t"][i]; c = S["c"][i]
        cq = q[c]
        while cq and cq[0] <= t - THROTTLE_WIN:
            cq.popleft()
        while gq and gq[0] <= t - 60.0:
            gq.popleft()
        if len(cq) >= per_client or len(gq) >= global_limit:
            allow[i] = False
        else:
            cq.append(t); gq.append(t)
    return allow, (~allow).astype(int) * 2


# -------------------------------------------------------------- measures
def measures(S, allow, lvl):
    y = S["y"]; c = S["c"]; t = S["t"]; cost = S["cost"]
    att = y == 1
    res = {"attack_cost_R0": cost[att].sum(), "attack_cost": cost[att & allow].sum(),
           "legit_requests": int((~att).sum()), "legit_blocked": int((~att & ~allow).sum())}
    res["cost_saved"] = res["attack_cost_R0"] - res["attack_cost"]
    res["legit_blocked_pct"] = 100.0 * res["legit_blocked"] / max(res["legit_requests"], 1)
    flagged = lvl >= 2
    df = pd.DataFrame({"c": c, "t": t, "y": y, "flag": flagged})
    g = df.groupby("c").agg(y=("y", "first"), t0=("t", "min"))
    first_flag = df[df.flag].groupby("c").t.min()
    g["tf"] = first_flag
    att_c = g[g.y == 1]; leg_c = g[g.y == 0]
    res["attackers"] = len(att_c)
    res["detection_rate"] = float(att_c.tf.notna().mean()) if len(att_c) else np.nan
    ttd = (att_c.tf - att_c.t0).dropna() / 60.0
    res["ttd_median_min"] = float(ttd.median()) if len(ttd) else np.nan
    res["legit_clients"] = len(leg_c)
    res["false_alarm_clients"] = int(leg_c.tf.notna().sum())
    res["false_alarm_rate_pct"] = 100.0 * res["false_alarm_clients"] / max(len(leg_c), 1)
    return res


# -------------------------------------------------------------- main loop
R_LEVELS = [9, 18, 36, 72, None]
K_LEVELS = [10, 50, 100]
TARGETS = ["all", "expensive"]
if os.environ.get("SMOKE"):
    R_LEVELS = [18, None]; K_LEVELS = [50]; TARGETS = ["all"]

rows = []
t_start = time.time()
for seed in range(N_SEEDS):
    rng = np.random.default_rng(1000 + seed)
    cal_ips = set(rng.choice(legit_ips, size=len(legit_ips) // 2, replace=False))
    leg_cal = LEG[LEG.IP.isin(cal_ips)][["t", "IP", "FunctionId", "cost"]].assign(label=0)
    leg_test = LEG[~LEG.IP.isin(cal_ips)][["t", "IP", "FunctionId", "cost"]].assign(label=0)
    Scal = to_stream(leg_cal)
    Fcal = compute_features(Scal)
    CAL_CODES = Scal["c"]
    norm, sc = fit_scorers(Fcal)
    n300 = Fcal["n_0"].values
    throttle_cap = int(np.ceil(np.percentile(n300, 95)))
    # B1 limits from calibration: per-client count in 5 min and global count per minute
    gcount = pd.Series(1, index=pd.to_datetime(Scal["t"], unit="s")).rolling("60s").sum().values
    b1 = {"B1": (int(np.ceil(n300.max() * 1.2)), int(np.ceil(gcount.max() * 1.2))),
          "B1-tight": (int(np.ceil(np.percentile(n300, 99))), int(np.ceil(np.percentile(gcount, 99.9)))),
          "B1-loose": (int(np.ceil(n300.max() * 1.5)), int(np.ceil(gcount.max() * 1.5)))}
    for target in TARGETS:
        for k in K_LEVELS:
            for r in R_LEVELS:
                srng = np.random.default_rng(zlib.crc32(f'{seed}|{target}|{k}|{r}'.encode()))
                att = build_attack(srng, r, k, target)
                S = to_stream(pd.concat([leg_test, att], ignore_index=True))
                t_f = time.process_time()
                F = compute_features(S)
                feat_cpu = time.process_time() - t_f
                base = {"seed": seed, "target": target, "k": k, "r": "native" if r is None else r,
                        "memory_mb": MEM_MB, "throttle_cap": throttle_cap}
                for dname in ["R0", "B1", "B1-tight", "B1-loose", "B2", "B3", "P", "P-B"]:
                    t_d = time.process_time()
                    if dname == "R0":
                        allow = np.ones(len(S["t"]), bool); lvl = np.zeros(len(S["t"]), int)
                    elif dname.startswith("B1"):
                        allow, lvl = run_rate_limit(S, *b1[dname])
                    else:
                        levels = detector_levels(dname, F, norm, sc, S["c"])
                        allow, lvl = run_graduated(S, levels, throttle_cap)
                    cpu = time.process_time() - t_d + (feat_cpu if dname in ("B2", "B3", "P", "P-B") else 0.0)
                    m = measures(S, allow, lvl)
                    m.update(base, defence=dname, cpu_s=cpu,
                             overhead_usd=(cpu * 1.0 * P_GBS + (WINDOW / 60.0) * P_REQ) if dname != "R0" else 0.0)
                    rows.append(m)
    pd.DataFrame(rows).to_csv(OUTFILE, index=False)
    print(f"seed {seed} done, {time.time()-t_start:.0f}s", flush=True)
print("finished", OUTFILE)
