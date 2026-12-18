"""Shared pieces for all experiments: price list, cost model, robust statistics,
the graduated response state machine and the paired statistical tests.

Everything here is written to be cited from the report (Chapter 3 / Chapter 4).
"""
import numpy as np
from scipy import stats

# ---------------------------------------------------------------- price list [25]
P_REQ = 0.20 / 1_000_000          # USD per request (AWS Lambda, first tier, us-east-1, x86)
P_GBS = 0.0000166667              # USD per GB-second
PRICE_DATE = "2026-11-03"


def invocation_cost(duration_s, memory_mb, p_req=P_REQ, p_gbs=P_GBS):
    """Equation (1): c_i = p_req + d_i * (m_i / 1024) * p_GBs  (d_i in seconds)."""
    return p_req + np.asarray(duration_s) * (np.asarray(memory_mb) / 1024.0) * p_gbs


# ------------------------------------------------------------- robust statistics
def robust_center_scale(x, floor=1e-9):
    """Median and a robust scale: 1.4826*MAD, falling back to IQR/1.349 and then to
    the standard deviation when the distribution is too concentrated (MAD = 0)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0, 1.0
    med = float(np.median(x))
    s = 1.4826 * float(np.median(np.abs(x - med)))
    if s <= floor:
        q1, q3 = np.percentile(x, [25, 75])
        s = (q3 - q1) / 1.349
    if s <= floor:
        s = float(np.std(x))
    if s <= floor:
        s = 1.0
    return med, s


def entropy_bits(counts):
    c = np.asarray(counts, float)
    c = c[c > 0]
    if c.sum() == 0:
        return 0.0
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


# --------------------------------------------------------- graduated response
LEVEL_NAMES = {0: "Normal", 1: "Monitor", 2: "Throttle", 3: "Block"}


def thresholds_from_scores(scores, pcts=(99.0, 99.5, 99.9)):
    s = np.asarray(scores, float)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return np.array([np.inf, np.inf, np.inf])
    t = np.percentile(s, pcts)
    # strictly increasing thresholds, and never zero (a zero threshold would flag every event)
    eps = 1e-6
    t = np.maximum(t, eps)
    t[1] = max(t[1], t[0] + eps)
    t[2] = max(t[2], t[1] + eps)
    return t


def raw_level(score, thr):
    """Level implied by one score against thresholds (T1, T2, T3)."""
    if score >= thr[2]:
        return 3
    if score >= thr[1]:
        return 2
    if score >= thr[0]:
        return 1
    return 0


class ClientState:
    """Per-client state machine of the graduated response policy (Table 12 of the proposal):
    - level rises immediately to the level implied by the score, except
    - Block (3) requires the top threshold in `confirm` consecutive evaluations and enough history,
    - a level falls by one only after `cooldown` seconds with the score below T1.
    """
    __slots__ = ("level", "above_t3", "last_high", "blocked_until")

    def __init__(self):
        self.level = 0
        self.above_t3 = 0
        self.last_high = -np.inf
        self.blocked_until = -np.inf

    def update(self, t, lvl, history_ok, confirm=2, cooldown=900.0, block_for=900.0):
        if lvl == 3:
            self.above_t3 += 1
        else:
            self.above_t3 = 0
        target = lvl
        if lvl == 3 and not (self.above_t3 >= confirm and history_ok):
            target = 2
        if target >= 1:
            self.last_high = t
        if target > self.level:
            self.level = target
            if target == 3:
                self.blocked_until = t + block_for
        elif target < self.level:
            # decay one step at a time after the cool-down period below T1
            if self.level == 3 and t < self.blocked_until:
                pass
            elif t - self.last_high >= cooldown:
                self.level -= 1
                self.last_high = t
        return self.level


# -------------------------------------------------------------- statistics
def holm(pvals):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


def paired_test(a, b):
    """Wilcoxon signed-rank test (two-sided) on paired runs, with the median paired
    difference and a bootstrap 95% CI of that median. Returns dict."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = a - b
    out = {"n": int(len(d)), "median_diff": float(np.median(d)) if len(d) else np.nan}
    if len(d) == 0 or np.allclose(d, 0):
        out.update(p=1.0, ci_lo=0.0, ci_hi=0.0)
        return out
    try:
        out["p"] = float(stats.wilcoxon(a, b, zero_method="zsplit").pvalue)
    except ValueError:
        out["p"] = 1.0
    rng = np.random.default_rng(12345)
    boots = np.median(rng.choice(d, size=(2000, len(d)), replace=True), axis=1)
    out["ci_lo"], out["ci_hi"] = (float(v) for v in np.percentile(boots, [2.5, 97.5]))
    return out
