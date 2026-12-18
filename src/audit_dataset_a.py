"""Audit of dataset A (Ortega-Candel et al., 2024): can it support a valid evaluation?

Checks (i) the time range of each class, (ii) requests per client, (iii) the variability of
request-level features within each function and (iv) random-forest accuracy for different
feature sets under random and IP-grouped cross-validation.
Writes results/audit_*.csv.

Usage (from the repository root): python src/audit_dataset_a.py
"""
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold, cross_val_score

os.makedirs("results", exist_ok=True)
pd.set_option("display.width", 160)

d = pd.read_csv("data/ortega_dow.csv")
d["ts"] = pd.to_datetime(d.timestamp.str.rstrip("Z"), format="ISO8601")
label = {False: "legitimate", True: "attack"}

ranges = d.groupby("bot").agg(first_request=("ts", "min"), last_request=("ts", "max"),
                             requests=("Id", "size"), clients=("IP", "nunique"))
ranges.index = ranges.index.map(label)
print("Time range and size of each class\n", ranges, "\n")
ranges.to_csv("results/audit_time_ranges.csv")

per_ip = d.groupby(["bot", "IP"]).size()
vol = pd.DataFrame({label[b]: per_ip[b].describe(percentiles=[.5, .95])[["50%", "95%", "max"]] for b in (False, True)}).T
vol.columns = ["median", "95th percentile", "maximum"]
print("Requests per client\n", vol.round(0), "\n")
vol.to_csv("results/audit_requests_per_client.csv")

FEAT = ["SubmitTime", "RTT", "InvocationDelay", "ResponseDelay", "FunctionDuration", "ActiveFunctionsAtRequest",
        "ActiveFunctionsAtResponse", "maxcpu", "avgcpu", "p95maxcpu", "vmcorecountbucket", "vmmemorybucket"]
const = pd.Series({f: d.groupby("FunctionId")[f].nunique().max() for f in FEAT},
                  name="max distinct values within a function")
print("Variability of request-level features within each function\n", const.to_frame(), "\n")
const.to_csv("results/audit_feature_variability.csv")
dur = d.groupby("FunctionId").FunctionDuration.first() / 1000
print(f"Function durations: {dur.min():.2f}-{dur.max():.2f} s (ratio {dur.max() / dur.min():.2f})\n")

d["trigger_code"] = d.functionTrigger.astype("category").cat.codes
d["hour_of_day"] = d.ts.dt.hour + d.ts.dt.minute / 60
d["epoch_s"] = d.ts.astype("int64") / 1e9
d["ip_request_count"] = d.groupby("IP").IP.transform("size")
REQ = FEAT + ["FunctionId", "trigger_code"]
sets = {"Request features only": REQ, "Time of day only": ["hour_of_day"],
        "Request features + time of day": REQ + ["hour_of_day"], "Requests per IP only": ["ip_request_count"],
        "Request features + timestamp": REQ + ["epoch_s"]}
y = d.bot.astype(int).values
rows = []
for name, cols in sets.items():
    X = d[cols].values
    rf = lambda: RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=0)
    rows.append([name,
                 100 * cross_val_score(rf(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean(),
                 100 * cross_val_score(rf(), X, y, cv=GroupKFold(5), groups=d.IP.values).mean()])
probe = pd.DataFrame(rows, columns=["Feature set", "Random 5-fold accuracy (%)",
                                    "IP-grouped 5-fold accuracy (%)"]).set_index("Feature set")
print("Random forest accuracy by feature set; majority-class baseline =", round(100 * y.mean(), 2), "%")
print(probe.round(2))
probe.to_csv("results/audit_probe_accuracy.csv")
