"""Prepare dataset C (Azure Functions 2021 invocation trace, Zhang et al., SOSP 2021).

Extracts data/azure2021.rar (downloaded by `python src/download_data.py --azure2021`) and writes
data/azure2021.parquet with the columns app, func, end_timestamp, duration (seconds), which is the
input expected by `python src/azure_exp.py az21`.
The archive is RAR5, which some 7-Zip builds cannot open. The script uses the Python
wrapper of the official UnRAR library (`pip install unrar-cffi`) and falls back to the
`unrar` or `7z` command-line tools.
"""
import glob, os, shutil, subprocess
import pandas as pd

RAR = "data/azure2021.rar"
OUT_DIR = "data/t2021"
OUT = os.environ.get("AZ21_PATH", "data/azure2021.parquet")

os.makedirs(OUT_DIR, exist_ok=True)
try:
    from unrar.cffi import rarfile  # pip install unrar-cffi
    rf = rarfile.RarFile(RAR)  # this class is not a context manager
    for name in rf.namelist():
        if name.endswith((".txt", ".csv")):
            target = os.path.join(OUT_DIR, os.path.basename(name))
            with open(target, "wb") as out:
                out.write(rf.read(name))
    extracted = True
except ImportError:
    extracted = False
if extracted:
    pass
elif shutil.which("unrar"):
    subprocess.run(["unrar", "x", "-o+", "-idq", RAR, OUT_DIR + "/"], check=True)
elif shutil.which("7z"):
    subprocess.run(["7z", "x", "-y", f"-o{OUT_DIR}", RAR], check=True, stdout=subprocess.DEVNULL)
else:
    raise SystemExit("Install unrar-cffi (pip install unrar-cffi), unrar or 7z to extract the Azure 2021 archive.")

files = [f for f in glob.glob(f"{OUT_DIR}/**/*", recursive=True) if f.endswith((".txt", ".csv"))]
if not files:
    raise SystemExit(f"No trace file found in {OUT_DIR}")
d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
d = d[["app", "func", "end_timestamp", "duration"]]
d.to_parquet(OUT, index=False)
print(f"saved {OUT}: {len(d):,} invocations, {d.app.nunique():,} applications")
