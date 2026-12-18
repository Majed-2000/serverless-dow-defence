"""Download the public datasets used in the experiments and verify their MD5 checksums.

Usage (from the repository root):
    python src/download_data.py            # Dataset A and Dataset B
    python src/download_data.py --azure2021  # also fetch the Dataset C archive

Dataset A: Ortega-Candel et al. (2024), Denial-of-Wallet dataset, Mendeley Data (doi:10.17632/g8g9vdxyvn).
Dataset B: Azure Functions 2019 trace, Shahrad et al. (USENIX ATC 2020), CC-BY.
Dataset C: Azure Functions 2021 invocation trace, Zhang et al. (SOSP 2021), CC-BY.
The datasets are not redistributed in this repository; this script fetches them from their official sources.
"""
import hashlib, os, shutil, subprocess, sys, zipfile

SOURCES = {
    "data/ortega_dow.csv": (
        "https://data.mendeley.com/public-api/zip/g8g9vdxyvn/download/1",
        "6b71618fda821ea3b03922205f4a2946"),
    "data/azure2019.tar.xz": (
        "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-2019/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz",
        "6483c35bbbe17774376c2992038be5b5"),
}
AZ21 = ("data/azure2021.rar",
        "https://github.com/Azure/AzurePublicDataset/raw/master/data/AzureFunctionsInvocationTraceForTwoWeeksJan2021.rar",
        "7b224a603706b80baccc866970892c4c")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(path, url):
    if os.path.exists(path) and os.path.getsize(path) >= 1000:
        return
    # Mendeley refuses direct file links from scripts, so Dataset A comes from the "download all" archive.
    target = path + ".zip" if "/public-api/zip/" in url else path
    subprocess.run(["wget", "-q", "--user-agent=Mozilla/5.0", "-O", target, url], check=True)
    if target != path:
        with zipfile.ZipFile(target) as z:
            name = next(n for n in z.namelist() if n.endswith(".csv"))
            with z.open(name) as src, open(path, "wb") as dst:
                shutil.copyfileobj(src, dst)
        os.remove(target)


def main():
    os.makedirs("data", exist_ok=True)
    ok = True
    for path, (url, expected) in SOURCES.items():
        fetch(path, url)
        h = md5(path)
        status = "verified" if h == expected else "MISMATCH"
        ok &= h == expected
        print(f"{path:24s} {os.path.getsize(path) / 1e6:7.1f} MB  MD5 {h}  {status}")
    os.makedirs("data/t2019", exist_ok=True)
    subprocess.run(["tar", "-xJf", "data/azure2019.tar.xz", "-C", "data/t2019"], check=True)
    print("Azure 2019 files:", len(os.listdir("data/t2019")))
    if "--azure2021" in sys.argv:
        path, url, expected = AZ21
        fetch(path, url)
        h = md5(path)
        status = "verified" if h == expected else "MISMATCH"
        ok &= h == expected
        print(f"{path:24s} {os.path.getsize(path) / 1e6:7.1f} MB  MD5 {h}  {status}  (run src/azure21_prep.py next)")
    if not ok:
        sys.exit("Checksum mismatch: the downloaded data differ from the data used in the paper.")


if __name__ == "__main__":
    main()
