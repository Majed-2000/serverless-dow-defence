"""Download the public datasets used in the experiments and verify their MD5 checksums.

Usage (from the repository root):
    python src/download_data.py            # Dataset A and Dataset B
    python src/download_data.py --azure2021  # also fetch the Dataset C archive

Dataset A: Ortega-Candel et al. (2024), Denial-of-Wallet dataset, Mendeley Data (doi:10.17632/g8g9vdxyvn).
Dataset B: Azure Functions 2019 trace, Shahrad et al. (USENIX ATC 2020), CC-BY.
Dataset C: Azure Functions 2021 invocation trace, Zhang et al. (SOSP 2021), CC-BY.
The datasets are not redistributed in this repository; this script fetches them from their official sources.
"""
import hashlib, os, subprocess, sys

SOURCES = {
    "data/ortega_dow.csv": (
        "https://data.mendeley.com/public-files/datasets/g8g9vdxyvn/files/5505332d-8e1c-43df-a2b4-3e43d951f3d7/file_downloaded",
        "6b71618fda821ea3b03922205f4a2946"),
    "data/azure2019.tar.xz": (
        "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-2019/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz",
        "6483c35bbbe17774376c2992038be5b5"),
}
AZ21 = ("data/azure2021.rar",
        "https://github.com/Azure/AzurePublicDataset/raw/master/data/AzureFunctionsInvocationTraceForTwoWeeksJan2021.rar")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(path, url):
    if not os.path.exists(path) or os.path.getsize(path) < 1000:
        subprocess.run(["wget", "-q", "--user-agent=Mozilla/5.0", "-O", path, url], check=True)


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
        fetch(*AZ21)
        print(f"{AZ21[0]:24s} {os.path.getsize(AZ21[0]) / 1e6:7.1f} MB  (run src/azure21_prep.py next)")
    if not ok:
        sys.exit("Checksum mismatch: the downloaded data differ from the data used in the paper.")


if __name__ == "__main__":
    main()
