# Cost-Aware Detection and Mitigation of Low-Rate Denial-of-Wallet Attacks in Serverless Applications

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Majed-2000/serverless-dow-defence/blob/main/notebooks/reproduce.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25400105.svg)](https://doi.org/10.5281/zenodo.25400105)

Code and experiment harness for the research on low-rate **Denial-of-Wallet (DoW)** attacks against
pay-per-use serverless platforms (Function-as-a-Service). The repository reproduces every table and
figure in the accompanying papers from public data, with fixed seeds and checksum-verified inputs.

**Authors:** Majed Ahmed Hemayatullah and Prof. Sultan Alshamrani
College of Computers and Information Technology, Taif University, Saudi Arabia

## What is in this repository

| Contribution | What it shows | Script |
|---|---|---|
| **Audit of the public DoW dataset** (Dataset A) | The two classes were recorded on different days and never overlap in time; request-level features are constant within each function; time of day or requests per IP alone separate the classes. Accuracies reported on this dataset therefore reflect time and volume, not attack behaviour. | `src/audit_dataset_a.py` |
| **Cost-aware graduated response (P)** | Per-client or per-application scoring on behavioural and cost indicators over three time scales, with a Normal → Monitor → Throttle → Block state machine. | `src/common.py`, `src/ortega_exp.py`, `src/azure_exp.py` |
| **Evaluation in money, on real traffic** | Attack cost saved (USD), legitimate requests blocked, false alarms, time to detection and operating cost, against static rate limits, Mahalanobis and EWMA detectors. | `src/make_tables.py` |

### Defences compared

| Code | Defence |
|---|---|
| R0 | No protection |
| B1, B1-tight, B1-loose | Static per-client and global rate limits (three settings) |
| B2 | Mahalanobis distance on behavioural features |
| B3 | EWMA change detection on the cost signal |
| P-B | Proposed mechanism, behavioural indicators only |
| **P** | **Proposed mechanism, behavioural and cost indicators** |

## Datasets

The datasets are **not redistributed** here; `src/download_data.py` fetches them from their official sources and verifies their MD5 checksums.

| | Dataset | Source | Licence |
|---|---|---|---|
| A | Denial-of-Wallet dataset (Ortega-Candel et al., 2024) | [Mendeley Data, doi:10.17632/g8g9vdxyvn](https://data.mendeley.com/datasets/g8g9vdxyvn) | See source |
| B | Azure Functions 2019 production trace (Shahrad et al., USENIX ATC 2020) | [Azure Public Dataset](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md) | CC-BY |
| C | Azure Functions 2021 invocation trace (Zhang et al., SOSP 2021) | [Azure Public Dataset](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsInvocationTrace2021.md) | CC-BY |

## Quick start

**Google Colab (easiest):** click the badge above, then *Runtime → Run all* (about 20–30 minutes, no input needed).

**Locally (Python 3.10+):**

```bash
git clone https://github.com/Majed-2000/serverless-dow-defence.git
cd serverless-dow-defence
pip install -r requirements.txt

python src/download_data.py              # datasets A and B, checksum-verified
python src/audit_dataset_a.py            # audit of dataset A
python src/ortega_exp.py 10 512 results/ortega_runs.csv   # dataset A, 10 seeds, 512 MB
python src/azure19_prep.py               # select 200 applications from dataset B
python src/azure_exp.py az19 10          # dataset B, 10 seeds
python src/make_tables.py                # tables (CSV) and figure (PNG) in results/
```

Dataset C (optional, needs `pip install unrar-cffi`, or the `unrar` or `7z` tools):

```bash
python src/download_data.py --azure2021
python src/azure21_prep.py
python src/azure_exp.py az21 10
```

All commands are run from the repository root. Outputs go to `results/`.

### Options

| Setting | How | Default |
|---|---|---|
| Number of seeds | first argument of `ortega_exp.py` / second of `azure_exp.py` | 10 |
| Function memory (dataset A) | second argument of `ortega_exp.py` | 512 MB |
| Detection thresholds (percentiles) | environment variable `THR`, e.g. `THR=99.5,99.9,99.99` | `99,99.5,99.9` |
| Quick smoke test (dataset A) | `SMOKE=1` | off |
| Output tag (dataset B/C) | `TAG=_strict` | none |
| Dataset C input file | `AZ21_PATH` | `data/azure2021.parquet` |

## Repository layout

```
src/
  common.py            cost model, robust statistics, graduated-response state machine, statistical tests
  download_data.py     fetches and verifies datasets A, B (and C)
  audit_dataset_a.py   audit of the public DoW dataset
  ortega_exp.py        dataset A: time-aligned replay with thinned low-rate attacks
  azure19_prep.py      dataset B: application selection and preprocessing
  azure21_prep.py      dataset C: extraction to parquet
  azure_exp.py         datasets B and C: injected low-rate attacks on production traffic
  make_tables.py       summary tables and figure
notebooks/
  reproduce.ipynb      end-to-end run on Google Colab
results/               generated outputs (not tracked)
data/                  downloaded datasets (not tracked)
```

## Cost model

The cost of an invocation follows the AWS Lambda price list (us-east-1, x86, first tier, prices as of 2026-11-03):

$$c_i = p_{req} + d_i \cdot \frac{m_i}{1024} \cdot p_{GBs}$$

with $p_{req}$ = USD 0.20 per million requests, $p_{GBs}$ = USD 0.0000166667 per GB-second, $d_i$ the duration in seconds and $m_i$ the allocated memory in MB.

## Citation

If you use this code, please cite it (see [`CITATION.cff`](CITATION.cff)). The papers will be added here once published.

## Licence

Code: [MIT](LICENSE). The datasets keep their original licences.
