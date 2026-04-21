# Dataset and Run Guide

## Dataset

Use the official OpenRCA dataset from Microsoft:

https://github.com/microsoft/OpenRCA

## Exact Dataset Download Link

Open this link in Chrome:

https://drive.google.com/drive/folders/1wGiEnu4OkWrjPxfx5ZTROnU37-5UDoPM?usp=drive_link

This is the same Google Drive link given in the official OpenRCA repository.

The full dataset is large. The OpenRCA repository recommends at least 80 GB storage and 32 GB memory.

## What You Need To Download

First try to download only one system/dataset, preferably:

```text
Bank
```

If the Drive folder shows multiple folders/files, look for names like:

```text
Bank
Telecom
Market
```

or zipped versions of those names.

For our first experiment, download **Bank** only if possible. Do not download the full dataset unless Google Drive does not allow separate download.

Place the downloaded and extracted dataset here:

```text
RCA_Capstone_Final/data/raw/OpenRCA/
```

Expected structure:

```text
data/raw/OpenRCA/
├── Bank/
│   ├── query.csv
│   ├── record.csv
│   └── telemetry/
├── Market/
│   ├── cloudbed-1/
│   └── cloudbed-2/
└── Telecom/
    ├── query.csv
    ├── record.csv
    └── telemetry/
```

## Local Demo

The project includes a small demo that runs without downloading the full dataset:

```bash
cd "/Users/sanjay/Documents/New project/RCA_Capstone_Final"
python3 scripts/run_demo.py
python3 scripts/run_comparison_demo.py
```

## Supercomputer Setup

Recommended steps:

```bash
cd RCA_Capstone_Final
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If FAISS installation fails on the cluster, continue with the current TF-IDF retrieval version. The pipeline will still run.

## First Full Experiment Recommendation

Do not start with all 68 GB. Start with one system:

```text
Bank
```

Then run a subset experiment with 10-20 failure cases. After verifying the pipeline, scale to Market and Telecom.

## If You Cannot See the Files in Google Drive

Try these options:

1. Make sure you are logged into Google Drive in Chrome.
2. Open the link again: https://drive.google.com/drive/folders/1wGiEnu4OkWrjPxfx5ZTROnU37-5UDoPM?usp=drive_link
3. If it shows a permission screen, request access or tell me exactly what message appears.
4. If it shows only one large folder, right-click the **Bank** folder if visible and choose **Download**.
5. If only a full download is possible, pause and tell me before downloading. We may choose another dataset/paper path to avoid wasting time.

## What To Tell Me After Downloading

Tell me the exact folder path where the files are placed. The best final path is:

```text
/Users/sanjay/Documents/New project/RCA_Capstone_Final/data/raw/OpenRCA/Bank/
```

Inside `Bank`, I should be able to see:

```text
query.csv
record.csv
telemetry/
```
