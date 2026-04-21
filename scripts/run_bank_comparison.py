from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_variant(name: str, extra_args: list[str]) -> dict:
    command = [
        sys.executable,
        "scripts/run_openrca_subset.py",
        "--dataset",
        "data/raw/OpenRCA/Bank",
        "--max-cases",
        "10",
        "--max-files-per-modality",
        "6",
        "--sample-rows-per-file",
        "50000",
        "--task-filter",
        "component_reason",
        *extra_args,
    ]
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    metrics = json.loads((PROJECT_ROOT / "outputs" / "metrics" / "Bank_subset_metrics.json").read_text())
    metrics["model"] = name
    return metrics


def main() -> None:
    baseline = run_variant("Telemetry-only RCA baseline", ["--disable-knowledge"])
    hybrid = run_variant("HybridRCA-Agent with fault knowledge", [])

    comparison = pd.DataFrame([baseline, hybrid])
    output_path = PROJECT_ROOT / "outputs" / "metrics" / "bank_baseline_vs_hybrid.csv"
    comparison.to_csv(output_path, index=False)
    print(comparison)
    print(f"Saved comparison to {output_path}")


if __name__ == "__main__":
    main()
