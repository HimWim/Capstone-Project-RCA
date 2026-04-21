from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    metrics_path = PROJECT_ROOT / "outputs" / "metrics" / "demo_baseline_vs_hybrid.csv"
    output_dir = PROJECT_ROOT / "outputs" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(metrics_path)
    metric_columns = [
        "component_top1_accuracy",
        "component_top3_accuracy",
        "reason_accuracy",
        "diagnosis_completeness",
    ]

    plot_frame = frame.set_index("model")[metric_columns].T
    ax = plot_frame.plot(kind="bar", figsize=(10, 5), ylim=(0, 1.05), color=["#8c8c8c", "#167a72"])
    ax.set_title("Demo Comparison: Query-only Baseline vs HybridRCA-Agent")
    ax.set_ylabel("Score")
    ax.set_xlabel("Metric")
    ax.legend(title="Model", loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "demo_baseline_vs_hybrid.png", dpi=180)
    print(f"Saved figure to {output_dir / 'demo_baseline_vs_hybrid.png'}")


if __name__ == "__main__":
    main()
