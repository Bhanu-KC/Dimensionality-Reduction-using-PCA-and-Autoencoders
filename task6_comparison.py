from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_comparison(results: list[dict], output_dir: Path) -> pd.DataFrame:
    df = pd.DataFrame(results)
    df.to_csv(output_dir / "task6_comparison_metrics.csv", index=False)

    # Compare only methods that have reconstruction metrics.
    metric_df = df.dropna(subset=["reconstruction_mse"]).copy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].bar(metric_df["method"], metric_df["reconstruction_mse"])
    axes[0].set_title("Task 6: Reconstruction MSE")
    axes[0].set_ylabel("MSE (lower is better)")
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(metric_df["method"], metric_df["train_time_sec"])
    axes[1].set_title("Task 6: Training Time")
    axes[1].set_ylabel("Seconds")
    axes[1].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    plt.savefig(output_dir / "task6_comparison_plots.png", dpi=180)
    plt.close(fig)

    with open(output_dir / "task6_analysis.txt", "w", encoding="utf-8") as f:
        f.write("Comparison Summary\n")
        f.write("==================\n")
        if not metric_df.empty:
            best = metric_df.sort_values("reconstruction_mse").iloc[0]
            fastest = metric_df.sort_values("train_time_sec").iloc[0]
            f.write(f"Best reconstruction: {best['method']} (MSE={best['reconstruction_mse']:.6f})\n")
            f.write(f"Fastest training: {fastest['method']} ({fastest['train_time_sec']:.2f}s)\n")
            f.write("\nDetailed table:\n")
            f.write(metric_df.to_string(index=False))

    return df
