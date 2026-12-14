import numpy as np
from itertools import product
import pandas as pd
import matplotlib.pyplot as plt

from time import perf_counter
from src.random_forest import RandomForestFromScratch


if __name__ == "__main__":

    horizon = 24
    delta = pd.Timedelta(hours=horizon)

    dataset = pd.read_csv(
        "data/meteo_daten/meteo_kloten_processed_just_temp.csv",
        index_col="reference_timestamp",
        parse_dates=True
    ).sort_index()

    # 1. Chronological train-validation split
    # val_start = pd.Timestamp("2024-01-01", tz="UTC")
    # test_start = pd.Timestamp("2025-01-01", tz="UTC")

    # train = dataset.loc[
    #     dataset.index + delta < val_start
    # ]

    # val = dataset.loc[
    #     (dataset.index >= val_start)
    #     & (dataset.index + delta < test_start)
    # ]
    train_end = pd.Timestamp("2025-01-01", tz="UTC")
    test_start = pd.Timestamp("2025-01-01", tz="UTC")
    test_end = pd.Timestamp("2026-01-01", tz="UTC")

    train = dataset.loc[
        dataset.index + delta < train_end
    ]

    test = dataset.loc[
        (dataset.index >= test_start)
        & (dataset.index + delta < test_end)
    ]

    # 2. Construct feature matrices and target vectors
    X_train = train.drop(columns="target").to_numpy()
    y_train = train["target"].to_numpy()

    # X_val = val.drop(columns="target").to_numpy()
    # y_val = val["target"].to_numpy()
    X_test = test.drop(columns="target").to_numpy()
    y_test = test["target"].to_numpy()


    # 3. Block lengths following Goehry et al.
    block_lengths = [1, 240]
    seeds = list(range(5))

    results = []

    # 4. Persistence baseline
    baseline_rmse = np.sqrt(
        np.mean((y_test - test["lag_0"].to_numpy())**2)
    )

    print(f"Persistence RMSE: {baseline_rmse:.4f}")

   # 5. Optimize block length over multiple seeds
    for block_length, seed in product(block_lengths, seeds):

        start = perf_counter()

        forest = RandomForestFromScratch(
            n_trees=100,
            max_features=4,
            min_samples_split=150,
            seed=seed,
            n_jobs=-1,
            block_length=block_length
        )

        forest.fit(X_train, y_train, timestamps=train.index)

        predictions = forest.predict(X_test)

        rmse = np.sqrt(
            np.mean((y_test - predictions)**2)
        )

        improvement = 100 * (
            1 - rmse / baseline_rmse
        )

        elapsed = perf_counter() - start

        results.append({
            "block_length": block_length,
            "seed": seed,
            "rmse": rmse,
            "improvement": improvement,
            "runtime": elapsed
        })

        print(
            f"Block length: {block_length:3d} | "
            f"Seed: {seed:2d} | "
            f"RMSE: {rmse:.6f} | "
            f"Improvement: {improvement:.2f}% | "
            f"Time: {elapsed:.1f}s",
            flush=True
        )

    # 6. Aggregate results across seeds
    results = pd.DataFrame(results)

    summary = results.groupby("block_length")["rmse"].agg(
        ["mean", "std", "min", "max"]
    )

    # 7. Standard random forest reference
    standard_rf_rmse = summary.loc[1, "mean"]

    summary["improvement_over_standard_rf"] = 100 * (
        1 - summary["mean"] / standard_rf_rmse
    )

    summary["improvement_over_persistence"] = 100 * (
        1 - summary["mean"] / baseline_rmse
    )

    print("\nResults by block length:")
    print(summary.round(4).to_string())

    # 8. Plot results
    plt.figure(figsize=(12, 6))

    plt.errorbar(
        summary.index,
        summary["mean"],
        yerr=summary["std"],
        marker="o",
        capsize=4,
        label="Moving block RF"
    )

    plt.axhline(
        standard_rf_rmse,
        linestyle="--",
        color="red",
        label="Standard RF"
    )

    plt.axhline(
        baseline_rmse,
        linestyle="--",
        color="black",
        label="Persistence"
    )

    plt.xlabel("Block length (hours)")
    plt.ylabel("Test RMSE (°C)")
    plt.title("forecasting performance")
    plt.xticks(block_lengths)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()