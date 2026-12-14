import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from itertools import product
from time import perf_counter


if __name__ == "__main__":

    horizon = 24
    delta = pd.Timedelta(hours=horizon)

    dataset = pd.read_csv(
        "data/meteo_daten/meteo_kloten_processed_just_temp.csv",
        index_col="reference_timestamp",
        parse_dates=True
    ).sort_index()

    # 1. Chronological split
    val_start = pd.Timestamp("2024-01-01", tz="UTC")
    test_start = pd.Timestamp("2025-01-01", tz="UTC")

    train = dataset.loc[
        dataset.index + delta < val_start
    ]

    val = dataset.loc[
        (dataset.index >= val_start)
        & (dataset.index + delta < test_start)
    ]

    # 2. Construct training and validation data
    X_train = train.drop(columns="target").to_numpy()
    y_train = train["target"].to_numpy()

    X_val = val.drop(columns="target").to_numpy()
    y_val = val["target"].to_numpy()

    m = X_train.shape[1]

    # 3. Define hyperparameter grid
    feature_values = sorted(set(
        min(k, m) for k in [1, 2, 4, 8, 16, m]
    ))

    split_values = [5, 20, 50, 75, 100, 150, 200, 500]

    tree_values = [25, 50, 100, 200, 300, 500]

    results = []

    # 4. Persistence baseline
    baseline_rmse = np.sqrt(
        np.mean((y_val - val["lag_0"].to_numpy())**2)
    )

    print(f"Number of predictors: {m}")
    print(f"Persistence RMSE: {baseline_rmse:.4f}")

    total_configs = (
        len(feature_values)
        * len(split_values)
        * len(tree_values)
    )
    counter = 0

    # 5. Grid search
    for max_features, min_samples_split in product(
        feature_values, split_values
    ):

        forest = RandomForestRegressor(
            n_estimators=tree_values[0],
            criterion="squared_error",
            max_features=max_features,
            min_samples_split=min_samples_split,
            min_samples_leaf=1,
            max_depth=None,
            bootstrap=True,
            random_state=42,
            warm_start=True, # allows adding more trees to the existing forest
            n_jobs=-1 # takes all available CPU cores
        )

        start = perf_counter()

        for n_trees in tree_values:

            forest.set_params(n_estimators=n_trees)

            forest.fit(X_train, y_train)

            predictions = forest.predict(X_val)

            rmse = np.sqrt(
                np.mean((y_val - predictions)**2)
            )

            improvement = 100 * (
                1 - rmse / baseline_rmse
            )

            elapsed = perf_counter() - start

            results.append({
                "n_trees": n_trees,
                "max_features": max_features,
                "min_samples_split": min_samples_split,
                "rmse": rmse,
                "improvement": improvement,
                "runtime": elapsed
            })

            counter += 1

            print(
                f"[{counter}/{total_configs}] "
                f"Trees: {n_trees:3d} | "
                f"Features: {max_features:2d} | "
                f"Min split: {min_samples_split:4d} | "
                f"RMSE: {rmse:.4f} | "
                f"Improvement: {improvement:.2f}% | "
                f"Time: {elapsed:.1f}s",
                flush=True
            )

        # Save intermediate results
        pd.DataFrame(results).to_csv(
            "sklearn_rf_optimization_results.csv",
            index=False
        )

    # 6. Rank results
    results = pd.DataFrame(results)
    results = results.sort_values("rmse")

    print("\nBest configurations:")
    print(results.head(10).to_string(index=False))

    results.to_csv(
        "sklearn_rf_optimization_results.csv",
        index=False
    )

    # 7. Plot results
    plt.figure(figsize=(10, 6))

    for split in split_values:

        subset = results.loc[
            (results["min_samples_split"] == split)
            & (results["n_trees"] == max(tree_values))
        ].sort_values("max_features")

        plt.plot(
            subset["max_features"],
            subset["rmse"],
            marker="o",
            label=f"Min split = {split}"
        )

    plt.axhline(
        baseline_rmse,
        linestyle="--",
        color="black",
        label="Persistence"
    )

    plt.xlabel("Number of candidate features")
    plt.ylabel("Validation RMSE (°C)")
    plt.title(f"Random forest hyperparameter optimization "
              f"({max(tree_values)} trees)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()