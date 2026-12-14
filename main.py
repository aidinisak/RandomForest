from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.random_forest import RandomForestFromScratch


if __name__ == "__main__":

    horizon = 24
    block_length = 240
    max_features = 4

    # Choose the training and testing periods (end dates are exclusive).
    train_start = pd.Timestamp("2020-01-01", tz="UTC")  # None for all earlier data
    train_end = pd.Timestamp("2025-01-01", tz="UTC")
    test_start = pd.Timestamp("2025-01-01", tz="UTC")
    test_end = pd.Timestamp("2026-01-01", tz="UTC")

    path = Path(__file__).resolve().parent / "data/meteo_daten/meteo_kloten_processed_just_temp.csv"
    dataset = pd.read_csv(path)
    dataset["reference_timestamp"] = pd.to_datetime(
        dataset["reference_timestamp"], format="mixed", utc=True
    )
    dataset = dataset.set_index("reference_timestamp").sort_index()
    dataset["target"] = dataset["lag_0"].shift(-horizon)
    dataset = dataset.dropna(subset=["target"])

    # print(
    #     dataset[["lag_0", "target"]].head(30)
    # )

    # print(
    #     "24h target matches:",
    #     np.allclose(
    #         dataset["target"].iloc[:-24],
    #         dataset["lag_0"].shift(-24).iloc[:-24]
    #     )
    # )

    # 1. Chronological train-test split
    target_time = dataset.index + pd.Timedelta(hours=horizon)
    if train_end > test_start:
        raise ValueError("Training cutoff must not be later than test start")

    train_mask = target_time < train_end
    if train_start is not None:
        train_mask &= dataset.index >= train_start

    train = dataset.loc[train_mask]
    test = dataset.loc[(dataset.index >= test_start) & (target_time < test_end)]

    if train.empty or test.empty:
        raise ValueError("Training or test set is empty; check your dates")

    print(f"Training: {len(train)} rows ({train.index.min()} to {train.index.max()})")
    print(f"Test: {len(test)} rows ({test.index.min()} to {test.index.max()})")

    # 2. Construct feature matrices and target vectors
    X_train = train.drop(columns="target").to_numpy(dtype=float) # need to drop target because we want to predict it
    y_train = train["target"].to_numpy(dtype=float)
    X_test = test.drop(columns="target").to_numpy(dtype=float)
    y_test = test["target"].to_numpy(dtype=float)

    # 3. Configure the random forest from scratch
    forest = RandomForestFromScratch(
        n_trees=100,
        max_features=max_features,
        min_samples_split=150,
        block_length=block_length,
        seed=4,
        n_jobs=-1 # take all available CPUs
    )

    # 4. Train the random forest
    forest.fit(X_train, y_train, timestamps=train.index)

    # 5. Predict temperatures on the test set
    predictions = forest.predict(X_test)

    # 6. Store actual and forecasted temperatures
    results = pd.DataFrame({
        "actual": y_test,
        "forecast": predictions
    }, index=test.index + pd.Timedelta(hours=horizon))

    print(results.head(20))

    # 7. Evaluate forecasting performance
    baseline_predictions = test["lag_0"].to_numpy() # our naive forecast is to say weather today is the same as weather in 24h 
    baseline_rmse = np.sqrt(np.mean((y_test - baseline_predictions)**2))
    rmse = np.sqrt(np.mean((y_test - predictions)**2))
    improvement = 100 * (1 - rmse / baseline_rmse)

    print(f"Random Forest RMSE: {rmse:.4f}")
    print(f"Persistence RMSE:   {baseline_rmse:.4f}")
    print(f"RMSE improvement:   {improvement:.2f}%")

    # 8. Plot actual and forecasted temperatures
    results_week = results.loc["2025-07-01":"2025-07-14"]
    if results_week.empty:
        results_week = results.iloc[:240]

    plt.figure(figsize=(14, 5))
    plt.plot(results_week.index, results_week["actual"], label="Actual")
    plt.plot(results_week.index, results_week["forecast"], label="Forecast (from scratch)")
    plt.xlabel("Date")
    plt.ylabel("Temperature (°C)")
    plt.title(f"{horizon}-hour-ahead temperature forecast (block {block_length})")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
