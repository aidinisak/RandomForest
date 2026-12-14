import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor


if __name__ == "__main__":

    horizon = 24

    dataset = pd.read_csv(
        "data/meteo_daten/meteo_kloten_processed_just_temp.csv",
        index_col="reference_timestamp",
        parse_dates=True
    ).sort_index()

    # 1. Chronological train-test split
    train_end = pd.Timestamp("2024-01-01", tz="UTC")
    test_start = pd.Timestamp("2024-01-01", tz="UTC")
    test_end = pd.Timestamp("2025-01-01", tz="UTC")

    train = dataset.loc[
        dataset.index + pd.Timedelta(hours=horizon) < train_end
    ]

    test = dataset.loc[(dataset.index >= test_start)
        & (dataset.index + pd.Timedelta(hours=horizon) < test_end)]

    # 2. Construct feature matrices and target vectors
    X_train = train.drop(columns="target").to_numpy()
    y_train = train["target"].to_numpy()

    X_test = test.drop(columns="target").to_numpy()
    y_test = test["target"].to_numpy()

    # 3. Configure the random forest
    forest = RandomForestRegressor(
        n_estimators=100,
        criterion="squared_error",
        max_features=4,
        min_samples_split=150,
        min_samples_leaf=1,
        max_depth=None,
        bootstrap=True,
        max_samples=None,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    # 4. Train the random forest
    forest.fit(X_train, y_train)

    # 5. Predict temperatures on the test set
    predictions = forest.predict(X_test)

    # 6. Store actual and forecasted temperatures
    results = pd.DataFrame({
        "actual": y_test,
        "forecast": predictions
    }, index=test.index + pd.Timedelta(hours=horizon))

    print(results.head(20))

    # 7. Evaluate forecasting performance
    baseline_predictions = test["lag_0"].to_numpy()

    baseline_rmse = np.sqrt(
        np.mean((y_test - baseline_predictions)**2)
    )

    rmse = np.sqrt(
        np.mean((y_test - predictions)**2)
    )

    improvement = 100 * (1 - rmse / baseline_rmse)

    print(f"Sklearn Random Forest RMSE: {rmse:.4f}")
    print(f"Persistence RMSE:           {baseline_rmse:.4f}")
    print(f"RMSE improvement:           {improvement:.2f}%")

    # 8. Plot actual and forecasted temperatures
    results_week = results.loc["2024-07-01":"2024-07-10"]

    plt.figure(figsize=(14, 5))

    plt.plot(
        results_week.index,
        results_week["actual"],
        label="Actual"
    )

    plt.plot(
        results_week.index,
        results_week["forecast"],
        label="Forecast (sklearn)"
    )

    plt.xlabel("Date")
    plt.ylabel("Temperature (°C)")
    plt.title(f"{horizon}-hour-ahead temperature forecast")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()