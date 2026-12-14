import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

dataset = pd.read_csv(
    "data/meteo_daten/meteo_kloten_processed_just_temp.csv",
    index_col="reference_timestamp",
    parse_dates=True
)

# Use training data only
test_start = pd.Timestamp("2025-01-01", tz="UTC")

train = dataset.loc[
    dataset.index + pd.Timedelta(hours=24) < test_start
]

# Original temperature observations
z = train["lag_0"].to_numpy()

# Center the observations
z_centered = z - np.mean(z)

# Calculate sample ACF
max_lag = 720 # 30 days * 24 hours

# sample acf from the notes
acf = np.array([
    np.sum(z_centered[:len(z)-k] * z_centered[k:])
    / np.sum(z_centered**2)
    for k in range(max_lag + 1)
])

# Plot
plt.figure(figsize=(12, 5))
plt.plot(range(max_lag + 1), acf)
plt.xticks(range(0, max_lag + 1, 24))
plt.xlabel("Lag (hours)")
plt.ylabel("Autocorrelation")
plt.title("Sample ACF of hourly temperature observations")
plt.grid(alpha=0.3)
plt.show()