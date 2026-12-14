import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/meteo_daten/meteo_kloten_raw.csv")

df["reference_timestamp"] = pd.to_datetime(
    df["reference_timestamp"],
    format="%d.%m.%Y %H:%M"
)

df = df.set_index("reference_timestamp")

temperature = df["tre200h0"]

# Daily average temperatures
daily = temperature.resample("D").mean()

plt.figure(figsize=(12, 4))
plt.plot(daily)
plt.title("Zürich-Kloten: Daily Temperature (2020–2025)")
plt.ylabel("Temperature (°C)")
plt.xlabel("Date")
plt.grid(alpha=0.3)
plt.show()

# Two weeks of hourly temperatures
hourly = temperature.loc["2025-07-01":"2025-07-14"]

plt.figure(figsize=(12, 4))
plt.plot(hourly)
plt.title("Zürich-Kloten: Hourly Temperature")
plt.ylabel("Temperature (°C)")
plt.xlabel("Date")
plt.grid(alpha=0.3)
plt.show()

# Select the overlapping period
daily_comparison = daily.loc["2025-01-01":"2026-01-01"]

plt.figure(figsize=(14, 5))
plt.plot(daily_comparison.index, daily_comparison.values, color="red")

plt.title("Zürich-Kloten: Daily Mean Temperature")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.ylim(-10, 40)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
