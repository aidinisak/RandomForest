
import requests
import pandas as pd
from io import BytesIO
from pathlib import Path

# https://data.geo.admin.ch/browser/index.html#/collections/ch.meteoschweiz.ogd-smn/items/klo
# Zurich-Kloten (KLO) hourly weather data
url = (
    f"https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/"
    f"klo/ogd-smn_klo_h_historical_2020-2029.csv"
)

response = requests.get(url, timeout=60)
response.raise_for_status()

df = pd.read_csv(
    BytesIO(response.content),
    sep=";",
    encoding="latin1"
)

print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())

# Save with the correct station name
Path("data").mkdir(exist_ok=True)
df.to_csv("data/meteo_kloten_raw.csv", index=False)
