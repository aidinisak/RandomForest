import pandas as pd


def create_dataset(path, horizon=24):

    # Load raw data
    df = pd.read_csv(path)

    # Convert timestamps
    df["reference_timestamp"] = pd.to_datetime(
        df["reference_timestamp"],
        format="%d.%m.%Y %H:%M",
        utc=True
    )

    df = df.sort_values("reference_timestamp")
    df = df.set_index("reference_timestamp")
    df = df.asfreq("h")

    # Select relevant meteorological variables
    temperature = pd.to_numeric(df["tre200h0"], errors="coerce")
    humidity = pd.to_numeric(df["ure200h0"], errors="coerce")
    pressure = pd.to_numeric(df["prestah0"], errors="coerce")
    wind_speed = pd.to_numeric(df["fkl010h0"], errors="coerce")

    # Target temperature
    frame = pd.DataFrame({
        "target": temperature.shift(-horizon)
    })

    # Temperature features
    temperature_lags = [0, 24]

    for lag in temperature_lags:
        frame[f"lag_{lag}"] = temperature.shift(lag)

    frame["humidity"] = humidity
    frame["pressure"] = pressure
    frame["wind_speed"] = wind_speed

    # Calendar features at target timestamp
    target_time = df.index + pd.Timedelta(hours=horizon)

    frame["hour"] = target_time.hour
    frame["day_of_year"] = target_time.dayofyear

    # Remove incomplete observations
    return frame.dropna()


if __name__ == "__main__":

    dataset = create_dataset(
        "data/meteo_daten/meteo_kloten_raw.csv",
        horizon=24
    )

    dataset.to_csv("data/meteo_daten/meteo_kloten_processed_just_temp.csv")