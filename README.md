# Random Forests for Time Series Forecasting

This project implements Random Forests from scratch and investigates their application to time series forecasting. In particular, it compares standard Random Forests using classical bootstrap sampling with Random Forests using the moving block bootstrap to account for temporal dependence.

The application considers 24-hour-ahead temperature forecasting using hourly meteorological observations from the MeteoSwiss weather station Zürich-Kloten.

## Installation

Clone the repository, navigate to the project directory and install the required dependencies:

```bash
pip install -r requirements.txt
```

Python 3.10 or newer is required by the source code. The installed dependency versions may require a newer Python version.

## Data

The meteorological data are obtained from the [MeteoSwiss Open Government Data platform](https://data.geo.admin.ch/browser/index.html#/collections/ch.meteoschweiz.ogd-smn/items/klo).

To download and preprocess the data, run the following scripts in order:

```bash
python SwissMeteoData.py
python feature_engineering_meteo_daten.py
```

The predictors include lagged temperature observations, humidity, atmospheric pressure, wind speed and calendar features.

## Implementation

The core implementation is contained in the `src/` directory:

| File | Description |
|---|---|
| `regression_tree.py` | CART regression tree with random feature selection |
| `random_forest.py` | Random Forest implementation with parallel tree training |
| `bootstrap.py` | Classical and moving block bootstrap sampling |

The implementation relies on NumPy for numerical computations and Joblib for parallelisation. Scikit-learn is used separately for benchmarking and hyperparameter optimisation.

## Experiments

| Script | Description |
|---|---|
| `main.py` | Training and evaluation of the implemented Random Forest |
| `optimize_block_length.py` | Comparison of block lengths across multiple random seeds |
| `sklearn_rf.py` | Scikit-learn Random Forest benchmark |
| `sklearn_opt.py` | Hyperparameter optimisation |
| `acf.py` | Sample autocorrelation analysis |
| `Inspect_data.py` | Exploratory data analysis and visualisation |

For example, to run the main forecasting experiment:

```bash
python main.py
```

Forecasting performance is evaluated using the root mean squared error (RMSE) and compared against a persistence baseline. Chronological data splits are used to preserve the temporal ordering of the observations.

## References

- Breiman, L. (2001). Random Forests. *Machine Learning*, 45, 5–32.
- Goehry et al. (2023). Random forests for time series.