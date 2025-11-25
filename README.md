# PV Snow Cover Analysis - Refactored Code Structure

This project analyzes PV (photovoltaic) power generation and detects snow-cover periods using machine learning and fuzzy inference systems.

## Project Structure

```
Bachelorarbeit/
├── Data/                              # Raw data files
├── Notebooks/
│   ├── EDA.ipynb                      # Original exploratory analysis (legacy)
│   ├── model.ipynb                    # Simplified workflow using modules
│   └── eda_outputs/                   # Generated outputs
├── src/                               # Refactored Python modules
│   ├── data/                          # Data loading and preprocessing
│   │   ├── __init__.py
│   │   ├── data_loader.py            # PV data loading utilities
│   │   └── weather_api.py            # Open-Meteo API integration
│   ├── features/                      # Feature engineering
│   │   ├── __init__.py
│   │   └── feature_engineering.py    # PV-weather merging, time features
│   ├── models/                        # Machine learning models
│   │   ├── __init__.py
│   │   ├── power_models.py           # Clear-sky and snow-cover models
│   │   ├── snow_detection.py         # Snow detection algorithms
│   │   └── fuzzy_system.py           # Fuzzy inference system
│   ├── evaluation/                    # Model evaluation
│   │   ├── __init__.py
│   │   └── metrics.py                # Performance metrics
│   └── visualization/                 # Plotting utilities
│       ├── __init__.py
│       └── plots.py                  # Visualization functions
└── README.md                          # This file
```

## Key Modules

### 1. Data Module (`src/data/`)

**`data_loader.py`**
- `load_pv_data()`: Load PV data from parquet with datetime handling
- `regularize_timeseries()`: Reindex to regular intervals
- `calculate_coverage()`: Calculate data coverage statistics
- `resample_to_hourly()`: Downsample to hourly frequency

**`weather_api.py`**
- `fetch_weather_data()`: Fetch hourly weather from Open-Meteo API
- `get_default_weather_variables()`: Get standard weather variables list

### 2. Features Module (`src/features/`)

**`feature_engineering.py`**
- `merge_pv_weather()`: Merge PV and weather data, create snow labels
- `add_time_features()`: Add hour, day-of-week, month features
- `calculate_capacity_factor()`: Calculate daily capacity factor
- `add_meta_features()`: Create features for fuzzy inference system

### 3. Models Module (`src/models/`)

**`power_models.py`**
- `ClearSkyModel`: Gradient Boosting model for clear-sky prediction
  - `.train()`: Train on snow-free hours
  - `.predict()`: Predict clear-sky power
  - `.save()` / `.load()`: Model persistence

- `SnowCoverModel`: Huber regression for snow-cover prediction
  - `.train()`: Train on labeled snow-cover hours
  - `.predict()`: Predict snow-cover power
  - `.save()` / `.load()`: Model persistence

**`snow_detection.py`**
- `SnowDetector`: Detect snow-cover periods with multiple criteria
  - `.detect()`: Apply detection algorithm
  - `.compute_epsilon_by_month()`: Calculate monthly thresholds
  - `.enforce_persistence()`: Enforce minimum consecutive hours

- `load_manual_snow_days()`: Load manually curated snow days
- `apply_manual_labels()`: Apply manual labels to dataframe

**`fuzzy_system.py`**
- `FuzzySnowInference`: Fuzzy Mamdani inference system
  - `.predict()`: Compute snow probabilities
  - `.create_hybrid_predictions()`: Create hybrid predictions
  - `.save()` / `.load()`: System persistence

### 4. Evaluation Module (`src/evaluation/`)

**`metrics.py`**
- `evaluate_regression()`: Calculate RMSE, MAE, R², MAPE
- `evaluate_classification()`: Calculate accuracy, precision, recall, F1
- `compare_models()`: Side-by-side model comparison
- `print_evaluation_report()`: Formatted performance report

### 5. Visualization Module (`src/visualization/`)

**`plots.py`**
- `plot_timeseries()`: Simple timeseries plot
- `plot_histogram()`: Distribution histogram
- `plot_daily_profile()`: Hour-of-day profile
- `plot_snow_day_audit()`: Detailed audit for single snow day
- `save_audit_pdf()`: Multi-page PDF with snow day audits
- `plot_fuzzy_analysis()`: Fuzzy inference analysis plots

## Usage Example

```python
# Import modules
from data import load_pv_data, fetch_weather_data
from features import merge_pv_weather
from models import ClearSkyModel, SnowCoverModel, FuzzySnowInference
from evaluation import compare_models
from visualization import plot_snow_day_audit

# Load data
df_pv = load_pv_data("Data/ewn-pv_laenderpark-r15min-v1.parquet")
wx = fetch_weather_data(lat=46.96, lon=8.39, start_date="2019-01-01", end_date="2025-06-24")

# Merge
dfm_base, SNF_d, SND_d = merge_pv_weather(df_pv, wx)

# Train clear-sky model
clear_model = ClearSkyModel()
clear_model.train(dfm_base)
clear_model.save("models/clear_sky.joblib")

# Train snow-cover model
snow_model = SnowCoverModel()
snow_model.train(snow_cover_data)
snow_model.save("models/snow_cover.joblib")

# Fuzzy inference
fuzzy = FuzzySnowInference()
probabilities = fuzzy.predict(snow_df_meta)

# Evaluate
comparison = compare_models(y_true, y_pred_baseline, y_pred_hybrid)
```

## Migration from Old Notebook

The original `EDA.ipynb` contained all code in a single notebook. The refactored structure:

1. **Separates concerns**: Data, features, models, evaluation, visualization
2. **Enables reuse**: Import and call functions instead of re-running cells
3. **Improves testing**: Each module can be tested independently
4. **Simplifies workflow**: See `model.ipynb` for streamlined analysis

## Next Steps

1. **Use the new workflow**: Open `Notebooks/model.ipynb` and run with imports
2. **Keep old notebook**: `EDA.ipynb` remains for reference
3. **Extend modules**: Add new models or features in appropriate modules
4. **Write tests**: Add unit tests in `tests/` directory (recommended)

## Dependencies

```
pandas
numpy
matplotlib
scikit-learn
scikit-fuzzy
openmeteo-requests
requests-cache
retry-requests
joblib
```

Install with: `pip install -r requirements.txt` (create this file with dependencies)
