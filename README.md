# PV Snow Cover Analysis - Bachelor Thesis

This project analyzes PV (photovoltaic) power generation and detects snow-cover periods using machine learning and fuzzy inference systems. The core contribution is a **fuzzy rule-based system** for predicting snow adhesion on PV panels, with comprehensive rule set optimization and benchmarking.

## Project Structure

```
Bachelorarbeit/
├── Data/                              # Raw data files
│   ├── ewn-pv_laenderpark-r15min-v1.parquet
│   └── ewn-pv_laenderpark-r15min-v1_manifest.json
├── Notebooks/
│   ├── EDA.ipynb                      # Exploratory data analysis
│   ├── fuzzy_rule_system.ipynb       # Rule set benchmarking (main)
│   └── eda_outputs/                   # Generated models & outputs
├── src/                               # Python modules
│   ├── data/                          # Data loading and preprocessing
│   │   ├── data_loader.py            # PV data loading utilities
│   │   └── weather_api.py            # Open-Meteo API integration
│   ├── features/                      # Feature engineering
│   │   └── feature_engineering.py    # PV-weather merging, meta features
│   ├── models/                        # Machine learning models
│   │   ├── power_models.py           # Clear-sky and snow-cover models
│   │   ├── snow_detection.py         # Snow detection algorithms
│   │   ├── fuzzy_system.py           # Fuzzy inference system (5 rule sets)
│   │   ├── rule_sets.py              # Rule set definitions (A-E)
│   │   ├── rule_sets_finetuned.py    # Fine-tuned rule configurations
│   │   └── test_fuzzy_system.py      # Unit tests for fuzzy system
│   ├── evaluation/                    # Model evaluation
│   │   ├── metrics.py                # Performance metrics
│   │   └── rule_set_benchmark.py     # Rule set comparison framework
│   ├── visualization/                 # Plotting utilities
│   │   └── plots.py                  # Visualization functions
│   └── config/                        # Configuration files
│       ├── manual_snow_days.py       # Manually labeled snow days
│       └── manual_snow_labels.py     # Ground truth labels
├── run_analysis.py                    # Main execution script
├── requirements.txt                   # Python dependencies
└── README.md                          # This file
```

## Key Features

### 1. **Fuzzy Rule-Based Snow Adhesion Prediction**
The core contribution is a fuzzy Mamdani inference system with **5 different rule set configurations**:

- **Rule Set A (Baseline)**: 23 rules - comprehensive coverage
- **Rule Set B (Simplified)**: 17 rules - removes unstable features
- **Rule Set C (Physics-Only)**: 12 rules - pure meteorological physics
- **Rule Set D (Hybrid)**: 13 rules - physics + ML signals
- **Rule Set E (Data-Driven)**: 13 rules - optimized for accuracy

Each rule set is evaluated on:
- Binary classification accuracy (snow/no-snow)
- Multi-class accuracy (none/light/moderate/heavy/complete)
- Regression metrics (MAE, RMSE, R²)
- Statistical significance (paired t-tests)

### 2. **Comprehensive Benchmarking Framework**
`src/evaluation/rule_set_benchmark.py` provides:
- Side-by-side performance comparison
- Confusion matrices for all rule sets
- Inference speed measurement
- Statistical significance testing
- Executive summary with recommendations

### 3. **ML-Based Baseline Models**
- **Clear-Sky Model**: Gradient Boosting Regressor for snow-free power prediction
- **Snow-Cover Model**: Huber Regressor for power under snow conditions
- **Hybrid Predictions**: Fuzzy-weighted combination of clear/snow models

### 4. **Ground Truth Validation**
- 49 manually labeled days (25 complete snow, 24 clean)
- 484 balanced hourly samples for training/evaluation
- Adhesion formula validation against manual labels


## Dependencies

Install all required packages:
```bash
pip install -r requirements.txt
```
