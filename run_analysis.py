"""
Day-ahead PV snow analysis runner.

When executed we assume there is a snow forecast for tomorrow. We inject the
environmental weather forecast that is available (shortfall is forced to 0
because no PV measurements exist yet), run fuzzy rule set D to decide whether
the snow will stick, and then choose either the snow-free or the snow-cover
power prediction.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd

# Allow running as a script from the repo root
sys.path.append("src")

from data import (
    fetch_weather_data,
    fetch_weather_forecast,
    load_pv_data,
)
from features import add_meta_features, merge_pv_weather
from models import (
    ClearSkyModel,
    FuzzySnowInference,
    SnowCoverModel,
    SnowDetector,
)
from evaluation import compare_models
from visualization import save_audit_pdf

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
PLANT_LAT = 46.96034973878424
PLANT_LON = 8.389291682125243
DATA_PATH = "Data/ewn-pv_laenderpark-r15min-v1.parquet"
OUTPUT_DIR = Path("Notebooks/eda_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

FUZZY_RULE_SET = "D"  # Weather-only hybrid rule set (shortfall removed)
FUZZY_THRESHOLD = 0.5
FORECAST_HOURS = 24  # Hours of forecast to consider for the day-ahead run

# Leave empty to fetch live forecast; fill with manual dicts to override.
MANUAL_FORECAST: list[dict] = []

CLEAR_MODEL_CANDIDATES = [
    OUTPUT_DIR / "clear_sky_model.joblib",
    OUTPUT_DIR / "clear_sky_model_gbr.joblib",
]
SNOW_MODEL_CANDIDATES = [
    OUTPUT_DIR / "snow_cover_model.joblib",
    OUTPUT_DIR / "snow_cover_model_huber.joblib",
    OUTPUT_DIR / "snow_power_model.joblib",
]


# --------------------------------------------------------------------------- #
# Helper utilities
# --------------------------------------------------------------------------- #
def ensure_columns(
    df: pd.DataFrame, columns: Iterable[str], fill_value=np.nan
) -> pd.DataFrame:
    """Ensure that all expected columns exist."""
    out = df.copy()
    for col in columns:
        if col not in out.columns:
            out[col] = fill_value
    return out


def _placeholder_forecast(hours: int) -> list[dict]:
    """
    Build a simple synthetic forecast representing a snowy morning.

    Used when live fetching fails and no manual override is provided.
    """
    start = pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(days=1)
    times = pd.date_range(start=start, periods=hours, freq="1h")
    data = []
    for ts in times:
        data.append(
            {
                "date": ts,
                "temperature_2m": -1.5 if ts.hour < 12 else 1.5,
                "temperature_2m_spread": 1.5,
                "wind_speed_10m": 3.0,
                "cloud_cover": 85.0,
                "snowfall": 1.5 if ts.hour < 8 else 0.2,
                "snow_depth": 0.05,
                "global_tilted_irradiance": 350.0,
                "shortwave_radiation": 280.0,
                "direct_radiation": 120.0,
                "diffuse_radiation": 90.0,
                "direct_normal_irradiance": 0.0,
            }
        )
    return data


def get_forecast_weather(hours: int = FORECAST_HOURS) -> pd.DataFrame:
    """
    Retrieve the forecasted weather for the next ``hours``.

    Prefers manual overrides when supplied, otherwise fetches from Open-Meteo
    and falls back to a synthetic snowy day if the API is unreachable.
    """
    if MANUAL_FORECAST:
        df = pd.DataFrame(MANUAL_FORECAST)
    else:
        try:
            df = fetch_weather_forecast(PLANT_LAT, PLANT_LON, hours=hours)
        except Exception as exc:  # pragma: no cover - safe guardrail
            print(f"  ! Weather forecast fetch failed ({exc}); using placeholder data.")
            df = pd.DataFrame(_placeholder_forecast(hours))

    if "date" in df.columns:
        df = df.set_index("date")

    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, utc=True, errors="coerce")
    elif df.index.tz is None:
        df.index = df.index.tz_localize("UTC")

    df = df.sort_index()
    if hours:
        df = df.iloc[:hours]
    return df


def prepare_fuzzy_inputs(forecast_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create the feature frame required by the fuzzy inference engine.

    The shortfall feature is set to 0 for all rows because we are using
    forecasted (not measured) PV production.
    """
    df = forecast_df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Forecast data needs a datetime index.")
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df = df.sort_index()

    rad_cols = [
        "global_tilted_irradiance",
        "shortwave_radiation",
        "direct_radiation",
        "diffuse_radiation",
        "direct_normal_irradiance",
    ]
    df["irradiance"] = df[rad_cols].fillna(0).sum(axis=1)
    df["temp_spread"] = df.get("temperature_2m_spread", df.get("temp_spread", np.nan))
    df["cloud_cover"] = df.get("cloud_cover", df.get("cloudcover", np.nan))
    df["wind_speed"] = df.get("wind_speed_10m", df.get("windspeed_10m", df.get("wind_speed", np.nan)))
    df["snowfall"] = df.get("snowfall", 0.0).fillna(0.0)
    df["snow_depth"] = df.get("snow_depth", 0.0).fillna(0.0)
    df["temp_2m"] = df.get("temperature_2m")
    df["shortfall"] = 0.0

    depth_shift = df["snow_depth"].shift(24)
    df["snow_depth_increase"] = (df["snow_depth"] - depth_shift).clip(lower=0).fillna(0.0)

    df["snowfall_2d"] = df["snowfall"].rolling("48h", min_periods=1).sum()
    df["snow_depth_today"] = df["snow_depth"]
    df["temp_spread"] = df["temp_spread"].fillna(2.0)
    df["cloud_cover"] = df["cloud_cover"].fillna(50.0)
    df["wind_speed"] = df["wind_speed"].fillna(2.0)
    df["temp_2m"] = df["temp_2m"].fillna(0.0)
    df["irradiance"] = df["irradiance"].fillna(0.0)

    fuzzy_inputs = df[
        [
            "snowfall_2d",
            "temp_2m",
            "shortfall",
            "snow_depth_today",
            "snow_depth_increase",
            "irradiance",
            "cloud_cover",
            "wind_speed",
            "temp_spread",
        ]
    ].copy()
    return fuzzy_inputs


def decide_snow_sticking(fuzzy_inputs: pd.DataFrame) -> Tuple[bool, pd.Series]:
    """
    Run fuzzy inference (rule set D) to decide if snow will stick.
    """
    fuzzy = FuzzySnowInference(rule_set_id=FUZZY_RULE_SET)
    adhesion = fuzzy.predict(fuzzy_inputs)
    max_adhesion = float(adhesion.max())
    snow_sticks = max_adhesion >= FUZZY_THRESHOLD
    decision = "snow sticks" if snow_sticks else "no sticking expected"
    print(
        f"  Fuzzy rule set {FUZZY_RULE_SET}: max adhesion={max_adhesion:.2f} "
        f"(threshold={FUZZY_THRESHOLD}) -> {decision}"
    )
    return snow_sticks, adhesion


def load_clear_sky_model() -> Tuple[Optional[ClearSkyModel], Optional[Path]]:
    """Load the clear-sky model from known locations."""
    for path in CLEAR_MODEL_CANDIDATES:
        if path.exists():
            model = ClearSkyModel()
            try:
                model.load(path)
                print(f"  Loaded clear-sky model from {path}")
                return model, path
            except Exception as exc:  # pragma: no cover - defensive
                print(f"  ! Failed to load clear-sky model at {path}: {exc}")
    print("  ! No clear-sky model available; clear predictions will be NaN.")
    return None, None


def load_snow_cover_model() -> Tuple[Optional[SnowCoverModel], Optional[Path]]:
    """Load the snow-cover model from known locations."""
    for path in SNOW_MODEL_CANDIDATES:
        if path.exists():
            model = SnowCoverModel()
            try:
                model.load(path)
                print(f"  Loaded snow-cover model from {path}")
                return model, path
            except Exception as exc:  # pragma: no cover - defensive
                print(f"  ! Failed to load snow-cover model at {path}: {exc}")
    print("  ! No snow-cover model available; will fall back to clear-sky if needed.")
    return None, None


# --------------------------------------------------------------------------- #
# Day-ahead forecast workflow (default)
# --------------------------------------------------------------------------- #
def run_day_ahead_forecast(hours: int = FORECAST_HOURS) -> pd.DataFrame:
    """
    Assume snow is forecast for tomorrow and run the decision pipeline.
    """
    print("=" * 60)
    print("DAY-AHEAD SNOW FORECAST MODE")
    print("=" * 60)

    forecast_weather = get_forecast_weather(hours)
    print(f"  Loaded forecast for {len(forecast_weather)} hours starting {forecast_weather.index.min()} UTC")

    fuzzy_inputs = prepare_fuzzy_inputs(forecast_weather)
    snow_sticks, adhesion = decide_snow_sticking(fuzzy_inputs)
    forecast_weather["fuzzy_snow_adhesion"] = adhesion.values

    clear_model, _ = load_clear_sky_model()
    snow_model, _ = load_snow_cover_model()

    if clear_model:
        forecast_weather = ensure_columns(forecast_weather, clear_model.feature_cols, fill_value=0.0)
        forecast_weather[clear_model.feature_cols] = forecast_weather[clear_model.feature_cols].fillna(0.0)
        forecast_weather["pv_pred_clear"] = clear_model.predict(forecast_weather)
    else:
        forecast_weather["pv_pred_clear"] = np.nan

    if snow_sticks and snow_model:
        forecast_weather["baseline"] = forecast_weather["pv_pred_clear"]
        forecast_weather = ensure_columns(forecast_weather, snow_model.feature_cols, fill_value=np.nan)
        forecast_weather["pv_pred_snow"] = snow_model.predict(forecast_weather)
        forecast_weather["pv_prediction"] = forecast_weather["pv_pred_snow"]
        decision = "snow-cover model"
    else:
        if snow_sticks and not snow_model:
            print("  ! Snow-cover model missing; falling back to clear-sky prediction.")
        forecast_weather["pv_prediction"] = forecast_weather["pv_pred_clear"]
        decision = "clear-sky model"

    out_path = OUTPUT_DIR / "forecast_predictions.parquet"
    forecast_weather.to_parquet(out_path)
    print(f"  Saved day-ahead forecast to {out_path}")
    print(f"  Decision: {decision}, snow sticks = {snow_sticks}")

    preview_cols = [
        col
        for col in ["pv_pred_clear", "pv_pred_snow", "pv_prediction", "fuzzy_snow_adhesion"]
        if col in forecast_weather.columns
    ]
    print("\n  Preview:")
    print(forecast_weather[preview_cols].head())
    return forecast_weather


# --------------------------------------------------------------------------- #
# Legacy historical workflow (kept for reproducibility)
# --------------------------------------------------------------------------- #
def run_historical_workflow():
    """Original end-to-end workflow using historical data."""
    print("=" * 60)
    print("PV SNOW COVER ANALYSIS - COMPLETE WORKFLOW")
    print("=" * 60)

    # Step 1: Load PV data
    print("\n[1/9] Loading PV data...")
    df_pv = load_pv_data(DATA_PATH)
    print(f"  ✓ Loaded {len(df_pv):,} records")

    # Step 2: Fetch weather data
    print("\n[2/9] Fetching weather data...")
    wx_hourly = fetch_weather_data(
        latitude=PLANT_LAT,
        longitude=PLANT_LON,
        start_date="2018-12-31",
        end_date="2025-06-24",
    )
    print(f"  ✓ Loaded {len(wx_hourly):,} weather records")

    # Step 3: Merge data
    print("\n[3/9] Merging PV and weather data...")
    dfm_base, SNF_d_base, SND_d_base = merge_pv_weather(df_pv, wx_hourly)
    print(f"  ✓ Merged: {len(dfm_base):,} hours")
    print(f"  ✓ Snow-free: {dfm_base['is_snow_free'].sum():,} hours")

    # Step 4: Train clear-sky model
    print("\n[4/9] Training clear-sky model...")
    clear_model = ClearSkyModel(random_state=0)
    cv_metrics = clear_model.train(dfm_base, n_iter=10, n_jobs=-1)
    print(f"  ✓ CV RMSE: {cv_metrics['cv_rmse']:.4f}")
    clear_model.save(OUTPUT_DIR / "clear_sky_model.joblib")

    # Step 5: Predict and detect snow
    print("\n[5/9] Detecting snow-cover periods...")
    snow_df = dfm_base[dfm_base["is_snow"]].copy()
    snow_df["pv_pred_clear"] = clear_model.predict(snow_df)
    snow_df["shortfall"] = snow_df["pv_pred_clear"] - snow_df["pv_w"]

    detector = SnowDetector()
    snow_df, eps_map = detector.detect(snow_df, dfm_base, SNF_d_base, SND_d_base)

    snow_cover_days = snow_df[snow_df["is_snow_cover"] == 1].index.floor("D").unique()
    print(f"  ✓ Detected {len(snow_cover_days)} snow-cover days")

    # Step 6: Train snow-cover model
    print("\n[6/9] Training snow-cover model...")
    snow_cover_data = snow_df[snow_df["is_snow_cover"] == 1].copy()
    if len(snow_cover_data) > 0:
        snow_model = SnowCoverModel(random_state=42)
        metrics = snow_model.train(snow_cover_data, test_size=0.2)
        print(f"  ✓ Test RMSE: {metrics['rmse']:.0f} W")
        snow_model.save(OUTPUT_DIR / "snow_cover_model.joblib")

        snow_df.loc[snow_df["is_snow_cover"] == 1, "pv_pred_snow"] = snow_model.predict(
            snow_cover_data[snow_model.feature_cols]
        )
    else:
        print("  ? No snow-cover hours detected, skipping snow model")

    # Step 7: Fuzzy inference
    print("\n[7/9] Running fuzzy inference...")
    snow_df_meta = add_meta_features(snow_df, dfm_base, SNF_d_base, SND_d_base)
    fuzzy = FuzzySnowInference(rule_set_id=FUZZY_RULE_SET)
    snow_df_meta["fuzzy_snow_adhesion"] = fuzzy.predict(snow_df_meta)

    if "pv_pred_snow" not in snow_df_meta.columns:
        snow_df_meta["pv_pred_snow"] = np.nan
    snow_df_meta = fuzzy.create_hybrid_predictions(snow_df_meta, threshold=FUZZY_THRESHOLD)
    print(f"  ✓ Mean adhesion: {snow_df_meta['fuzzy_snow_adhesion'].mean():.3f}")
    fuzzy.save(OUTPUT_DIR / "fuzzy_system.joblib", threshold=FUZZY_THRESHOLD)

    # Step 8: Evaluate
    print("\n[8/9] Evaluating models...")
    valid_mask = (
        snow_df_meta["pv_w"].notna()
        & snow_df_meta["pv_pred_clear"].notna()
        & snow_df_meta["pv_pred_hybrid"].notna()
    )

    if valid_mask.sum() > 0:
        comparison = compare_models(
            snow_df_meta.loc[valid_mask, "pv_w"].values,
            snow_df_meta.loc[valid_mask, "pv_pred_clear"].values,
            snow_df_meta.loc[valid_mask, "pv_pred_hybrid"].values,
            model_names=("Clear-Sky", "Hybrid"),
        )
        print("\n" + str(comparison))

    # Step 9: Save results
    print("\n[9/9] Saving results...")
    snow_df_meta.to_parquet(OUTPUT_DIR / "predictions.parquet")
    pd.DataFrame({"snow_cover_day": [d.strftime("%Y-%m-%d") for d in snow_cover_days]}).to_parquet(
        OUTPUT_DIR / "snow_cover_days.parquet"
    )

    print(f"\n  ✓ All outputs saved to: {OUTPUT_DIR}")

    # Generate audit PDF
    if len(snow_cover_days) > 0:
        print(f"\n  ✓ Generating audit PDF for first 10 days...")
        save_audit_pdf(
            snow_cover_days[:10],
            dfm_base,
            snow_df_meta,
            SNF_d_base,
            SND_d_base,
            output_path=OUTPUT_DIR / "snow_audit.pdf",
            max_days=10,
            epsilon=np.nanpercentile(snow_df["shortfall"], 95),
        )

    print("\n" + "=" * 60)
    print("WORKFLOW COMPLETE ✓")
    print("=" * 60)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PV snow analysis. Default mode assumes a snow forecast for tomorrow."
    )
    parser.add_argument(
        "--mode",
        choices=["forecast", "historical"],
        default="forecast",
        help="forecast: snow forecast for tomorrow (default); historical: full training workflow.",
    )
    parser.add_argument(
        "--forecast-hours",
        type=int,
        default=FORECAST_HOURS,
        help="Number of forecast hours to evaluate in forecast mode.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == "forecast":
        run_day_ahead_forecast(hours=args.forecast_hours)
    else:
        run_historical_workflow()


if __name__ == "__main__":
    main()
