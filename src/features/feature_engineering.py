"""
Feature engineering for PV and weather data.
"""
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path for imports
if str(Path(__file__).parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent.parent))

from data.data_loader import to_utc_index


def merge_pv_weather(
    df_pv_15min: pd.DataFrame,
    wx_hourly: pd.DataFrame,
    pv_col: str = "pv_load_watts"
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Merge PV and weather data, create snow labels.
    
    Args:
        df_pv_15min: 15-minute PV data
        wx_hourly: Hourly weather data
        pv_col: Name of PV power column
        
    Returns:
        Tuple of (merged_df, daily_snowfall, daily_snow_depth)
    """
    
    # Convert PV to hourly
    pv = df_pv_15min.copy()
    if pv_col not in pv.columns:
        num_cols = [c for c in pv.columns if pd.api.types.is_numeric_dtype(pv[c])]
        assert num_cols, "No numeric PV column in df."
        pv = pv.rename(columns={num_cols[0]: pv_col})
    
    pv = to_utc_index(pv)
    pv_h = pv[pv_col].resample("1h").mean().to_frame("pv_w")
    
    # Prepare weather data
    wx = to_utc_index(wx_hourly, "date" if "date" in wx_hourly.columns else None)
    
    # Find overlap
    start = max(pv_h.index.min(), wx.index.min())
    end = min(pv_h.index.max(), wx.index.max())
    
    if (start is pd.NaT) or (end is pd.NaT) or (start >= end):
        raise ValueError("No time overlap between PV and weather.")
    
    idx = pd.date_range(start=start, end=end, freq="1h", tz="UTC")
    dfm = pv_h.reindex(idx).join(wx.reindex(idx)).dropna(subset=["pv_w"])
    
    # Calculate total irradiance
    rad_cols_all = [
        "global_tilted_irradiance", "shortwave_radiation",
        "direct_radiation", "diffuse_radiation", "direct_normal_irradiance"
    ]
    rad_cols = [c for c in rad_cols_all if c in dfm.columns]
    if not rad_cols:
        raise ValueError("Need at least one irradiance column.")
    
    dfm["rad_sum"] = dfm[rad_cols].fillna(0).sum(axis=1)
    dfm = dfm[dfm["rad_sum"] > 0].copy()
    
    # Process snow variables
    dfm["snowfall"] = dfm.get("snowfall", 0.0).fillna(0.0).astype(float)
    dfm["snow_depth"] = dfm.get("snow_depth", 0.0).fillna(0.0).astype(float)
    
    # Daily aggregations
    SNF_d = dfm["snowfall"].resample("1D").sum()
    SND_d = dfm["snow_depth"].resample("1D").last()
    
    # Join daily values
    dfm["day"] = dfm.index.floor("D")
    dfm = dfm.join(SNF_d.rename("SNF_d"), on="day")
    dfm = dfm.join(SND_d.rename("SND_d"), on="day")
    
    # Create basic snow labels
    dfm["is_snow_free"] = (dfm["SNF_d"].eq(0.0) & dfm["SND_d"].eq(0.0))
    dfm["is_snow"] = (dfm["SNF_d"].gt(0.0) | dfm["SND_d"].gt(0.0))
    
    return dfm, SNF_d, SND_d


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add time-based features to dataframe.
    
    Args:
        df: DataFrame with datetime index
        
    Returns:
        DataFrame with added time features
    """
    df = df.copy()
    df["hour"] = df.index.hour
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month
    df["day_of_year"] = df.index.dayofyear
    return df


def calculate_capacity_factor(
    df: pd.DataFrame,
    power_col: str = "pv_load_watts",
    nameplate_w: float = None
) -> pd.DataFrame:
    """
    Calculate capacity factor metrics.
    
    Args:
        df: DataFrame with power data
        power_col: Name of power column
        nameplate_w: Nameplate capacity in watts (if None, uses 99th percentile)
        
    Returns:
        Daily DataFrame with capacity factor
    """
    if nameplate_w is None:
        nameplate_w = df[power_col].quantile(0.99)
    
    # Daily energy (kWh)
    daily = df.assign(
        energy_kWh=df[power_col] * 0.25 / 1000  # Assuming 15-min data
    ).groupby(pd.Grouper(freq="D"))[[f"energy_kWh", power_col]].agg(
        daily_energy_kWh=("energy_kWh", "sum"),
        daily_peak_W=(power_col, "max")
    )
    
    # Capacity factor
    daily["capacity_factor_%"] = 100 * (
        daily["daily_energy_kWh"] / (nameplate_w / 1000 * 24)
    )
    
    return daily


def add_meta_features(
    snow_df: pd.DataFrame,
    dfm_base: pd.DataFrame,
    SNF_d_base: pd.Series,
    SND_d_base: pd.Series
) -> pd.DataFrame:
    """
    Create features for fuzzy inference system.
    
    Args:
        snow_df: Snow hours dataframe
        dfm_base: Base merged dataframe
        SNF_d_base: Daily snowfall series
        SND_d_base: Daily snow depth series
        
    Returns:
        DataFrame with meta features for fuzzy inference:
        - snowfall_2d: Snowfall in last 2 days (mm)
        - snow_depth_today: Current snow depth (m)
        - temp_2m: Temperature at 2m (°C)
        - shortfall: Power shortfall vs clear-sky (W) - must already exist in snow_df
        - irradiance: Total solar irradiance (W/m²)
        - cloud_cover: Cloud cover percentage (%)
        - wind_speed: Wind speed (m/s)
        - temp_spread: Temperature spread for fog/inversion detection (°C)
    """
    df = snow_df.copy()
    day_floor = df.index.floor('D')
    
    # Snowfall in last 2 days
    df['snowfall_2d'] = day_floor.map(
        lambda d: SNF_d_base.get(d, 0) + SNF_d_base.get(d - pd.Timedelta(days=1), 0)
    )
    
    # Snow depth today
    df['snow_depth_today'] = day_floor.map(lambda d: SND_d_base.get(d, 0))
    
    # Reindex weather data from dfm_base
    weather_data = dfm_base.reindex(df.index)
    
    # Temperature
    df['temp_2m'] = weather_data['temperature_2m']
    
    # Irradiance (use rad_sum if available, otherwise try other columns)
    if 'rad_sum' in weather_data.columns:
        df['irradiance'] = weather_data['rad_sum']
    elif 'global_tilted_irradiance' in weather_data.columns:
        df['irradiance'] = weather_data['global_tilted_irradiance']
    elif 'shortwave_radiation' in weather_data.columns:
        df['irradiance'] = weather_data['shortwave_radiation']
    else:
        df['irradiance'] = 0.0
    
    # Cloud cover
    if 'cloud_cover' in weather_data.columns:
        df['cloud_cover'] = weather_data['cloud_cover']
    elif 'cloudcover' in weather_data.columns:
        df['cloud_cover'] = weather_data['cloudcover']
    else:
        df['cloud_cover'] = 50.0  # Default assumption
    
    # Wind speed
    if 'wind_speed_10m' in weather_data.columns:
        df['wind_speed'] = weather_data['wind_speed_10m']
    elif 'windspeed_10m' in weather_data.columns:
        df['wind_speed'] = weather_data['windspeed_10m']
    elif 'wind_speed' in weather_data.columns:
        df['wind_speed'] = weather_data['wind_speed']
    else:
        df['wind_speed'] = 2.0  # Default light wind
    
    # Temperature spread (difference between surface and 2m temp for fog detection)
    if 'surface_temperature' in weather_data.columns:
        df['temp_spread'] = abs(weather_data['temperature_2m'] - weather_data['surface_temperature'])
    else:
        # Estimate from dew point if available
        if 'dew_point_2m' in weather_data.columns:
            df['temp_spread'] = abs(weather_data['temperature_2m'] - weather_data['dew_point_2m'])
        else:
            df['temp_spread'] = 2.0  # Default small spread
    
    # Hour of day
    df['hour'] = df.index.hour
    
    # Day-over-day snow depth increase
    df['snow_depth_increase'] = day_floor.map(
        lambda d: max(0, SND_d_base.get(d, 0) - SND_d_base.get(d - pd.Timedelta(days=1), 0))
    )
    
    return df
