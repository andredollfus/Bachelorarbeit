"""
Data loading and preprocessing utilities.
"""
import pandas as pd
import numpy as np
from pathlib import Path


def load_pv_data(parquet_path: str) -> pd.DataFrame:
    """
    Load PV data from parquet file with proper datetime handling.
    
    Args:
        parquet_path: Path to the parquet file
        
    Returns:
        DataFrame with datetime index and pv_load_watts column
    """
    df = pd.read_parquet(parquet_path)
    
    # Convert Series to DataFrame if needed
    if isinstance(df, pd.Series):
        df = df.to_frame("pv_load_watts")
    
    # Ensure DatetimeIndex UTC, sorted, unique
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, utc=True, errors="coerce")
    else:
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
    
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    
    # Standardize column name
    if "pv_load_watts" not in df.columns:
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        assert len(num_cols) >= 1, "No numeric PV column found."
        df = df.rename(columns={num_cols[0]: "pv_load_watts"})
    
    return df


def regularize_timeseries(df: pd.DataFrame, freq: str = "15T") -> pd.DataFrame:
    """
    Reindex timeseries to regular intervals.
    
    Args:
        df: Input dataframe with datetime index
        freq: Frequency string (e.g., '15T' for 15 minutes)
        
    Returns:
        Reindexed dataframe with regular intervals
    """
    expected = pd.date_range(
        df.index.min().floor(freq),
        df.index.max().ceil(freq),
        freq=freq,
        tz="UTC"
    )
    return df.reindex(expected)


def calculate_coverage(df: pd.DataFrame, expected_freq: str = "15T") -> dict:
    """
    Calculate data coverage statistics.
    
    Args:
        df: DataFrame with datetime index
        expected_freq: Expected frequency string
        
    Returns:
        Dictionary with coverage statistics
    """
    expected = pd.date_range(
        df.index.min().floor(expected_freq),
        df.index.max().ceil(expected_freq),
        freq=expected_freq,
        tz="UTC"
    )
    missing_idx = expected.difference(df.index)
    coverage = 100 * (1 - len(missing_idx) / len(expected))
    
    return {
        "expected_count": len(expected),
        "missing_count": len(missing_idx),
        "coverage_percent": coverage,
        "missing_percent": 100 - coverage
    }


def to_utc_index(df: pd.DataFrame, idx_col: str = None) -> pd.DataFrame:
    """
    Convert dataframe index to UTC timezone.
    
    Args:
        df: Input dataframe
        idx_col: Optional column name to use as index
        
    Returns:
        DataFrame with UTC datetime index
    """
    d = df.copy()
    if idx_col and idx_col in d.columns:
        d = d.set_index(idx_col)
    if not isinstance(d.index, pd.DatetimeIndex):
        d.index = pd.to_datetime(d.index, utc=True, errors="coerce")
    elif d.index.tz is None:
        d.index = d.index.tz_localize("UTC")
    else:
        d.index = d.index.tz_convert("UTC")
    return d


def resample_to_hourly(df: pd.DataFrame, value_col: str, agg: str = "mean") -> pd.DataFrame:
    """
    Resample timeseries to hourly frequency.
    
    Args:
        df: Input dataframe with datetime index
        value_col: Column name to resample
        agg: Aggregation method ('mean', 'sum', 'max', etc.)
        
    Returns:
        Resampled dataframe
    """
    if agg == "mean":
        return df[value_col].resample("1h").mean().to_frame(value_col)
    elif agg == "sum":
        return df[value_col].resample("1h").sum().to_frame(value_col)
    elif agg == "max":
        return df[value_col].resample("1h").max().to_frame(value_col)
    else:
        raise ValueError(f"Unsupported aggregation method: {agg}")
