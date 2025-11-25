"""
Snow detection and labeling algorithms.
"""
import numpy as np
import pandas as pd


class SnowDetector:
    """Detect snow-cover periods using multiple criteria."""
    
    def __init__(
        self,
        eps_q_global: float = 0.95,
        eps_q_by_month: dict = None,
        snf_min_mm_day: float = 0.10,
        snd_min_m: float = 0.02,
        snd_inc_min_m: float = 0.01,
        temp_cold_max_c: float = 2.0,
        persistence_hrs: int = 2,
        rad_q_daily_min: float = 0.20,
        months_allowed: set = None
    ):
        """
        Initialize snow detector with strictness parameters.
        
        Args:
            eps_q_global: Global epsilon quantile
            eps_q_by_month: Month-specific epsilon quantiles
            snf_min_mm_day: Minimum daily snowfall (mm)
            snd_min_m: Minimum snow depth (meters)
            snd_inc_min_m: Minimum day-over-day snow depth increase (meters)
            temp_cold_max_c: Maximum temperature for cold conditions (°C)
            persistence_hrs: Minimum consecutive hours
            rad_q_daily_min: Daily irradiance quantile threshold
            months_allowed: Allowed months for detection
        """
        self.eps_q_global = eps_q_global
        self.eps_q_by_month = eps_q_by_month or {3: 0.97, 4: 0.96}
        self.snf_min_mm_day = snf_min_mm_day
        self.snd_min_m = snd_min_m
        self.snd_inc_min_m = snd_inc_min_m
        self.temp_cold_max_c = temp_cold_max_c
        self.persistence_hrs = persistence_hrs
        self.rad_q_daily_min = rad_q_daily_min
        self.months_allowed = months_allowed or {10, 11, 12, 1, 2, 3, 4}
        
    def compute_epsilon_by_month(self, shortfall: pd.Series, epsilon_manual: float = None) -> dict:
        """
        Compute per-month epsilon thresholds.
        
        Args:
            shortfall: Series of shortfall values
            epsilon_manual: Optional manual epsilon value
            
        Returns:
            Dictionary mapping month to epsilon value
        """
        if epsilon_manual is not None:
            return {m: float(epsilon_manual) for m in range(1, 13)}
        
        eps_map = {}
        pos_all = shortfall[shortfall > 0]
        
        for m, g in pos_all.groupby(pos_all.index.month):
            q = self.eps_q_by_month.get(m, self.eps_q_global)
            eps_map[m] = float(np.nanpercentile(g, q * 100.0))
        
        # Fill missing months
        if len(eps_map) < 12:
            eps_global = float(np.nanpercentile(pos_all, self.eps_q_global * 100.0)) if len(pos_all) else 0.0
            for m in range(1, 13):
                eps_map.setdefault(m, eps_global)
        
        return eps_map
    
    def enforce_persistence(self, mask: pd.Series, min_len: int) -> pd.Series:
        """
        Enforce minimum consecutive hours requirement.
        
        Args:
            mask: Boolean series indicating potential snow hours
            min_len: Minimum consecutive hours
            
        Returns:
            Boolean series with persistence enforced
        """
        out = mask.copy()
        for d, g in mask.groupby(mask.index.floor("D")):
            if g.empty:
                continue
            run_id = (g != g.shift()).cumsum()
            counts = g[g].groupby(run_id[g]).transform("size")
            keep = g & (counts >= min_len)
            out.loc[g.index] = keep.fillna(False)
        return out
    
    def detect(
        self,
        snow_df: pd.DataFrame,
        dfm_base: pd.DataFrame,
        SNF_d_base: pd.Series,
        SND_d_base: pd.Series,
        epsilon_manual: float = None
    ) -> pd.DataFrame:
        """
        Detect snow-cover hours with strict criteria.
        
        Args:
            snow_df: DataFrame with snow hours
            dfm_base: Base merged dataframe
            SNF_d_base: Daily snowfall series
            SND_d_base: Daily snow depth series
            epsilon_manual: Optional manual epsilon threshold
            
        Returns:
            DataFrame with 'is_snow_cover' labels
        """
        # Compute epsilon thresholds
        eps_map = self.compute_epsilon_by_month(snow_df["shortfall"], epsilon_manual)
        eps_series = pd.Series(
            [eps_map.get(m, list(eps_map.values())[0]) for m in snow_df.index.month],
            index=snow_df.index
        )
        
        # Weather guards (daily)
        day_idx = snow_df.index.floor("D")
        SNF_today = day_idx.map(lambda d: float(SNF_d_base.get(d, 0.0)))
        SND_today = day_idx.map(lambda d: float(SND_d_base.get(d, np.nan)))
        SND_yesty = day_idx.map(lambda d: float(SND_d_base.get(d - pd.Timedelta(days=1), np.nan)))
        
        SND_inc = (pd.notna(SND_today) & pd.notna(SND_yesty) & 
                   ((SND_today - SND_yesty) >= self.snd_inc_min_m))
        SND_ok = (pd.notna(SND_today) & (SND_today >= self.snd_min_m))
        SNF_ok = (SNF_today >= self.snf_min_mm_day)
        
        # Temperature guard
        if "temperature_2m" in dfm_base.columns:
            temp_ok = (dfm_base.reindex(snow_df.index)["temperature_2m"] <= 
                      self.temp_cold_max_c).fillna(False)
        else:
            temp_ok = pd.Series(True, index=snow_df.index)
        
        # Irradiance guard
        if "rad_sum" in dfm_base.columns:
            rad = dfm_base.reindex(snow_df.index)["rad_sum"]
            thr = (rad.groupby(day_idx).transform(
                lambda v: v.dropna().quantile(self.rad_q_daily_min) 
                if v.notna().any() else np.nan
            ))
            rad_ok = (rad >= thr.fillna(np.inf))
        else:
            rad_ok = pd.Series(True, index=snow_df.index)
        
        # Month guard
        month_ok = pd.Series(
            [m in self.months_allowed for m in snow_df.index.month],
            index=snow_df.index
        )
        
        # Combine evidence
        big_gap = (snow_df["shortfall"] >= eps_series).fillna(False)
        weather_ok = (SNF_ok | SND_ok | SND_inc)
        raw_label = big_gap & weather_ok & temp_ok & rad_ok & month_ok
        
        # Enforce persistence
        label_final = self.enforce_persistence(raw_label, self.persistence_hrs)
        
        # Add to dataframe
        snow_df = snow_df.copy()
        snow_df["is_snow_cover"] = label_final.astype(int)
        
        return snow_df, eps_map


def load_manual_snow_days(manual_days_list: list) -> pd.DatetimeIndex:
    """
    Load manually curated snow-cover days.
    
    Args:
        manual_days_list: List of date strings in 'YYYY-MM-DD' format
        
    Returns:
        DatetimeIndex of snow-cover days
    """
    return pd.to_datetime(manual_days_list, utc=True).floor("D").sort_values().unique()


def apply_manual_labels(
    snow_df: pd.DataFrame,
    snow_cover_days: pd.DatetimeIndex
) -> pd.DataFrame:
    """
    Apply manual labels to snow dataframe.
    
    Args:
        snow_df: DataFrame with snow hours
        snow_cover_days: DatetimeIndex of snow-cover days
        
    Returns:
        DataFrame with manual labels applied
    """
    sd = snow_df.copy()
    
    # Ensure UTC datetime index
    if not isinstance(sd.index, pd.DatetimeIndex):
        sd.index = pd.to_datetime(sd.index, utc=True, errors="coerce")
    elif sd.index.tz is None:
        sd.index = sd.index.tz_localize("UTC")
    sd = sd.sort_index()
    
    # Build per-hour mask
    day_idx = sd.index.floor("D")
    mask_days = pd.Index(day_idx).isin(snow_cover_days)
    
    # Apply labels
    sd["is_snow_cover"] = 0
    sd.loc[mask_days, "is_snow_cover"] = 1
    
    return sd
