"""
Visualization utilities for PV and weather data.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pathlib import Path


def plot_timeseries(
    df: pd.DataFrame,
    column: str,
    title: str = None,
    ylabel: str = None,
    figsize: tuple = (11, 4)
):
    """Plot a simple timeseries."""
    ax = df[column].plot(figsize=figsize)
    if title:
        ax.set_title(title)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(True)
    plt.tight_layout()
    return ax.get_figure(), ax


def plot_histogram(
    df: pd.DataFrame,
    column: str,
    bins: int = 60,
    title: str = None,
    xlabel: str = None,
    figsize: tuple = (11, 4)
):
    """Plot histogram of a column."""
    ax = df[column].dropna().plot(kind="hist", bins=bins, figsize=figsize)
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.grid(True)
    plt.tight_layout()
    return ax.get_figure(), ax


def plot_daily_profile(
    df: pd.DataFrame,
    column: str,
    agg: str = "median",
    title: str = None,
    ylabel: str = None,
    figsize: tuple = (11, 4)
):
    """Plot hour-of-day profile."""
    if agg == "median":
        profile = df[column].groupby(df.index.hour).median()
    elif agg == "mean":
        profile = df[column].groupby(df.index.hour).mean()
    else:
        raise ValueError(f"Unsupported aggregation: {agg}")
    
    ax = profile.plot(marker="o", figsize=figsize)
    if title:
        ax.set_title(title)
    ax.set_xlabel("Hour")
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(True)
    plt.tight_layout()
    return ax.get_figure(), ax


def plot_snow_day_audit(
    day_ts: pd.Timestamp,
    dfm_base: pd.DataFrame,
    snow_df: pd.DataFrame,
    SNF_d_base: pd.Series,
    SND_d_base: pd.Series,
    epsilon: float = None
) -> tuple:
    """
    Plot detailed audit for a single snow day.
    
    Args:
        day_ts: Day timestamp
        dfm_base: Base merged dataframe
        snow_df: Snow dataframe with predictions
        SNF_d_base: Daily snowfall
        SND_d_base: Daily snow depth
        epsilon: Threshold for shortfall
        
    Returns:
        Tuple of (figure, axes)
    """
    day = pd.to_datetime(day_ts, utc=True).floor("D")
    d0, d1 = day, day + pd.Timedelta(days=1)
    
    # Slice data
    base = dfm_base.loc[d0:d1].copy()
    snow = snow_df.loc[d0:d1].reindex(base.index).copy() if snow_df is not None else pd.DataFrame(index=base.index)
    
    # Copy predictions from base to snow if needed
    for col in ["pv_pred_clear", "pv_pred_snow", "shortfall"]:
        if col in base.columns and col not in snow.columns:
            snow[col] = base[col]
    
    if base.empty:
        return None, None
    
    # Create figure
    fig, axs = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    
    # Top panel: PV measured vs predicted
    axs[0].plot(base.index, base["pv_w"], label="PV measured", linewidth=1.5)
    
    if "pv_pred_clear" in snow.columns:
        axs[0].plot(base.index, snow["pv_pred_clear"], label="Predicted clear", alpha=0.7)
    
    # Snow-cover prediction
    for col in ["pv_pred_snow", "pv_pred_snow_cover"]:
        if col in snow.columns:
            axs[0].plot(base.index, snow[col], label="Predicted snow-cover", 
                       color="black", linewidth=1.8)
            break
    
    # Shade snow-cover hours
    if "is_snow_cover" in snow.columns:
        mask = (snow["is_snow_cover"] == 1)
        for t in base.index[mask.fillna(False)]:
            axs[0].axvspan(t, t + pd.Timedelta(hours=1), alpha=0.15, color='blue')
    
    axs[0].set_ylabel("Power (W)")
    axs[0].set_title(f"{day.date()} — PV vs predictions (shaded = snow-cover)")
    axs[0].grid(True, alpha=0.3)
    axs[0].legend(loc="upper left")
    
    # Middle panel: Irradiance + snow signals
    axs[1].plot(base.index, base["rad_sum"], label="Irradiance sum", color='orange')
    axs[1].set_ylabel("Irradiance")
    axs[1].grid(True, alpha=0.3)
    
    # Daily snow info
    SNF = SNF_d_base.get(day, 0.0) if SNF_d_base is not None else np.nan
    SND = SND_d_base.get(day, np.nan) if SND_d_base is not None else np.nan
    SNDy = SND_d_base.get(day - pd.Timedelta(days=1), np.nan) if SND_d_base is not None else np.nan
    inc = (pd.notna(SND) and pd.notna(SNDy) and (SND > SNDy))
    
    axs[1].set_title(f"SNF_d={SNF:.2f} mm | SND_d={SND if pd.notna(SND) else 'N/A'} m | ΔSND>0: {bool(inc)}")
    axs[1].legend(loc="upper left")
    
    # Bottom panel: Shortfall
    if "shortfall" in snow.columns:
        axs[2].bar(base.index, snow["shortfall"].fillna(0), width=0.03, color='red', alpha=0.6)
        axs[2].set_ylabel("Shortfall (W)")
        axs[2].grid(True, alpha=0.3)
        
        if epsilon is not None and np.isfinite(epsilon) and len(base.index) > 0:
            axs[2].axhline(epsilon, linestyle="--", color='black', linewidth=1.5)
            axs[2].text(base.index[0], epsilon, f"  ε={epsilon:,.0f}", va="bottom")
    
    axs[2].set_xlim(d0, d1)
    fig.tight_layout()
    
    return fig, axs


def save_audit_pdf(
    snow_cover_days: pd.DatetimeIndex,
    dfm_base: pd.DataFrame,
    snow_df: pd.DataFrame,
    SNF_d_base: pd.Series,
    SND_d_base: pd.Series,
    output_path: str,
    max_days: int = 30,
    epsilon: float = None
):
    """
    Save multi-page PDF with snow day audits.
    
    Args:
        snow_cover_days: Days to audit
        dfm_base: Base merged dataframe
        snow_df: Snow dataframe
        SNF_d_base: Daily snowfall
        SND_d_base: Daily snow depth
        output_path: Path to save PDF
        max_days: Maximum number of days to include
        epsilon: Threshold for shortfall
    """
    n_days = min(max_days, len(snow_cover_days))
    
    with PdfPages(output_path) as pdf:
        for i in range(n_days):
            fig, _ = plot_snow_day_audit(
                snow_cover_days[i],
                dfm_base,
                snow_df,
                SNF_d_base,
                SND_d_base,
                epsilon
            )
            if fig is not None:
                pdf.savefig(fig)
                plt.close(fig)
    
    print(f"Saved audit PDF: {output_path}")


def plot_fuzzy_analysis(
    snow_df_meta: pd.DataFrame,
    threshold: float = 0.5,
    sample_period: tuple = ('2022-01-01', '2022-02-28')
):
    """
    Create fuzzy inference analysis plots.
    
    Args:
        snow_df_meta: DataFrame with fuzzy probabilities
        threshold: Decision threshold
        sample_period: Tuple of (start_date, end_date) for time series plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1) Histogram of fuzzy probabilities
    ax = axes[0, 0]
    ax.hist(snow_df_meta['fuzzy_snow_prob'], bins=50, edgecolor='black', alpha=0.7)
    ax.axvline(threshold, color='red', linestyle='--', linewidth=2, 
              label=f'Threshold={threshold}')
    ax.set_xlabel('Fuzzy Snow Probability')
    ax.set_ylabel('Frequency')
    ax.set_title('Distribution of Fuzzy Snow Probabilities')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2) Probability vs Temperature
    ax = axes[0, 1]
    scatter = ax.scatter(
        snow_df_meta['temp_2m'],
        snow_df_meta['fuzzy_snow_prob'],
        c=snow_df_meta['snowfall_2d'],
        s=10, alpha=0.5, cmap='Blues'
    )
    ax.set_xlabel('Temperature (°C)')
    ax.set_ylabel('Fuzzy Snow Probability')
    ax.set_title('Snow Probability vs Temperature')
    ax.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax, label='Snowfall 2d (mm)')
    
    # 3) Probability vs Shortfall
    ax = axes[1, 0]
    scatter = ax.scatter(
        snow_df_meta['shortfall'] / 1000,
        snow_df_meta['fuzzy_snow_prob'],
        c=snow_df_meta['snow_depth_today'] * 100,
        s=10, alpha=0.5, cmap='Greens'
    )
    ax.set_xlabel('Shortfall (kW)')
    ax.set_ylabel('Fuzzy Snow Probability')
    ax.set_title('Snow Probability vs Shortfall')
    ax.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax, label='Snow Depth (cm)')
    
    # 4) Model selection over time
    ax = axes[1, 1]
    sample_data = snow_df_meta.loc[sample_period[0]:sample_period[1]]
    
    if len(sample_data) > 0:
        ax.fill_between(
            sample_data.index, 0, 1,
            where=(sample_data['use_snow_model'] == 1),
            alpha=0.3, color='blue', label='Snow Model Used'
        )
        ax.plot(
            sample_data.index,
            sample_data['fuzzy_snow_prob'],
            color='black', linewidth=0.8, alpha=0.7,
            label='Fuzzy Probability'
        )
        ax.axhline(threshold, color='red', linestyle='--', linewidth=1,
                  label=f'Threshold={threshold}')
        ax.set_xlabel('Date')
        ax.set_ylabel('Fuzzy Probability')
        ax.set_title(f'Model Selection ({sample_period[0]} to {sample_period[1]})')
        ax.legend()
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No data in sample period',
               transform=ax.transAxes, ha='center', va='center')
    
    plt.tight_layout()
    return fig
