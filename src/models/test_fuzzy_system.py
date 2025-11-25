"""
Test suite for FuzzySnowInference system.

Includes:
1. Smoke tests (extreme scenarios)
2. Rule trigger tests (specific rule activation)
3. Monotonicity checks (plausibility with slider tests)
4. Backtest on labeled days
5. Hybrid threshold evaluation
6. Sensitivity tests (robustness)
7. Rule coverage and redundancy
"""
import numpy as np
import pandas as pd
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.fuzzy_system import FuzzySnowInference


# =====================================================================
# 1) SMOKE TESTS - Extreme Scenarios
# =====================================================================
def test_smoke_tests():
    """Test extreme scenarios with expected adhesion ranges."""
    print("\n" + "="*70)
    print("1) SMOKE TESTS - EXTREME SCENARIOS")
    print("="*70)
    
    fsi = FuzzySnowInference()
    
    cases = pd.DataFrame([
        # Clean summer noon: should be ~0.0–0.1
        dict(snowfall_2d=0, temp_2m=18, shortfall=0, snow_depth_today=0,
             irradiance=950, cloud_cover=10, wind_speed=3, temp_spread=6),
        
        # Heavy snow, freezing, calm, dark: should be ~0.9–1.0
        dict(snowfall_2d=8, temp_2m=-6, shortfall=250000, snow_depth_today=0.5,
             irradiance=50, cloud_cover=100, wind_speed=0.5, temp_spread=2),
        
        # Near 0°C + moderate snow + low irradiance: ~0.7–0.9 (heavy)
        dict(snowfall_2d=3, temp_2m=0, shortfall=180000, snow_depth_today=0.2,
             irradiance=200, cloud_cover=90, wind_speed=1, temp_spread=3),
        
        # Sunny & windy with thin snow: ~0.1–0.3 (clearing)
        dict(snowfall_2d=0.5, temp_2m=1, shortfall=30000, snow_depth_today=0.03,
             irradiance=900, cloud_cover=15, wind_speed=12, temp_spread=4),
        
        # Strong wind + no new snow + thin ground snow: ~0.2–0.4 (rule27)
        dict(snowfall_2d=0, temp_2m=-1, shortfall=40000, snow_depth_today=0.03,
             irradiance=400, cloud_cover=50, wind_speed=15, temp_spread=5),
    ])
    
    results = cases.assign(adhesion=cases.apply(fsi.compute_adhesion, axis=1))
    print("\nExpected ranges:")
    print("Row 0: 0.0–0.1 (clean summer)")
    print("Row 1: 0.9–1.0 (heavy snow)")
    print("Row 2: 0.7–0.9 (near freezing)")
    print("Row 3: 0.1–0.3 (clearing)")
    print("Row 4: 0.2–0.4 (wind clearing)")
    print("\nActual results:")
    print(results[['temp_2m', 'snowfall_2d', 'shortfall', 'adhesion']].to_string())
    print()


# =====================================================================
# 2) RULE TRIGGER TESTS - Specific Rule Activation
# =====================================================================
def test_rule_triggers():
    """Test specific rules with inputs designed to trigger them."""
    print("\n" + "="*70)
    print("2) RULE TRIGGER TESTS")
    print("="*70)
    
    fsi = FuzzySnowInference()
    
    # Rule 1: heavy snowfall & freezing & calm → complete
    print("\nRule 1 test (heavy snow + freezing + calm → complete):")
    row1 = pd.Series(dict(
        snowfall_2d=8, temp_2m=-5, shortfall=220000, snow_depth_today=0.3,
        irradiance=80, cloud_cover=90, wind_speed=0.5, temp_spread=2
    ))
    adh1 = fsi.compute_adhesion(row1)
    print(f"  Expected: ~0.9–1.0, Actual: {adh1:.3f}")
    
    # Rule 22: no snowfall & no snow depth & negligible shortfall → none
    print("\nRule 22 test (no snow + warm + no shortfall → none):")
    row22 = pd.Series(dict(
        snowfall_2d=0, temp_2m=12, shortfall=0, snow_depth_today=0,
        irradiance=700, cloud_cover=20, wind_speed=3, temp_spread=4
    ))
    adh22 = fsi.compute_adhesion(row22)
    print(f"  Expected: ~0.0–0.1, Actual: {adh22:.3f}")
    
    # Rule 7: near0 & moderate snow depth & low irradiance → heavy (sticky)
    print("\nRule 7 test (near 0°C + moderate depth + low irradiance → heavy):")
    row7 = pd.Series(dict(
        snowfall_2d=2, temp_2m=0, shortfall=150000, snow_depth_today=0.15,
        irradiance=150, cloud_cover=85, wind_speed=2, temp_spread=3
    ))
    adh7 = fsi.compute_adhesion(row7)
    print(f"  Expected: ~0.7–0.9, Actual: {adh7:.3f}")
    
    # Rule 15: near0 & high irradiance & moderate wind → light (melting fast)
    print("\nRule 15 test (near 0°C + high irradiance + wind → light):")
    row15 = pd.Series(dict(
        snowfall_2d=1, temp_2m=1, shortfall=50000, snow_depth_today=0.05,
        irradiance=850, cloud_cover=30, wind_speed=8, temp_spread=5
    ))
    adh15 = fsi.compute_adhesion(row15)
    print(f"  Expected: ~0.1–0.3, Actual: {adh15:.3f}")
    print()


# =====================================================================
# 3) MONOTONICITY CHECKS - Slider Tests
# =====================================================================
def test_monotonicity():
    """Test that variables change adhesion in expected directions."""
    print("\n" + "="*70)
    print("3) MONOTONICITY CHECKS - SLIDER TESTS")
    print("="*70)
    
    fsi = FuzzySnowInference()
    
    base = dict(
        snowfall_2d=2, temp_2m=-1, shortfall=150000, snow_depth_today=0.1,
        irradiance=200, cloud_cover=80, wind_speed=2, temp_spread=3
    )
    
    def sweep(key, values):
        rows = [pd.Series({**base, key: v}) for v in values]
        return [fsi.compute_adhesion(r) for r in rows]
    
    print("\nIrradiance sweep (increasing should decrease adhesion - melting):")
    irr_vals = [100, 300, 600, 900]
    irr_adh = sweep('irradiance', irr_vals)
    print(f"  Irradiance: {irr_vals}")
    print(f"  Adhesion:   {[f'{a:.3f}' for a in irr_adh]}")
    
    print("\nWind speed sweep (increasing should decrease adhesion - clearing):")
    wind_vals = [0, 3, 8, 15]
    wind_adh = sweep('wind_speed', wind_vals)
    print(f"  Wind:     {wind_vals}")
    print(f"  Adhesion: {[f'{a:.3f}' for a in wind_adh]}")
    
    print("\nSnowfall sweep (increasing should increase adhesion - more load):")
    snow_vals = [0, 1, 3, 6]
    snow_adh = sweep('snowfall_2d', snow_vals)
    print(f"  Snowfall: {snow_vals}")
    print(f"  Adhesion: {[f'{a:.3f}' for a in snow_adh]}")
    
    print("\nTemperature sweep (increasing from freezing should decrease adhesion):")
    temp_vals = [-10, -5, 0, 5]
    temp_adh = sweep('temp_2m', temp_vals)
    print(f"  Temp:     {temp_vals}")
    print(f"  Adhesion: {[f'{a:.3f}' for a in temp_adh]}")
    print()


# =====================================================================
# 4) BACKTEST ON LABELED DAYS
# =====================================================================
def day_score(df_day):
    """
    Calculate day-level adhesion score (GTI-weighted mean).
    
    Args:
        df_day: DataFrame for one day with 'irradiance' and 'adhesion' columns
        
    Returns:
        float: Weighted adhesion score
    """
    w = np.clip(df_day['irradiance'].values, 0, None)
    a = df_day['adhesion'].values
    return (a * w).sum() / (w.sum() + 1e-9)


def backtest(df_all, fsi, threshold=0.5):
    """
    Backtest fuzzy system on labeled days.
    Binary classification: complete vs none.
    
    Args:
        df_all: DataFrame with hourly data and 'day_type' labels
        fsi: FuzzySnowInference instance
        threshold: Adhesion threshold (default: 0.5)
                   >= threshold → 'complete', < threshold → 'none'
        
    Returns:
        DataFrame: Daily results with predictions
    """
    df = df_all.copy()
    df['adhesion'] = fsi.predict(df)
    
    daily = df.groupby(df.index.floor('D')).apply(day_score).rename('day_adh')
    labels = df.groupby(df.index.floor('D'))['day_type'].first()
    res = pd.DataFrame({'adh': daily, 'label': labels})
    
    # Binary classification: complete (≥0.5) or none (<0.5)
    res['pred'] = np.where(res['adh'] >= threshold, 'complete', 'none')
    
    print("\nConfusion Matrix:")
    print(pd.crosstab(res['label'], res['pred'], margins=True))
    
    return res


def test_backtest_demo():
    """
    Demonstrate backtest structure (requires actual labeled data).
    """
    print("\n" + "="*70)
    print("4) BACKTEST ON LABELED DAYS (Demo Structure)")
    print("="*70)
    print("\nTo run actual backtest, you need:")
    print("- Hourly DataFrame with all required features")
    print("- 'day_type' column with labels: 'complete', 'none'")
    print("\nExample usage:")
    print("  fsi = FuzzySnowInference()")
    print("  results = backtest(hourly_dataframe_with_labels, fsi, threshold=0.5)")
    print("\nBinary classification: adhesion ≥ 0.5 → complete, < 0.5 → none")
    print("\nAdjust threshold based on confusion matrix results.")
    print()


# =====================================================================
# 5) HYBRID THRESHOLD EVALUATION
# =====================================================================
def evaluate_hybrid(snow_df, fsi, thresh_list=(0.3, 0.5, 0.7)):
    """
    Evaluate hybrid predictions with different thresholds.
    
    Args:
        snow_df: DataFrame with snow season data and predictions
        fsi: FuzzySnowInference instance
        thresh_list: List of thresholds to test
        
    Returns:
        dict: MAE for each threshold
    """
    out = {}
    snow_df = snow_df.copy()
    snow_df['fuzzy_snow_adhesion'] = fsi.predict(snow_df)
    
    for t in thresh_list:
        tmp = fsi.create_hybrid_predictions(snow_df, threshold=t)
        mae = np.mean(np.abs(tmp['pv_w'] - tmp['pv_pred_hybrid']))
        out[t] = mae
    
    return out


def test_hybrid_evaluation_demo():
    """
    Demonstrate hybrid threshold evaluation structure.
    """
    print("\n" + "="*70)
    print("5) HYBRID THRESHOLD EVALUATION (Demo Structure)")
    print("="*70)
    print("\nTo evaluate hybrid predictions, you need:")
    print("- snow_df with columns: pv_w, pv_pred_clear, pv_pred_snow")
    print("\nExample usage:")
    print("  fsi = FuzzySnowInference()")
    print("  results = evaluate_hybrid(snow_df, fsi)")
    print("  print(results)  # {0.3: mae1, 0.5: mae2, 0.7: mae3}")
    print("\nChoose threshold that minimizes MAE during snow season.")
    print()


# =====================================================================
# 6) SENSITIVITY TESTS - Robustness
# =====================================================================
def jitter(r, pct=0.1):
    """
    Add random noise to input values.
    
    Args:
        r: Series with input features
        pct: Percentage of variation (default 10%)
        
    Returns:
        dict: Jittered input values
    """
    j = r.copy()
    for k in ['snowfall_2d', 'temp_2m', 'shortfall', 'snow_depth_today',
              'irradiance', 'cloud_cover', 'wind_speed', 'temp_spread']:
        val = float(r[k])
        if k == 'temp_2m':
            j[k] = val + np.random.uniform(-1, 1)  # °C wiggle
        else:
            j[k] = val * (1 + np.random.uniform(-pct, pct))
    return j


def test_sensitivity():
    """Test robustness to small input perturbations."""
    print("\n" + "="*70)
    print("6) SENSITIVITY TESTS - ROBUSTNESS")
    print("="*70)
    
    fsi = FuzzySnowInference()
    
    # Use case 2 from smoke tests (moderate snow scenario)
    row = pd.Series(dict(
        snowfall_2d=3, temp_2m=0, shortfall=180000, snow_depth_today=0.2,
        irradiance=200, cloud_cover=90, wind_speed=1, temp_spread=3
    ))
    
    base = fsi.compute_adhesion(row)
    
    # Run 50 samples with 10% jitter
    np.random.seed(42)  # Reproducibility
    samps = [fsi.compute_adhesion(pd.Series(jitter(row, 0.1))) for _ in range(50)]
    
    print(f"\nBase adhesion: {base:.3f}")
    print(f"With 10% input jitter (50 samples):")
    print(f"  Mean: {np.mean(samps):.3f}")
    print(f"  Std:  {np.std(samps):.3f}")
    print(f"  Min:  {np.min(samps):.3f}")
    print(f"  Max:  {np.max(samps):.3f}")
    print("\nLow std deviation indicates robust system.")
    print()


# =====================================================================
# 7) RULE COVERAGE AND REDUNDANCY
# =====================================================================
def test_rule_coverage_demo():
    """
    Demonstrate rule coverage analysis structure.
    """
    print("\n" + "="*70)
    print("7) RULE COVERAGE AND REDUNDANCY (Demo Structure)")
    print("="*70)
    print("\nTo analyze rule coverage:")
    print("1. For each winter hour, compute membership in each linguistic category")
    print("2. Track which combination of memberships activate which rules")
    print("3. Count rule activation frequency across all hours")
    print("\nExample approach:")
    print("- Extract membership values from fuzzy variables")
    print("- Log which rules have non-zero activation strength")
    print("- Identify rules that are never or rarely triggered")
    print("\nThis helps find:")
    print("- Redundant rules (similar conditions)")
    print("- Unused rules (unreachable conditions)")
    print("- Coverage gaps (missing important scenarios)")
    print()


# =====================================================================
# MAIN TEST RUNNER
# =====================================================================
def run_all_tests():
    """Run all test suites."""
    print("\n" + "="*70)
    print("FUZZY SNOW INFERENCE SYSTEM - TEST SUITE")
    print("="*70)
    
    test_smoke_tests()
    test_rule_triggers()
    test_monotonicity()
    test_backtest_demo()
    test_hybrid_evaluation_demo()
    test_sensitivity()
    test_rule_coverage_demo()
    
    print("\n" + "="*70)
    print("ALL TESTS COMPLETED")
    print("="*70)
    print()


if __name__ == '__main__':
    run_all_tests()
