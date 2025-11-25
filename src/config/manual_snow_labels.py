"""Manual ground truth labels for fuzzy rule validation.

This module stores manual labels for snow adhesion categories:
- 'complete': Panels fully covered with snow (adhesion ~1.0)
- 'none': Panels clean or minimal snow despite snow conditions (adhesion ~0.0)

Each label is a tuple of (date_string, category).

The 'none' category days are randomly selected from the complete snow days 
(965 days with snowfall > 0 OR snow depth > 0), excluding all manual snow days.
These represent snow conditions where panels remained clean.
"""
from __future__ import annotations
import pandas as pd
import random
from typing import List, Tuple

# Full cover days (25 days) - adhesion coefficient ~0.85-1.0
FULL_COVER_DAYS: List[str] = [
    "2019-02-04", "2019-02-05", "2019-02-06", "2019-02-07", "2019-02-08",
    "2021-01-19", "2021-01-20", "2021-01-26",
    "2022-12-11", "2022-12-12", "2022-12-14", "2022-12-18", "2022-12-19",
    "2023-12-03", "2023-12-04", "2023-12-05",
    "2024-01-20", "2024-01-21", "2024-11-23", "2024-11-24", "2024-11-27",
    "2024-12-26", "2024-12-27",
    "2025-02-15", "2025-02-16",
]

# All manual snow days from manual_snow_days.py (64 days)
ALL_MANUAL_SNOW_DAYS: List[str] = [
    "2019-02-04","2019-02-05","2019-02-06","2019-02-07","2019-02-08",
    "2019-02-09","2019-02-10","2019-04-05","2019-12-05","2019-12-30",
    "2020-01-01","2021-01-07","2021-01-08","2021-01-16","2021-01-19",
    "2021-01-20","2021-01-21","2021-01-22","2021-01-26","2021-02-12",
    "2021-02-13","2021-02-14","2021-04-06","2021-12-03","2021-12-05",
    "2021-12-09","2021-12-12","2021-12-13","2021-12-14","2022-01-07",
    "2022-12-11","2022-12-12","2022-12-14","2022-12-18","2022-12-19",
    "2022-12-20","2023-01-19","2023-01-20","2023-01-24","2023-01-29",
    "2023-01-30","2023-02-26","2023-03-03","2023-12-03","2023-12-04",
    "2023-12-05","2023-12-07","2024-01-13","2024-01-14","2024-01-20",
    "2024-01-21","2024-11-23","2024-11-24","2024-11-27","2024-12-25",
    "2024-12-26","2024-12-27","2024-12-28","2024-12-29","2024-12-30",
    "2024-12-31","2025-01-21","2025-02-15","2025-02-16",
]

def _get_all_snow_days_from_data() -> List[str]:
    """
    Get all 965 snow days from the merged dataset.
    These are days where snowfall > 0 OR snow depth > 0.
    
    NOTE: This function requires the notebook to be run first to generate the data.
    For reproducibility, we'll use a pre-computed list instead.
    """
    # This would require loading the actual data:
    # snow_days = snow_days from the notebook cell
    # return [day.strftime('%Y-%m-%d') for day in snow_days]
    
    # For now, return None to indicate we need the pre-computed list
    return None

# Generate "snow but not covered" days (24 randomly selected)
# These come from the 965 complete snow days, EXCLUDING the 64 manual snow days
# Selection pool: 965 - 64 = 901 potential days
def _get_snow_not_covered_days(all_snow_days: List[str], seed: int = 42) -> List[str]:
    """Get 24 random days from complete snow days, excluding all manual snow days.
    
    Args:
        all_snow_days: List of all 965 snow days from the dataset
        seed: Random seed for reproducible selection
        
    Returns:
        Sorted list of 24 randomly selected dates
    """
    # Remove ALL manual snow days from the complete snow days
    available_days = [day for day in all_snow_days if day not in ALL_MANUAL_SNOW_DAYS]
    
    print(f"Total snow days: {len(all_snow_days)}")
    print(f"Manual snow days to exclude: {len(ALL_MANUAL_SNOW_DAYS)}")
    print(f"Available days for random selection: {len(available_days)}")
    
    random.seed(seed)  # Reproducible selection
    return sorted(random.sample(available_days, 25))

# Placeholder - will be populated when running with actual data
# To populate this, run: python -c "from src.config.manual_snow_labels import populate_snow_not_covered_days; populate_snow_not_covered_days()"
SNOW_NOT_COVERED_DAYS: List[str] = []  # Will be populated from notebook data

# Combined manual labels: (date, category)
MANUAL_LABELS: List[Tuple[str, str]] = (
    [(day, 'complete') for day in FULL_COVER_DAYS] +
    [(day, 'none') for day in SNOW_NOT_COVERED_DAYS]
)


def get_manual_labels_df() -> pd.DataFrame:
    """Return manual labels as a DataFrame with columns: date, category.
    
    Returns:
        DataFrame with 'date' (datetime) and 'category' (str) columns
    """
    df = pd.DataFrame(MANUAL_LABELS, columns=['date', 'category'])
    df['date'] = pd.to_datetime(df['date'])
    return df


def save_manual_labels(output_path: str = "Notebooks/eda_outputs/manual_snow_labels.csv") -> None:
    """Save manual labels to CSV file.
    
    Args:
        output_path: Path to save CSV file (relative to project root)
    """
    import os
    df = get_manual_labels_df()
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    df.to_csv(output_path, index=False)
    print(f"✓ Saved {len(df)} manual labels to: {output_path}")
    print(f"  - Complete cover: {(df['category'] == 'complete').sum()} days")
    print(f"  - None/clean:     {(df['category'] == 'none').sum()} days")


def print_label_summary() -> None:
    """Print summary of manual labels."""
    print("="*70)
    print("MANUAL SNOW ADHESION LABELS")
    print("="*70)
    print(f"\nTotal labeled days: {len(MANUAL_LABELS)}")
    print(f"  - Complete cover (adhesion ~1.0): {len(FULL_COVER_DAYS)} days")
    print(f"  - None/clean (adhesion ~0.0):     {len(SNOW_NOT_COVERED_DAYS)} days")
    print(f"\nComplete cover days ({len(FULL_COVER_DAYS)}):")
    for day in FULL_COVER_DAYS:
        print(f"  {day}")
    print(f"\nSnow but not covered days ({len(SNOW_NOT_COVERED_DAYS)}):")
    for day in SNOW_NOT_COVERED_DAYS:
        print(f"  {day}")
    print("="*70)


__all__ = [
    'MANUAL_LABELS',
    'FULL_COVER_DAYS',
    'SNOW_NOT_COVERED_DAYS',
    'get_manual_labels_df',
    'save_manual_labels',
    'print_label_summary',
]


if __name__ == '__main__':
    # When run directly, print summary and save labels
    print_label_summary()
    print("\nSaving labels to CSV...")
    save_manual_labels()
