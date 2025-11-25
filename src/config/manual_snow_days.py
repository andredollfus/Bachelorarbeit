"""Manually curated snow-cover calendar days.

This module stores a canonical list of dates (ISO strings) which should be
treated as snow-cover days for the analysis. It exposes the raw string list
and a small helper to return a pandas.DatetimeIndex at midnight for easy use.

Keep this file under version control so the dates can be reviewed and updated
without editing notebooks.
"""
from __future__ import annotations
import pandas as pd
from typing import List

manual_days_list: List[str] = [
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


def get_manual_days() -> "pandas.DatetimeIndex":
    """Return the manual days as a pandas.DatetimeIndex at midnight.

    This helper avoids repeating the parsing logic in notebooks.
    """
    

    return pd.to_datetime(manual_days_list).floor("D")


__all__ = ["manual_days_list", "get_manual_days"]
