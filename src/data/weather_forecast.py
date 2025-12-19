"""
Weather forecast utilities for day-ahead PV analysis.
"""
from __future__ import annotations

from typing import Iterable, Optional

import pandas as pd

# Optional imports so the module can be imported without the dependency.
try:
    import openmeteo_requests
    import requests_cache
    from retry_requests import retry
except ImportError:  # pragma: no cover - optional dependency
    openmeteo_requests = None
    requests_cache = None
    retry = None

from .weather_api import get_default_weather_variables


def fetch_weather_forecast(
    latitude: float,
    longitude: float,
    hours: int = 48,
    variables: Optional[Iterable[str]] = None,
    forecast_days: int = 2,
) -> pd.DataFrame:
    """
    Fetch hourly weather forecast data from the Open-Meteo API.

    Args:
        latitude: Location latitude.
        longitude: Location longitude.
        hours: Number of forecast hours to return (trimmed from the API response).
        variables: Iterable of weather variables to request. Uses the default
            model feature set when omitted.
        forecast_days: Number of forecast days to request from the API.

    Returns
    -------
    DataFrame
        Frame with a UTC ``date`` column and the requested weather variables.
    """
    if openmeteo_requests is None or requests_cache is None or retry is None:
        raise ImportError(
            "openmeteo_requests, requests_cache, and retry-requests are required. "
            "Install with `pip install openmeteo-requests requests-cache retry-requests`."
        )
    if variables is None:
        variables = get_default_weather_variables()

    session = requests_cache.CachedSession(".cache", expire_after=300)
    retry_session = retry(session, retries=3, backoff_factor=0.2)
    client = openmeteo_requests.Client(session=retry_session)

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "forecast_days": forecast_days,
        "hourly": list(variables),
    }

    responses = client.weather_api(url, params=params)
    response = responses[0]
    hourly = response.Hourly()

    data = {
        "date": pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left",
        )
    }

    for i, var in enumerate(variables):
        data[var] = hourly.Variables(i).ValuesAsNumpy()

    df = pd.DataFrame(data)
    if hours:
        df = df.iloc[:hours]
    return df
