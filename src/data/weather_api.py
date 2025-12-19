"""
Weather data fetching from Open-Meteo API.
"""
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


def fetch_weather_data(
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    variables: list = None
) -> pd.DataFrame:
    """
    Fetch hourly weather data from Open-Meteo archive API.
    
    Args:
        latitude: Location latitude
        longitude: Location longitude
        start_date: Start date in 'YYYY-MM-DD' format
        end_date: End date in 'YYYY-MM-DD' format
        variables: List of weather variables to fetch
        
    Returns:
        DataFrame with hourly weather data
    """
    if openmeteo_requests is None or requests_cache is None or retry is None:
        raise ImportError(
            "openmeteo_requests, requests_cache, and retry-requests are required. "
            "Install with `pip install openmeteo-requests requests-cache retry-requests`."
        )
    if variables is None:
        variables = [
            "temperature_2m", "wind_speed_10m", "snow_depth", "snowfall",
            "temperature_2m_spread", "global_tilted_irradiance",
            "direct_normal_irradiance", "diffuse_radiation", "direct_radiation",
            "shortwave_radiation", "cloud_cover", "cloud_cover_low",
            "cloud_cover_mid", "cloud_cover_high"
        ]
    
    # Setup API client with cache and retry
    session = requests_cache.CachedSession('.cache', expire_after=3600)
    retry_session = retry(session, retries=5, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session)
    
    # API parameters
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": variables
    }
    
    # Fetch data
    responses = openmeteo.weather_api(url, params=params)
    response = responses[0]
    
    # Process hourly data
    hourly = response.Hourly()
    hourly_data = {
        "date": pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left"
        )
    }
    
    # Extract all variables
    for i, var in enumerate(variables):
        hourly_data[var] = hourly.Variables(i).ValuesAsNumpy()
    
    return pd.DataFrame(data=hourly_data)


def get_default_weather_variables() -> list:
    """
    Get the default list of weather variables.
    
    Returns:
        List of weather variable names
    """
    return [
        "temperature_2m",
        "wind_speed_10m",
        "snow_depth",
        "snowfall",
        "temperature_2m_spread",
        "global_tilted_irradiance",
        "direct_normal_irradiance",
        "diffuse_radiation",
        "direct_radiation",
        "shortwave_radiation",
        "cloud_cover",
        "cloud_cover_low",
        "cloud_cover_mid",
        "cloud_cover_high"
    ]
