import requests
import pandas as pd
from datetime import datetime, timedelta


USGS_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"


def fetch_recent_earthquakes(days: int = 7, min_magnitude: float = 6.5) -> pd.DataFrame:
    """
    Fetch recent earthquakes from USGS API.
    Returns a DataFrame with the same columns as the training dataset.
    """
    end_time = datetime.utcnow()
    start_time = end_time - timedelta(days=days)

    params = {
        "format": "geojson",
        "starttime": start_time.strftime("%Y-%m-%d"),
        "endtime": end_time.strftime("%Y-%m-%d"),
        "minmagnitude": min_magnitude,
        "orderby": "time"
    }

    try:
        response = requests.get(USGS_URL, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        raise ConnectionError(f"Failed to fetch USGS data: {e}")

    features = data.get("features", [])

    if not features:
        return pd.DataFrame()

    records = []
    for feature in features:
        props = feature["properties"]
        coords = feature["geometry"]["coordinates"]

        records.append({
            "place":     props.get("place", "Unknown"),
            "time":      datetime.utcfromtimestamp(props["time"] / 1000).strftime("%Y-%m-%d %H:%M:%S"),
            "magnitude": props.get("mag", 0.0) or 0.0,
            "depth":     coords[2] if len(coords) > 2 else 0.0,
            "cdi":       props.get("cdi", 0.0) or 0.0,
            "mmi":       props.get("mmi", 0.0) or 0.0,
            "sig":       props.get("sig", 0.0) or 0.0,
            "latitude":  coords[1],
            "longitude": coords[0],
            "url":       props.get("url", "")
        })

    return pd.DataFrame(records)