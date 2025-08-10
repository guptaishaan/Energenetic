"""Data loading utilities."""

import json
from pathlib import Path
from typing import Optional

import pandas as pd

from ..utils.weather import generate_weather_data


def load_intervals(path: str) -> pd.DataFrame:
    """Load interval meter data from file.
    
    Args:
        path: Path to the data file (CSV or Parquet)
        
    Returns:
        DataFrame with columns: meter_id, timestamp, kwh
        
    Raises:
        ValueError: If required columns are missing or data is invalid
    """
    file_path = Path(path)
    
    if file_path.suffix.lower() == '.csv':
        df = pd.read_csv(path)
    elif file_path.suffix.lower() == '.parquet':
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    # Ensure required columns exist
    required_cols = ['meter_id', 'timestamp', 'kwh']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Convert timestamp to datetime and ensure UTC
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    if df['timestamp'].dt.tz is not None:
        df['timestamp'] = df['timestamp'].dt.tz_localize(None)
    
    # Sort by meter_id and timestamp
    df = df.sort_values(['meter_id', 'timestamp']).reset_index(drop=True)
    
    return df


def load_weather(path: Optional[str] = None, start_date: str = "2024-01-01", days: int = 30) -> pd.DataFrame:
    """Load weather data from file or generate synthetic data.
    
    Args:
        path: Path to weather data file (optional)
        start_date: Start date for synthetic data generation
        days: Number of days for synthetic data generation
        
    Returns:
        DataFrame with weather data
    """
    if path and Path(path).exists():
        return pd.read_csv(path)
    else:
        return generate_weather_data(start_date, days)


def load_exceptions(path: str) -> list:
    """Load exception records from JSONL file.
    
    Args:
        path: Path to JSONL file with exception records
        
    Returns:
        List of exception records
    """
    exceptions = []
    with open(path, 'r') as f:
        for line in f:
            if line.strip():
                exceptions.append(json.loads(line))
    return exceptions 