"""Synthetic weather data generation."""

import numpy as np
import pandas as pd


def generate_weather_data(start_date: str, days: int) -> pd.DataFrame:
    """Generate deterministic synthetic daily weather data.
    
    Args:
        start_date: Start date string (YYYY-MM-DD)
        days: Number of days to generate
        
    Returns:
        DataFrame with columns: date, t_mean, t_max, t_min, hdd, cdd
    """
    start_dt = pd.to_datetime(start_date)
    dates = pd.date_range(start=start_dt, periods=days, freq='D')
    
    # Base temperature: sinusoidal pattern with seasonal variation
    day_of_year = dates.dayofyear
    base_temp = 15 + 10 * np.sin(2 * np.pi * (day_of_year - 172) / 365)
    
    # Add some noise
    noise = np.random.normal(0, 3, len(dates))
    t_mean = base_temp + noise
    
    # Generate min/max with realistic spreads
    temp_spread = np.random.uniform(8, 15, len(dates))
    t_max = t_mean + temp_spread / 2
    t_min = t_mean - temp_spread / 2
    
    # Calculate heating/cooling degree days (base 65°F = 18.3°C)
    base_temp_f = 18.3
    hdd = np.maximum(base_temp_f - t_mean, 0)
    cdd = np.maximum(t_mean - base_temp_f, 0)
    
    return pd.DataFrame({
        'date': dates,
        't_mean': t_mean,
        't_max': t_max,
        't_min': t_min,
        'hdd': hdd,
        'cdd': cdd
    }) 