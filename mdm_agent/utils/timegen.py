"""Time index generation utilities."""

import pandas as pd


def make_time_index(start: str, days: int, freq: str = "15min") -> pd.DatetimeIndex:
    """Create a time index for the specified period and frequency.
    
    Args:
        start: Start date string (YYYY-MM-DD)
        days: Number of days to generate
        freq: Frequency string (default: "15min")
        
    Returns:
        DatetimeIndex with the specified frequency
    """
    start_dt = pd.to_datetime(start)
    end_dt = start_dt + pd.Timedelta(days=days)
    return pd.date_range(start=start_dt, end=end_dt, freq=freq, inclusive='left') 