"""Exception detection rules for interval meter data."""

import uuid
from typing import List

import pandas as pd

from ..schema.types import ExceptionRecord, ExceptionType


def detect_missing(meter_df: pd.DataFrame, full_index: pd.DatetimeIndex) -> List[ExceptionRecord]:
    """Detect missing intervals by comparing to perfect 15-min grid.
    
    Args:
        meter_df: DataFrame for a single meter
        full_index: Complete time index for the period
        
    Returns:
        List of ExceptionRecord objects for missing intervals
    """
    exceptions = []
    
    # Create expected timestamps for this meter
    expected_timestamps = set(full_index)
    actual_timestamps = set(meter_df['timestamp'])
    missing_timestamps = expected_timestamps - actual_timestamps
    
    if not missing_timestamps:
        return exceptions
    
    # Group consecutive missing timestamps
    missing_sorted = sorted(missing_timestamps)
    current_start = None
    current_end = None
    
    for ts in missing_sorted:
        if current_start is None:
            current_start = ts
            current_end = ts
        elif (ts - current_end).total_seconds() <= 900:  # 15 minutes
            current_end = ts
        else:
            # Create exception for the previous group
            exception = ExceptionRecord(
                id=str(uuid.uuid4()),
                meter_id=meter_df['meter_id'].iloc[0],
                start_ts=current_start,
                end_ts=current_end,
                etype=ExceptionType.MISSING_INTERVAL,
                details={"n_intervals": int((current_end - current_start).total_seconds() / 900) + 1}
            )
            exceptions.append(exception)
            
            # Start new group
            current_start = ts
            current_end = ts
    
    # Handle the last group
    if current_start is not None:
        exception = ExceptionRecord(
            id=str(uuid.uuid4()),
            meter_id=meter_df['meter_id'].iloc[0],
            start_ts=current_start,
            end_ts=current_end,
            etype=ExceptionType.MISSING_INTERVAL,
            details={"n_intervals": int((current_end - current_start).total_seconds() / 900) + 1}
        )
        exceptions.append(exception)
    
    return exceptions


def detect_spikes(meter_df: pd.DataFrame) -> List[ExceptionRecord]:
    """Detect spikes using rolling median comparison.
    
    Args:
        meter_df: DataFrame for a single meter
        
    Returns:
        List of ExceptionRecord objects for spikes
    """
    exceptions = []
    
    if len(meter_df) < 5:
        return exceptions
    
    # Calculate rolling median with window=5
    rolling_median = meter_df['kwh'].rolling(window=5, center=True, min_periods=3).median()
    
    # Flag spikes: kwh > 4 * rolling_median
    spike_mask = meter_df['kwh'] > 4 * rolling_median
    
    # Additional check: spike should be significantly higher than neighbors
    for idx in meter_df[spike_mask].index:
        current_value = meter_df.loc[idx, 'kwh']
        current_median = rolling_median.loc[idx]
        
        # Skip if median is NaN or very small
        if pd.isna(current_median) or current_median < 0.01:
            continue
        
        # Calculate spike factor
        spike_factor = current_value / current_median
        
        # Only flag if spike factor is reasonable (not infinite)
        if spike_factor < 100:  # Sanity check
            exception = ExceptionRecord(
                id=str(uuid.uuid4()),
                meter_id=meter_df['meter_id'].iloc[0],
                start_ts=meter_df.loc[idx, 'timestamp'],
                end_ts=meter_df.loc[idx, 'timestamp'],
                etype=ExceptionType.SPIKE,
                details={
                    "spike_factor": spike_factor,
                    "spike_value": current_value,
                    "median_value": current_median
                }
            )
            exceptions.append(exception)
    
    return exceptions


def detect_rollovers(meter_df: pd.DataFrame) -> List[ExceptionRecord]:
    """Detect rollovers using heuristic pattern matching.
    
    Args:
        meter_df: DataFrame for a single meter
        
    Returns:
        List of ExceptionRecord objects for rollovers
    """
    exceptions = []
    
    if len(meter_df) < 10:
        return exceptions
    
    # Calculate differences between consecutive intervals
    meter_df = meter_df.sort_values('timestamp').reset_index(drop=True)
    meter_df['kwh_diff'] = meter_df['kwh'].diff()
    
    # Look for large positive jumps followed by abnormally low/zero sequences
    for i in range(1, len(meter_df) - 5):
        current_diff = meter_df.loc[i, 'kwh_diff']
        current_value = meter_df.loc[i, 'kwh']
        
        # Check for large positive jump
        if current_diff > 20:  # Large positive jump
            # Check if next few intervals are abnormally low
            next_values = meter_df.loc[i+1:i+5, 'kwh']
            if len(next_values) > 0 and next_values.mean() < 0.5:  # Low subsequent values
                
                # Create rollover exception
                exception = ExceptionRecord(
                    id=str(uuid.uuid4()),
                    meter_id=meter_df['meter_id'].iloc[0],
                    start_ts=meter_df.loc[i, 'timestamp'],
                    end_ts=meter_df.loc[i+4, 'timestamp'] if i+4 < len(meter_df) else meter_df.loc[len(meter_df)-1, 'timestamp'],
                    etype=ExceptionType.ROLLOVER,
                    details={
                        "jump_value": current_diff,
                        "rollover_value": current_value,
                        "n_affected_intervals": min(5, len(meter_df) - i)
                    }
                )
                exceptions.append(exception)
    
    return exceptions


def run_detection(df: pd.DataFrame, full_index: pd.DatetimeIndex) -> List[ExceptionRecord]:
    """Run all detection algorithms on the dataset.
    
    Args:
        df: DataFrame with interval data
        full_index: Complete time index for the period
        
    Returns:
        List of all detected ExceptionRecord objects
    """
    all_exceptions = []
    
    # Group by meter and run detection
    for meter_id, meter_df in df.groupby('meter_id'):
        # Detect missing intervals
        missing_exceptions = detect_missing(meter_df, full_index)
        all_exceptions.extend(missing_exceptions)
        
        # Detect spikes
        spike_exceptions = detect_spikes(meter_df)
        all_exceptions.extend(spike_exceptions)
        
        # Detect rollovers
        rollover_exceptions = detect_rollovers(meter_df)
        all_exceptions.extend(rollover_exceptions)
    
    return all_exceptions 