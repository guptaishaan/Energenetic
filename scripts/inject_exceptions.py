#!/usr/bin/env python3
"""Inject realistic exceptions into clean interval meter data."""

import argparse
import json
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

# Add the project root to the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from mdm_agent.schema.types import ExceptionRecord, ExceptionType
from mdm_agent.utils.seed import set_global_seed
from mdm_agent.io.writer import write_df, write_jsonl


def inject_missing_intervals(df: pd.DataFrame, missing_rate: float) -> tuple[pd.DataFrame, list]:
    """Inject missing intervals by removing selected timestamps.
    
    Args:
        df: Clean DataFrame
        missing_rate: Rate of intervals to make missing
        
    Returns:
        Tuple of (modified DataFrame, list of exception records)
    """
    exceptions = []
    modified_df = df.copy()
    
    # Group by meter
    for meter_id, meter_df in df.groupby('meter_id'):
        # Select random intervals to make missing
        n_missing = int(len(meter_df) * missing_rate)
        if n_missing == 0:
            continue
            
        missing_indices = np.random.choice(meter_df.index, size=n_missing, replace=False)
        
        # Create exception records for consecutive missing intervals
        missing_timestamps = meter_df.loc[missing_indices, 'timestamp'].sort_values()
        
        # Group consecutive timestamps
        current_start = None
        current_end = None
        
        for ts in missing_timestamps:
            if current_start is None:
                current_start = ts
                current_end = ts
            elif (ts - current_end).total_seconds() <= 900:  # 15 minutes
                current_end = ts
            else:
                # Create exception for the previous group
                exception = ExceptionRecord(
                    id=str(uuid.uuid4()),
                    meter_id=meter_id,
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
                meter_id=meter_id,
                start_ts=current_start,
                end_ts=current_end,
                etype=ExceptionType.MISSING_INTERVAL,
                details={"n_intervals": int((current_end - current_start).total_seconds() / 900) + 1}
            )
            exceptions.append(exception)
        
        # Remove the missing intervals from the data
        modified_df = modified_df.drop(missing_indices)
    
    return modified_df, exceptions


def inject_spikes(df: pd.DataFrame, spike_rate: float) -> tuple[pd.DataFrame, list]:
    """Inject spikes by multiplying selected values by a large factor.
    
    Args:
        df: Clean DataFrame
        spike_rate: Rate of intervals to spike
        
    Returns:
        Tuple of (modified DataFrame, list of exception records)
    """
    exceptions = []
    modified_df = df.copy()
    
    # Group by meter
    for meter_id, meter_df in df.groupby('meter_id'):
        # Select random intervals to spike
        n_spikes = int(len(meter_df) * spike_rate)
        if n_spikes == 0:
            continue
            
        spike_indices = np.random.choice(meter_df.index, size=n_spikes, replace=False)
        
        for idx in spike_indices:
            # Create spike by multiplying by 6-12x
            spike_factor = np.random.uniform(6, 12)
            original_value = modified_df.loc[idx, 'kwh']
            modified_df.loc[idx, 'kwh'] = original_value * spike_factor
            
            # Create exception record
            exception = ExceptionRecord(
                id=str(uuid.uuid4()),
                meter_id=meter_id,
                start_ts=modified_df.loc[idx, 'timestamp'],
                end_ts=modified_df.loc[idx, 'timestamp'],
                etype=ExceptionType.SPIKE,
                details={
                    "spike_factor": spike_factor,
                    "original_value": original_value,
                    "spike_value": modified_df.loc[idx, 'kwh']
                }
            )
            exceptions.append(exception)
    
    return modified_df, exceptions


def inject_rollovers(df: pd.DataFrame, rollover_rate: float) -> tuple[pd.DataFrame, list]:
    """Inject rollovers by simulating register rollover events.
    
    Args:
        df: Clean DataFrame
        rollover_rate: Rate of meters to have rollovers
        
    Returns:
        Tuple of (modified DataFrame, list of exception records)
    """
    exceptions = []
    modified_df = df.copy()
    
    # Select meters to have rollovers
    unique_meters = df['meter_id'].unique()
    n_rollovers = int(len(unique_meters) * rollover_rate)
    
    if n_rollovers == 0:
        return modified_df, exceptions
    
    rollover_meters = np.random.choice(unique_meters, size=n_rollovers, replace=False)
    
    for meter_id in rollover_meters:
        meter_df = modified_df[modified_df['meter_id'] == meter_id].copy()
        
        # Select a random point for rollover (not too early or late)
        rollover_idx = np.random.randint(len(meter_df) // 4, 3 * len(meter_df) // 4)
        rollover_row = meter_df.iloc[rollover_idx]
        
        # Create rollover: set one interval very high, then near zero
        rollover_value = np.random.uniform(50, 100)  # Very high value
        modified_df.loc[rollover_row.name, 'kwh'] = rollover_value
        
        # Set next few intervals to near zero
        next_indices = meter_df.index[rollover_idx + 1:rollover_idx + 5]
        for idx in next_indices:
            if idx in modified_df.index:
                modified_df.loc[idx, 'kwh'] = np.random.uniform(0.01, 0.1)
        
        # Create exception record
        exception = ExceptionRecord(
            id=str(uuid.uuid4()),
            meter_id=meter_id,
            start_ts=rollover_row['timestamp'],
            end_ts=meter_df.iloc[min(rollover_idx + 4, len(meter_df) - 1)]['timestamp'],
            etype=ExceptionType.ROLLOVER,
            details={
                "rollover_value": rollover_value,
                "n_affected_intervals": min(5, len(meter_df) - rollover_idx)
            }
        )
        exceptions.append(exception)
    
    return modified_df, exceptions


def main():
    """Main function to inject exceptions."""
    parser = argparse.ArgumentParser(description="Inject exceptions into clean interval data")
    parser.add_argument("--in", dest="input_path", type=str, required=True, help="Input clean data file")
    parser.add_argument("--out", type=str, required=True, help="Output file path")
    parser.add_argument("--exceptions", type=str, required=True, help="Output exceptions file path")
    parser.add_argument("--missing-rate", type=float, default=0.01, help="Rate of missing intervals")
    parser.add_argument("--spike-rate", type=float, default=0.005, help="Rate of spike intervals")
    parser.add_argument("--rollover-rate", type=float, default=0.0005, help="Rate of meters with rollovers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    # Set random seed
    set_global_seed(args.seed)
    
    # Load clean data
    print(f"Loading clean data from: {args.input_path}")
    df = pd.read_parquet(args.input_path)
    
    print(f"Original data shape: {df.shape}")
    print(f"Original usage range: {df['kwh'].min():.3f} - {df['kwh'].max():.3f} kWh")
    
    all_exceptions = []
    
    # Inject missing intervals
    print(f"Injecting missing intervals (rate: {args.missing_rate})")
    df, missing_exceptions = inject_missing_intervals(df, args.missing_rate)
    all_exceptions.extend(missing_exceptions)
    print(f"  Created {len(missing_exceptions)} missing interval exceptions")
    
    # Inject spikes
    print(f"Injecting spikes (rate: {args.spike_rate})")
    df, spike_exceptions = inject_spikes(df, args.spike_rate)
    all_exceptions.extend(spike_exceptions)
    print(f"  Created {len(spike_exceptions)} spike exceptions")
    
    # Inject rollovers
    print(f"Injecting rollovers (rate: {args.rollover_rate})")
    df, rollover_exceptions = inject_rollovers(df, args.rollover_rate)
    all_exceptions.extend(rollover_exceptions)
    print(f"  Created {len(rollover_exceptions)} rollover exceptions")
    
    # Write modified data
    write_df(df, args.out)
    
    # Write exceptions
    exception_dicts = [exc.model_dump() for exc in all_exceptions]
    write_jsonl(exception_dicts, args.exceptions)
    
    print(f"\nFinal data shape: {df.shape}")
    print(f"Final usage range: {df['kwh'].min():.3f} - {df['kwh'].max():.3f} kWh")
    print(f"Total exceptions created: {len(all_exceptions)}")
    print(f"Modified data written to: {args.out}")
    print(f"Exceptions written to: {args.exceptions}")


if __name__ == "__main__":
    main() 