"""Rule-based fix strategies for common exceptions."""

import numpy as np
import pandas as pd
from typing import List

from .base import FixStrategy
from ..schema.types import ExceptionRecord, Patch, ExceptionType


class RuleBasedStrategy(FixStrategy):
    """Rule-based strategy using simple heuristics."""
    
    def propose(self, df_meter: pd.DataFrame, exception: ExceptionRecord) -> Patch:
        """Propose a fix using rule-based heuristics.
        
        Args:
            df_meter: DataFrame for the meter with the exception
            exception: The exception to fix
            
        Returns:
            Patch object with the proposed fix
        """
        if exception.etype == ExceptionType.MISSING_INTERVAL:
            return self._fix_missing_interval(df_meter, exception)
        elif exception.etype == ExceptionType.SPIKE:
            return self._fix_spike(df_meter, exception)
        elif exception.etype == ExceptionType.ROLLOVER:
            return self._fix_rollover(df_meter, exception)
        else:
            raise ValueError(f"Unknown exception type: {exception.etype}")
    
    def _fix_missing_interval(self, df_meter: pd.DataFrame, exception: ExceptionRecord) -> Patch:
        """Fix missing intervals using historical averages."""
        # Get the missing timestamps
        missing_timestamps = pd.date_range(
            start=exception.start_ts, 
            end=exception.end_ts, 
            freq='15min'
        )
        
        # Get historical data (last 7 days)
        historical_start = exception.start_ts - pd.Timedelta(days=7)
        historical_data = df_meter[
            (df_meter['timestamp'] >= historical_start) & 
            (df_meter['timestamp'] < exception.start_ts)
        ]
        
        before_values = []
        after_values = []
        
        for ts in missing_timestamps:
            # Find same hour in historical data
            hour = ts.hour
            minute = ts.minute
            
            # Get values from same hour over the last 7 days
            same_hour_data = historical_data[
                (historical_data['timestamp'].dt.hour == hour) &
                (historical_data['timestamp'].dt.minute == minute)
            ]
            
            if len(same_hour_data) > 0:
                # Use average of same hour
                fill_value = same_hour_data['kwh'].mean()
            else:
                # Fallback: use average of same day hour
                same_day_hour_data = historical_data[
                    historical_data['timestamp'].dt.hour == hour
                ]
                if len(same_day_hour_data) > 0:
                    fill_value = same_day_hour_data['kwh'].mean()
                else:
                    # Final fallback: use overall average
                    fill_value = historical_data['kwh'].mean()
            
            before_values.append(0.0)  # Missing intervals have no value
            after_values.append(max(0.01, fill_value))  # Ensure non-negative
        
        return Patch(
            exception_id=exception.id,
            meter_id=exception.meter_id,
            timestamps=list(missing_timestamps),
            before_values=before_values,
            after_values=after_values,
            method="rule_based_missing",
            confidence=0.7,
            reason=f"Filled missing intervals using historical average of same hour over {len(historical_data)} historical intervals",
            constraints_passed=self.check_constraints(before_values, after_values)
        )
    
    def _fix_spike(self, df_meter: pd.DataFrame, exception: ExceptionRecord) -> Patch:
        """Fix spikes using median of immediate neighbors."""
        # Find the spike timestamp
        spike_ts = exception.start_ts
        
        # Get surrounding data
        window_start = spike_ts - pd.Timedelta(hours=2)
        window_end = spike_ts + pd.Timedelta(hours=2)
        
        window_data = df_meter[
            (df_meter['timestamp'] >= window_start) &
            (df_meter['timestamp'] <= window_end) &
            (df_meter['timestamp'] != spike_ts)
        ]
        
        if len(window_data) > 0:
            # Use median of surrounding values
            fill_value = window_data['kwh'].median()
        else:
            # Fallback: use overall median
            fill_value = df_meter['kwh'].median()
        
        # Get the original spike value
        spike_data = df_meter[df_meter['timestamp'] == spike_ts]
        if len(spike_data) > 0:
            original_value = spike_data['kwh'].iloc[0]
        else:
            original_value = 0.0
        
        return Patch(
            exception_id=exception.id,
            meter_id=exception.meter_id,
            timestamps=[spike_ts],
            before_values=[original_value],
            after_values=[max(0.01, fill_value)],
            method="rule_based_spike",
            confidence=0.8,
            reason=f"Replaced spike with median of {len(window_data)} surrounding intervals",
            constraints_passed=self.check_constraints([original_value], [fill_value])
        )
    
    def _fix_rollover(self, df_meter: pd.DataFrame, exception: ExceptionRecord) -> Patch:
        """Fix rollovers by redistributing energy around the rollover point."""
        # Get the rollover period
        rollover_start = exception.start_ts
        rollover_end = exception.end_ts
        
        # Get data around the rollover
        window_start = rollover_start - pd.Timedelta(hours=1)
        window_end = rollover_end + pd.Timedelta(hours=1)
        
        window_data = df_meter[
            (df_meter['timestamp'] >= window_start) &
            (df_meter['timestamp'] <= window_end)
        ].sort_values('timestamp')
        
        if len(window_data) < 3:
            # Not enough data, use simple approach
            return self._fix_spike(df_meter, exception)
        
        # Calculate total energy in the window
        total_energy = window_data['kwh'].sum()
        
        # Redistribute energy evenly across the window
        n_intervals = len(window_data)
        avg_energy = total_energy / n_intervals
        
        # Create the fix
        before_values = window_data['kwh'].tolist()
        after_values = [max(0.01, avg_energy)] * n_intervals
        
        return Patch(
            exception_id=exception.id,
            meter_id=exception.meter_id,
            timestamps=window_data['timestamp'].tolist(),
            before_values=before_values,
            after_values=after_values,
            method="rule_based_rollover",
            confidence=0.6,
            reason=f"Redistributed {total_energy:.2f} kWh evenly across {n_intervals} intervals around rollover",
            constraints_passed=self.check_constraints(before_values, after_values)
        ) 