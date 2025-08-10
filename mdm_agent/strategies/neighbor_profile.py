"""Neighbor profile strategy using similar meters for filling missing data."""

import numpy as np
import pandas as pd
from typing import List

from .base import FixStrategy
from ..schema.types import ExceptionRecord, Patch, ExceptionType


class NeighborProfileStrategy(FixStrategy):
    """Neighbor profile strategy using similar meters."""
    
    def __init__(self, all_meters_df: pd.DataFrame = None):
        """Initialize with all meters data for neighbor analysis.
        
        Args:
            all_meters_df: DataFrame containing all meters data
        """
        self.all_meters_df = all_meters_df
    
    def propose(self, df_meter: pd.DataFrame, exception: ExceptionRecord) -> Patch:
        """Propose a fix using neighbor meter profiles.
        
        Args:
            df_meter: DataFrame for the meter with the exception
            exception: The exception to fix
            
        Returns:
            Patch object with the proposed fix
        """
        if exception.etype == ExceptionType.MISSING_INTERVAL:
            return self._fix_missing_with_neighbors(df_meter, exception)
        elif exception.etype == ExceptionType.SPIKE:
            return self._fix_spike_with_neighbors(df_meter, exception)
        else:
            # For rollovers, fallback to rule-based
            from .rule_based import RuleBasedStrategy
            rule_strategy = RuleBasedStrategy()
            return rule_strategy.propose(df_meter, exception)
    
    def _fix_missing_with_neighbors(self, df_meter: pd.DataFrame, exception: ExceptionRecord) -> Patch:
        """Fix missing intervals using neighbor meter profiles."""
        if self.all_meters_df is None:
            # Fallback to rule-based if no neighbor data
            from .rule_based import RuleBasedStrategy
            rule_strategy = RuleBasedStrategy()
            return rule_strategy.propose(df_meter, exception)
        
        # Get the missing timestamps
        missing_timestamps = pd.date_range(
            start=exception.start_ts, 
            end=exception.end_ts, 
            freq='15min'
        )
        
        # Get neighbor data for the same timestamps
        neighbor_data = self.all_meters_df[
            (self.all_meters_df['timestamp'].isin(missing_timestamps)) &
            (self.all_meters_df['meter_id'] != exception.meter_id)
        ]
        
        if len(neighbor_data) == 0:
            # Fallback to rule-based
            from .rule_based import RuleBasedStrategy
            rule_strategy = RuleBasedStrategy()
            return rule_strategy.propose(df_meter, exception)
        
        before_values = []
        after_values = []
        
        for ts in missing_timestamps:
            # Get values from all neighbors at this timestamp
            neighbor_values = neighbor_data[neighbor_data['timestamp'] == ts]['kwh']
            
            if len(neighbor_values) > 0:
                # Use median of neighbor values
                fill_value = neighbor_values.median()
                confidence = min(0.9, 0.5 + 0.4 * (len(neighbor_values) / 10))  # More neighbors = higher confidence
            else:
                # Fallback to rule-based
                from .rule_based import RuleBasedStrategy
                rule_strategy = RuleBasedStrategy()
                return rule_strategy.propose(df_meter, exception)
            
            before_values.append(0.0)  # Missing intervals
            after_values.append(max(0.01, fill_value))
        
        return Patch(
            exception_id=exception.id,
            meter_id=exception.meter_id,
            timestamps=list(missing_timestamps),
            before_values=before_values,
            after_values=after_values,
            method="neighbor_profile_missing",
            confidence=confidence,
            reason=f"Filled missing intervals using median of {len(neighbor_data['meter_id'].unique())} neighbor meters",
            constraints_passed=self.check_constraints(before_values, after_values)
        )
    
    def _fix_spike_with_neighbors(self, df_meter: pd.DataFrame, exception: ExceptionRecord) -> Patch:
        """Fix spikes using neighbor meter profiles."""
        if self.all_meters_df is None:
            # Fallback to rule-based
            from .rule_based import RuleBasedStrategy
            rule_strategy = RuleBasedStrategy()
            return rule_strategy.propose(df_meter, exception)
        
        # Find the spike timestamp
        spike_ts = exception.start_ts
        
        # Get neighbor data for the same timestamp
        neighbor_data = self.all_meters_df[
            (self.all_meters_df['timestamp'] == spike_ts) &
            (self.all_meters_df['meter_id'] != exception.meter_id)
        ]
        
        if len(neighbor_data) == 0:
            # Fallback to rule-based
            from .rule_based import RuleBasedStrategy
            rule_strategy = RuleBasedStrategy()
            return rule_strategy.propose(df_meter, exception)
        
        # Use median of neighbor values
        fill_value = neighbor_data['kwh'].median()
        confidence = min(0.9, 0.5 + 0.4 * (len(neighbor_data) / 10))
        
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
            method="neighbor_profile_spike",
            confidence=confidence,
            reason=f"Replaced spike with median of {len(neighbor_data)} neighbor meters at same timestamp",
            constraints_passed=self.check_constraints([original_value], [fill_value])
        ) 