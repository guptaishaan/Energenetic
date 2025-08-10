"""Policy chooser for selecting the best fix strategy."""

import pandas as pd
from typing import List

from ..schema.types import ExceptionRecord, Patch, ExceptionType
from ..strategies.rule_based import RuleBasedStrategy
from ..strategies.sarimax_ts import SARIMAXStrategy
from ..strategies.neighbor_profile import NeighborProfileStrategy


class PolicyChooser:
    """Policy chooser that selects the best strategy for each exception."""
    
    def __init__(self, all_meters_df: pd.DataFrame = None):
        """Initialize the policy chooser.
        
        Args:
            all_meters_df: DataFrame containing all meters data for neighbor analysis
        """
        self.all_meters_df = all_meters_df
        self.rule_strategy = RuleBasedStrategy()
        self.sarimax_strategy = SARIMAXStrategy()
        self.neighbor_strategy = NeighborProfileStrategy(all_meters_df)
    
    def choose_and_propose(self, df_meter: pd.DataFrame, exception: ExceptionRecord) -> Patch:
        """Choose the best strategy and propose a fix.
        
        Args:
            df_meter: DataFrame for the meter with the exception
            exception: The exception to fix
            
        Returns:
            Patch object with the proposed fix
        """
        if exception.etype == ExceptionType.MISSING_INTERVAL:
            return self._choose_missing_strategy(df_meter, exception)
        elif exception.etype == ExceptionType.SPIKE:
            return self._choose_spike_strategy(df_meter, exception)
        elif exception.etype == ExceptionType.ROLLOVER:
            return self._choose_rollover_strategy(df_meter, exception)
        else:
            raise ValueError(f"Unknown exception type: {exception.etype}")
    
    def _choose_missing_strategy(self, df_meter: pd.DataFrame, exception: ExceptionRecord) -> Patch:
        """Choose strategy for missing intervals."""
        # Check if we have sufficient history for SARIMAX
        historical_start = exception.start_ts - pd.Timedelta(days=14)
        historical_data = df_meter[
            (df_meter['timestamp'] >= historical_start) & 
            (df_meter['timestamp'] < exception.start_ts)
        ]
        
        # Calculate completeness
        expected_intervals = 14 * 96  # 14 days * 96 intervals per day
        completeness = len(historical_data) / expected_intervals
        
        # Try SARIMAX if sufficient history and completeness
        if len(historical_data) >= 96 and completeness >= 0.9:
            try:
                sarimax_patch = self.sarimax_strategy.propose(df_meter, exception)
                if sarimax_patch.confidence >= 0.7:
                    return sarimax_patch
            except Exception:
                pass  # Fall through to other strategies
        
        # Try neighbor strategy if we have neighbor data
        if self.all_meters_df is not None:
            try:
                neighbor_patch = self.neighbor_strategy.propose(df_meter, exception)
                if neighbor_patch.confidence >= 0.6:
                    return neighbor_patch
            except Exception:
                pass  # Fall through to rule-based
        
        # Fallback to rule-based
        return self.rule_strategy.propose(df_meter, exception)
    
    def _choose_spike_strategy(self, df_meter: pd.DataFrame, exception: ExceptionRecord) -> Patch:
        """Choose strategy for spikes."""
        # Try neighbor strategy first if we have neighbor data
        if self.all_meters_df is not None:
            try:
                neighbor_patch = self.neighbor_strategy.propose(df_meter, exception)
                if neighbor_patch.confidence >= 0.7:
                    return neighbor_patch
            except Exception:
                pass
        
        # Fallback to rule-based
        return self.rule_strategy.propose(df_meter, exception)
    
    def _choose_rollover_strategy(self, df_meter: pd.DataFrame, exception: ExceptionRecord) -> Patch:
        """Choose strategy for rollovers."""
        # For rollovers, use rule-based only (for MVP)
        return self.rule_strategy.propose(df_meter, exception)
    
    def _blend_confidence(self, patches: List[Patch]) -> float:
        """Blend confidence from multiple strategies."""
        if not patches:
            return 0.0
        
        # Simple average for now
        return sum(p.confidence for p in patches) / len(patches) 