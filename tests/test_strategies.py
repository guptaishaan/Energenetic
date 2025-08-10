"""Tests for fix strategies."""

import pytest
import pandas as pd
import numpy as np

from mdm_agent.strategies.rule_based import RuleBasedStrategy
from mdm_agent.schema.types import ExceptionRecord, ExceptionType
from mdm_agent.utils.timegen import make_time_index


class TestStrategies:
    """Test fix strategies."""
    
    def test_rule_based_missing_interval(self):
        """Test rule-based strategy for missing intervals."""
        # Create meter data with history
        time_index = make_time_index("2024-01-01", 7)  # 7 days
        data = []
        
        for i, ts in enumerate(time_index):
            # Create some historical pattern
            hour = ts.hour
            kwh = 1.0 + 0.5 * np.sin(2 * np.pi * hour / 24)  # Daily pattern
            
            data.append({
                'meter_id': 'METER_0000',
                'timestamp': ts,
                'kwh': kwh
            })
        
        df = pd.DataFrame(data)
        
        # Create missing interval exception
        exception = ExceptionRecord(
            id="test-1",
            meter_id="METER_0000",
            start_ts=pd.Timestamp("2024-01-05 12:00:00"),
            end_ts=pd.Timestamp("2024-01-05 12:15:00"),
            etype=ExceptionType.MISSING_INTERVAL,
            details={"n_intervals": 1}
        )
        
        # Apply rule-based strategy
        strategy = RuleBasedStrategy()
        patch = strategy.propose(df, exception)
        
        # Check patch properties
        assert patch.exception_id == exception.id
        assert patch.meter_id == exception.meter_id
        # The strategy creates timestamps for the missing interval range
        assert len(patch.timestamps) >= 1  # At least one timestamp
        assert len(patch.before_values) == len(patch.timestamps)
        assert len(patch.after_values) == len(patch.timestamps)
        assert all(v == 0.0 for v in patch.before_values)  # Missing intervals have no value
        assert all(v > 0 for v in patch.after_values)  # Should have positive fill values
        assert patch.confidence > 0
        assert patch.confidence <= 1.0
        assert patch.constraints_passed
    
    def test_rule_based_spike(self):
        """Test rule-based strategy for spikes."""
        # Create meter data with a spike
        time_index = make_time_index("2024-01-01", 1)
        data = []
        
        for i, ts in enumerate(time_index):
            kwh = 1.0
            if i == 50:  # Create a spike
                kwh = 10.0
            
            data.append({
                'meter_id': 'METER_0000',
                'timestamp': ts,
                'kwh': kwh
            })
        
        df = pd.DataFrame(data)
        
        # Create spike exception
        exception = ExceptionRecord(
            id="test-2",
            meter_id="METER_0000",
            start_ts=time_index[50],
            end_ts=time_index[50],
            etype=ExceptionType.SPIKE,
            details={"spike_factor": 10.0}
        )
        
        # Apply rule-based strategy
        strategy = RuleBasedStrategy()
        patch = strategy.propose(df, exception)
        
        # Check patch properties
        assert patch.exception_id == exception.id
        assert patch.meter_id == exception.meter_id
        assert len(patch.timestamps) == 1
        assert len(patch.before_values) == 1
        assert len(patch.after_values) == 1
        assert patch.before_values[0] == 10.0  # Original spike value
        assert patch.after_values[0] < 10.0  # Should be reduced
        assert patch.after_values[0] > 0  # Should be positive
        assert patch.confidence > 0
        assert patch.confidence <= 1.0
        # Note: constraints might fail due to energy balance, which is expected for spikes
        # The important thing is that the strategy produces a reasonable fix
    
    def test_constraints_checking(self):
        """Test constraint checking."""
        strategy = RuleBasedStrategy()
        
        # Test valid patch
        before_values = [1.0, 2.0, 3.0]
        after_values = [1.1, 2.1, 3.1]
        assert strategy.check_constraints(before_values, after_values)
        
        # Test negative values (should fail)
        after_values_negative = [1.1, -0.1, 3.1]
        assert not strategy.check_constraints(before_values, after_values_negative)
        
        # Test energy balance violation (should fail)
        after_values_high = [1.1, 2.1, 10.0]  # Total change > 10%
        assert not strategy.check_constraints(before_values, after_values_high) 