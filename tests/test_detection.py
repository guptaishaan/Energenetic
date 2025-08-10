"""Tests for exception detection algorithms."""

import pytest
import pandas as pd
import numpy as np

from mdm_agent.detection.rules import detect_missing, detect_spikes, detect_rollovers, run_detection
from mdm_agent.utils.timegen import make_time_index
from mdm_agent.schema.types import ExceptionType


class TestDetection:
    """Test detection algorithms."""
    
    def test_detect_missing_intervals(self):
        """Test missing interval detection."""
        # Create time index
        time_index = make_time_index("2024-01-01", 1)
        
        # Create data with missing intervals
        data = []
        for i, ts in enumerate(time_index):
            if i % 10 != 0:  # Skip every 10th interval
                data.append({
                    'meter_id': 'METER_0000',
                    'timestamp': ts,
                    'kwh': 1.0
                })
        
        df = pd.DataFrame(data)
        
        # Detect missing intervals
        exceptions = detect_missing(df, time_index)
        
        # Should detect some missing intervals
        assert len(exceptions) > 0
        assert all(exc.etype == ExceptionType.MISSING_INTERVAL for exc in exceptions)
    
    def test_detect_spikes(self):
        """Test spike detection."""
        # Create data with spikes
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
        
        # Detect spikes
        exceptions = detect_spikes(df)
        
        # Should detect the spike
        assert len(exceptions) > 0
        assert all(exc.etype == ExceptionType.SPIKE for exc in exceptions)
    
    def test_detect_rollovers(self):
        """Test rollover detection."""
        # Create data with rollover pattern
        time_index = make_time_index("2024-01-01", 1)
        data = []
        
        for i, ts in enumerate(time_index):
            kwh = 1.0
            if i == 50:  # Create rollover: high value
                kwh = 50.0
            elif i in [51, 52, 53, 54]:  # Followed by low values
                kwh = 0.1
            
            data.append({
                'meter_id': 'METER_0000',
                'timestamp': ts,
                'kwh': kwh
            })
        
        df = pd.DataFrame(data)
        
        # Detect rollovers
        exceptions = detect_rollovers(df)
        
        # Should detect the rollover
        assert len(exceptions) > 0
        assert all(exc.etype == ExceptionType.ROLLOVER for exc in exceptions)
    
    def test_run_detection(self):
        """Test full detection pipeline."""
        # Create data with various exceptions
        time_index = make_time_index("2024-01-01", 1)
        data = []
        
        for i, ts in enumerate(time_index):
            kwh = 1.0
            
            # Create missing intervals
            if i % 20 == 0:
                continue
            
            # Create spike
            if i == 50:
                kwh = 10.0
            
            # Create rollover
            if i == 70:
                kwh = 50.0
            elif i in [71, 72, 73, 74]:
                kwh = 0.1
            
            data.append({
                'meter_id': 'METER_0000',
                'timestamp': ts,
                'kwh': kwh
            })
        
        df = pd.DataFrame(data)
        
        # Run detection
        exceptions = run_detection(df, time_index)
        
        # Should detect various types of exceptions
        assert len(exceptions) > 0
        
        exception_types = [exc.etype for exc in exceptions]
        assert ExceptionType.MISSING_INTERVAL in exception_types
        assert ExceptionType.SPIKE in exception_types
        assert ExceptionType.ROLLOVER in exception_types 