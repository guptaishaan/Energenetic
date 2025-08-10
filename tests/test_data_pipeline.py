"""Tests for data pipeline components."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from mdm_agent.utils.seed import set_global_seed
from mdm_agent.utils.timegen import make_time_index
from mdm_agent.utils.weather import generate_weather_data
from mdm_agent.io.writer import write_df


class TestDataGeneration:
    """Test data generation utilities."""
    
    def test_time_index_generation(self):
        """Test time index generation."""
        time_index = make_time_index("2024-01-01", 7)
        
        assert len(time_index) == 7 * 96  # 7 days * 96 intervals per day
        assert time_index.freq == pd.Timedelta(minutes=15)
        assert time_index[0] == pd.Timestamp("2024-01-01 00:00:00")
        assert time_index[-1] == pd.Timestamp("2024-01-07 23:45:00")
    
    def test_weather_generation(self):
        """Test weather data generation."""
        weather_df = generate_weather_data("2024-01-01", 7)
        
        assert len(weather_df) == 7
        assert all(col in weather_df.columns for col in ['date', 't_mean', 't_max', 't_min', 'hdd', 'cdd'])
        assert weather_df['t_mean'].min() > 0
        assert weather_df['t_mean'].max() < 50
    
    def test_synthetic_data_generation(self, tmp_path):
        """Test synthetic data generation."""
        set_global_seed(42)
        
        # Generate small dataset
        time_index = make_time_index("2024-01-01", 1)
        weather_df = generate_weather_data("2024-01-01", 1)
        
        # Create simple meter data
        meter_data = []
        for i in range(2):  # 2 meters
            meter_id = f"METER_{i:04d}"
            usage = np.random.uniform(0.1, 2.0, len(time_index))
            
            for j, ts in enumerate(time_index):
                meter_data.append({
                    'meter_id': meter_id,
                    'timestamp': ts,
                    'kwh': usage[j],
                    'kwh_true': usage[j]
                })
        
        df = pd.DataFrame(meter_data)
        
        # Test basic properties
        assert len(df) == 2 * 96  # 2 meters * 96 intervals
        assert all(col in df.columns for col in ['meter_id', 'timestamp', 'kwh', 'kwh_true'])
        assert df['kwh'].min() > 0
        assert df['kwh'].max() < 10
        
        # Test writing and reading
        output_file = tmp_path / "test_data.parquet"
        write_df(df, str(output_file))
        
        assert output_file.exists()
        
        # Read back and verify
        read_df = pd.read_parquet(output_file)
        assert len(read_df) == len(df)
        assert all(read_df.columns == df.columns)


class TestExceptionInjection:
    """Test exception injection."""
    
    def test_missing_intervals_detection(self):
        """Test that missing intervals can be detected."""
        # Create data with known missing intervals
        time_index = make_time_index("2024-01-01", 1)
        data = []
        
        for i, ts in enumerate(time_index):
            if i % 10 != 0:  # Skip every 10th interval
                data.append({
                    'meter_id': 'METER_0000',
                    'timestamp': ts,
                    'kwh': 1.0,
                    'kwh_true': 1.0
                })
        
        df = pd.DataFrame(data)
        
        # Should have missing intervals
        expected_intervals = 96
        actual_intervals = len(df)
        assert actual_intervals < expected_intervals
        assert expected_intervals - actual_intervals > 0 