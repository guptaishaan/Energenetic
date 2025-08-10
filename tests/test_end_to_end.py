"""End-to-end tests for the MDM VEE Agent pipeline."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from mdm_agent.utils.seed import set_global_seed
from mdm_agent.utils.timegen import make_time_index
from mdm_agent.detection.rules import run_detection
from mdm_agent.policy.chooser import PolicyChooser
from mdm_agent.evaluation.metrics import calculate_metrics


class TestEndToEnd:
    """Test the complete pipeline."""
    
    def test_full_pipeline_small_dataset(self, tmp_path):
        """Test the complete pipeline on a small dataset."""
        set_global_seed(42)
        
        # Step 1: Generate synthetic data
        time_index = make_time_index("2024-01-01", 3)  # 3 days
        data = []
        
        for i in range(2):  # 2 meters
            meter_id = f"METER_{i:04d}"
            for j, ts in enumerate(time_index):
                # Create realistic usage pattern
                hour = ts.hour
                kwh = 1.0 + 0.5 * np.sin(2 * np.pi * hour / 24) + 0.1 * np.random.random()
                
                data.append({
                    'meter_id': meter_id,
                    'timestamp': ts,
                    'kwh': kwh,
                    'kwh_true': kwh
                })
        
        df = pd.DataFrame(data)
        
        # Step 2: Inject some exceptions
        # Remove some intervals (missing)
        missing_indices = [10, 20, 30, 40, 50]
        df_with_exceptions = df.drop(missing_indices).copy()
        
        # Add some spikes
        spike_indices = [15, 25, 35]
        for idx in spike_indices:
            if idx < len(df_with_exceptions):
                df_with_exceptions.iloc[idx, df_with_exceptions.columns.get_loc('kwh')] *= 8
        
        # Step 3: Run detection
        exceptions = run_detection(df_with_exceptions, time_index)
        
        # Should detect some exceptions
        assert len(exceptions) > 0
        
        # Step 4: Generate proposals
        chooser = PolicyChooser(all_meters_df=df_with_exceptions)
        proposals = []
        
        for exception in exceptions:
            meter_df = df_with_exceptions[df_with_exceptions['meter_id'] == exception.meter_id]
            if len(meter_df) > 0:
                try:
                    patch = chooser.choose_and_propose(meter_df, exception)
                    proposals.append(patch)
                except Exception:
                    pass
        
        # Should generate some proposals
        assert len(proposals) > 0
        
        # Step 5: Apply fixes (simulate)
        fixed_df = df_with_exceptions.copy()
        
        for proposal in proposals:
            if proposal.confidence >= 0.7:  # Apply high-confidence fixes
                for i, ts in enumerate(proposal.timestamps):
                    mask = (fixed_df['meter_id'] == proposal.meter_id) & (fixed_df['timestamp'] == ts)
                    if mask.any():
                        fixed_df.loc[mask, 'kwh'] = proposal.after_values[i]
        
        # Step 6: Evaluate
        metrics = calculate_metrics(fixed_df, df)
        
        # Should have reasonable metrics
        assert metrics['mae'] < 1.0  # Should be small
        assert metrics['mape'] < 50.0  # Should be reasonable
        assert metrics['total_records'] > 0
        assert metrics['matched_records'] > 0
    
    def test_auto_resolve_rate(self, tmp_path):
        """Test that auto-resolve rate is reasonable."""
        set_global_seed(42)
        
        # Create a dataset with known exceptions
        time_index = make_time_index("2024-01-01", 1)
        data = []
        
        for i, ts in enumerate(time_index):
            kwh = 1.0
            
            # Create some exceptions
            if i % 10 == 0:  # Missing intervals
                continue
            elif i == 50:  # Spike
                kwh = 10.0
            
            data.append({
                'meter_id': 'METER_0000',
                'timestamp': ts,
                'kwh': kwh,
                'kwh_true': 1.0  # Ground truth
            })
        
        df = pd.DataFrame(data)
        
        # Run detection
        exceptions = run_detection(df, time_index)
        
        # Generate proposals
        chooser = PolicyChooser(all_meters_df=df)
        proposals = []
        
        for exception in exceptions:
            meter_df = df[df['meter_id'] == exception.meter_id]
            if len(meter_df) > 0:
                try:
                    patch = chooser.choose_and_propose(meter_df, exception)
                    proposals.append(patch)
                except Exception:
                    pass
        
        # Calculate auto-resolve rate
        high_confidence_proposals = [p for p in proposals if p.confidence >= 0.7]
        auto_resolve_rate = len(high_confidence_proposals) / len(exceptions) if exceptions else 0
        
        # Should have reasonable auto-resolve rate
        assert auto_resolve_rate >= 0.25  # At least 25% should be auto-resolved
        assert auto_resolve_rate <= 1.0  # Cannot exceed 100% 