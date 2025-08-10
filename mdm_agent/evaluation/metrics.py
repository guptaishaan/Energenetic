"""Evaluation metrics for MDM VEE Agent."""

import numpy as np
import pandas as pd
from typing import Dict


def calculate_metrics(fixed_df: pd.DataFrame, truth_df: pd.DataFrame) -> Dict[str, float]:
    """Calculate evaluation metrics comparing fixed data to truth.
    
    Args:
        fixed_df: DataFrame with fixed data
        truth_df: DataFrame with ground truth data
        
    Returns:
        Dictionary of metrics
    """
    # Handle the case where both DataFrames have kwh_true columns
    if 'kwh_true' in fixed_df.columns and 'kwh_true' in truth_df.columns:
        # Use the truth DataFrame's kwh_true as the reference
        merged_df = pd.merge(
            fixed_df[['meter_id', 'timestamp', 'kwh']], 
            truth_df[['meter_id', 'timestamp', 'kwh_true']], 
            on=['meter_id', 'timestamp'], 
            how='inner'
        )
        truth_col = 'kwh_true'
    else:
        # Determine the truth column name
        if 'kwh_true' in truth_df.columns:
            truth_col = 'kwh_true'
        elif 'kwh' in truth_df.columns:
            truth_col = 'kwh'
        else:
            raise ValueError("Truth DataFrame must contain either 'kwh' or 'kwh_true' column")
        
        # Merge the dataframes on meter_id and timestamp
        merged_df = pd.merge(
            fixed_df, 
            truth_df[['meter_id', 'timestamp', truth_col]], 
            on=['meter_id', 'timestamp'], 
            how='inner'
        )
    
    if len(merged_df) == 0:
        return {
            'mae': float('inf'),
            'mape': float('inf'),
            'rmse': float('inf'),
            'auto_resolve_rate': 0.0,
            'total_records': 0,
            'matched_records': 0
        }
    
    # Calculate error metrics
    errors = merged_df['kwh'] - merged_df[truth_col]
    
    # Mean Absolute Error
    mae = np.mean(np.abs(errors))
    
    # Mean Absolute Percentage Error
    # Avoid division by zero
    non_zero_truth = merged_df[truth_col] > 0
    if non_zero_truth.sum() > 0:
        mape = np.mean(np.abs(errors[non_zero_truth] / merged_df.loc[non_zero_truth, truth_col])) * 100
    else:
        mape = float('inf')
    
    # Root Mean Square Error
    rmse = np.sqrt(np.mean(errors ** 2))
    
    # Auto-resolve rate (placeholder - would need exception data)
    auto_resolve_rate = 0.0  # For MVP, we don't track this yet
    
    return {
        'mae': float(mae),
        'mape': float(mape),
        'rmse': float(rmse),
        'auto_resolve_rate': auto_resolve_rate,
        'total_records': len(merged_df),
        'matched_records': len(merged_df)
    }


def calculate_detection_metrics(detected_exceptions: list, injected_exceptions: list) -> Dict[str, float]:
    """Calculate detection performance metrics.
    
    Args:
        detected_exceptions: List of detected exceptions
        injected_exceptions: List of injected exceptions (ground truth)
        
    Returns:
        Dictionary of detection metrics
    """
    if not injected_exceptions:
        return {
            'detection_rate': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1_score': 0.0
        }
    
    # For MVP, use simple matching based on meter_id and timestamp
    # In a real implementation, you'd want more sophisticated matching
    
    detected_count = len(detected_exceptions)
    injected_count = len(injected_exceptions)
    
    # Simple matching: count exceptions that have similar characteristics
    matches = 0
    for detected in detected_exceptions:
        for injected in injected_exceptions:
            if (detected.meter_id == injected.meter_id and 
                detected.etype == injected.etype and
                abs((detected.start_ts - injected.start_ts).total_seconds()) < 3600):  # Within 1 hour
                matches += 1
                break
    
    precision = matches / detected_count if detected_count > 0 else 0.0
    recall = matches / injected_count if injected_count > 0 else 0.0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        'detection_rate': recall,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'detected_count': detected_count,
        'injected_count': injected_count,
        'matches': matches
    } 