#!/usr/bin/env python3
"""Generate synthetic interval meter data with realistic usage patterns."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add the project root to the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from mdm_agent.utils.seed import set_global_seed
from mdm_agent.utils.timegen import make_time_index
from mdm_agent.utils.weather import generate_weather_data
from mdm_agent.io.writer import write_df


def generate_meter_data(meter_id: str, time_index: pd.DatetimeIndex, weather_df: pd.DataFrame) -> pd.DataFrame:
    """Generate realistic usage data for a single meter.
    
    Args:
        meter_id: Unique meter identifier
        time_index: Time index for the data
        weather_df: Weather data DataFrame
        
    Returns:
        DataFrame with usage data for this meter
    """
    # Create base daily pattern (low overnight, morning rise, evening peak)
    hour_of_day = time_index.hour
    minute_of_hour = time_index.minute
    
    # Base daily curve: low overnight (0-6), morning rise (6-9), steady (9-17), evening peak (17-22), decline (22-24)
    base_pattern = np.zeros(len(time_index))
    
    # Overnight (0-6): very low usage
    overnight_mask = (hour_of_day >= 0) & (hour_of_day < 6)
    base_pattern[overnight_mask] = 0.1 + 0.05 * np.random.random(np.sum(overnight_mask))
    
    # Morning rise (6-9): increasing usage
    morning_mask = (hour_of_day >= 6) & (hour_of_day < 9)
    morning_hours = hour_of_day[morning_mask] - 6
    base_pattern[morning_mask] = 0.3 + 0.4 * morning_hours / 3 + 0.1 * np.random.random(np.sum(morning_mask))
    
    # Daytime (9-17): steady moderate usage
    daytime_mask = (hour_of_day >= 9) & (hour_of_day < 17)
    base_pattern[daytime_mask] = 0.8 + 0.2 * np.random.random(np.sum(daytime_mask))
    
    # Evening peak (17-22): highest usage
    evening_mask = (hour_of_day >= 17) & (hour_of_day < 22)
    base_pattern[evening_mask] = 1.2 + 0.3 * np.random.random(np.sum(evening_mask))
    
    # Late evening (22-24): declining usage
    late_evening_mask = (hour_of_day >= 22)
    base_pattern[late_evening_mask] = 0.6 + 0.2 * np.random.random(np.sum(late_evening_mask))
    
    # Add weekend effect (lower usage on weekends)
    weekend_mask = time_index.dayofweek >= 5  # Saturday and Sunday
    base_pattern[weekend_mask] *= 0.7
    
    # Add temperature sensitivity
    # Map timestamps to weather data
    weather_df['date'] = pd.to_datetime(weather_df['date']).dt.date
    time_dates = time_index.date
    temp_effect = np.zeros(len(time_index))
    
    for i, date in enumerate(time_dates):
        if date in weather_df['date'].values:
            temp = weather_df[weather_df['date'] == date]['t_mean'].iloc[0]
            # Higher temperature = higher usage (cooling)
            temp_factor = 1.0 + 0.02 * max(0, temp - 20)  # 2% increase per degree above 20°C
            temp_effect[i] = temp_factor
    
    # Combine all effects
    usage = base_pattern * temp_effect
    
    # Add random noise
    noise = np.random.normal(0, 0.1, len(usage))
    usage += noise
    
    # Ensure non-negative values
    usage = np.maximum(usage, 0.01)
    
    # Add meter-specific characteristics
    meter_factor = 0.5 + np.random.random() * 2.0  # Each meter has different base usage
    usage *= meter_factor
    
    return pd.DataFrame({
        'meter_id': meter_id,
        'timestamp': time_index,
        'kwh': usage,
        'kwh_true': usage  # Initially same as kwh
    })


def main():
    """Main function to generate synthetic data."""
    parser = argparse.ArgumentParser(description="Generate synthetic interval meter data")
    parser.add_argument("--meters", type=int, default=100, help="Number of meters to generate")
    parser.add_argument("--days", type=int, default=30, help="Number of days to generate")
    parser.add_argument("--start-date", type=str, default="2024-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--out", type=str, required=True, help="Output file path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    # Set random seed
    set_global_seed(args.seed)
    
    # Generate time index
    time_index = make_time_index(args.start_date, args.days)
    
    # Generate weather data
    weather_df = generate_weather_data(args.start_date, args.days)
    
    # Generate data for each meter
    all_data = []
    for i in range(args.meters):
        meter_id = f"METER_{i:04d}"
        meter_data = generate_meter_data(meter_id, time_index, weather_df)
        all_data.append(meter_data)
    
    # Combine all meter data
    combined_df = pd.concat(all_data, ignore_index=True)
    
    # Sort by meter_id and timestamp
    combined_df = combined_df.sort_values(['meter_id', 'timestamp']).reset_index(drop=True)
    
    # Write to file
    write_df(combined_df, args.out)
    
    print(f"Generated {len(combined_df)} records for {args.meters} meters over {args.days} days")
    print(f"Output written to: {args.out}")
    print(f"Data shape: {combined_df.shape}")
    print(f"Usage range: {combined_df['kwh'].min():.3f} - {combined_df['kwh'].max():.3f} kWh")


if __name__ == "__main__":
    main() 