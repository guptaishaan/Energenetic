"""SARIMAX time series strategy for missing interval forecasting."""

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from typing import List

from .base import FixStrategy
from ..schema.types import ExceptionRecord, Patch, ExceptionType


class SARIMAXStrategy(FixStrategy):
    """SARIMAX time series strategy for forecasting missing intervals."""
    
    def propose(self, df_meter: pd.DataFrame, exception: ExceptionRecord) -> Patch:
        """Propose a fix using SARIMAX forecasting (only for missing intervals).
        
        Args:
            df_meter: DataFrame for the meter with the exception
            exception: The exception to fix
            
        Returns:
            Patch object with the proposed fix
        """
        if exception.etype != ExceptionType.MISSING_INTERVAL:
            raise ValueError(f"SARIMAX strategy only supports missing intervals, got {exception.etype}")
        
        return self._forecast_missing_intervals(df_meter, exception)
    
    def _forecast_missing_intervals(self, df_meter: pd.DataFrame, exception: ExceptionRecord) -> Patch:
        """Forecast missing intervals using SARIMAX model."""
        # Get the missing timestamps
        missing_timestamps = pd.date_range(
            start=exception.start_ts, 
            end=exception.end_ts, 
            freq='15min'
        )
        
        # Get historical data for training (last 14 days)
        historical_start = exception.start_ts - pd.Timedelta(days=14)
        historical_data = df_meter[
            (df_meter['timestamp'] >= historical_start) & 
            (df_meter['timestamp'] < exception.start_ts)
        ].sort_values('timestamp')
        
        if len(historical_data) < 96:  # Need at least 1 day of data (96 15-min intervals)
            # Fallback to rule-based
            from .rule_based import RuleBasedStrategy
            rule_strategy = RuleBasedStrategy()
            return rule_strategy.propose(df_meter, exception)
        
        # Prepare time series data
        ts_data = historical_data.set_index('timestamp')['kwh']
        
        # Check data completeness
        completeness = len(ts_data) / (14 * 96)  # 14 days * 96 intervals per day
        if completeness < 0.9:  # Less than 90% complete
            # Fallback to rule-based
            from .rule_based import RuleBasedStrategy
            rule_strategy = RuleBasedStrategy()
            return rule_strategy.propose(df_meter, exception)
        
        try:
            # Fit SARIMAX model
            # Use seasonal model: (1,1,1)(1,1,1,96) for daily seasonality
            model = SARIMAX(
                ts_data, 
                order=(1, 1, 1), 
                seasonal_order=(1, 1, 1, 96),  # 96 intervals per day
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            
            fitted_model = model.fit(disp=False)
            
            # Forecast missing intervals
            forecast = fitted_model.forecast(steps=len(missing_timestamps))
            
            # Get prediction intervals for confidence
            forecast_ci = fitted_model.get_forecast(steps=len(missing_timestamps)).conf_int()
            ci_width = forecast_ci.iloc[:, 1] - forecast_ci.iloc[:, 0]
            
            # Calculate confidence based on prediction interval width
            # Narrower intervals = higher confidence
            avg_ci_width = ci_width.mean()
            max_ci_width = ci_width.max()
            
            # Normalize confidence (0.5 to 0.95 range)
            confidence = max(0.5, min(0.95, 1.0 - (avg_ci_width / max_ci_width) * 0.45))
            
            # Ensure non-negative values
            forecast_values = np.maximum(0.01, forecast.values)
            
            before_values = [0.0] * len(missing_timestamps)  # Missing intervals
            after_values = forecast_values.tolist()
            
            return Patch(
                exception_id=exception.id,
                meter_id=exception.meter_id,
                timestamps=list(missing_timestamps),
                before_values=before_values,
                after_values=after_values,
                method="sarimax_forecast",
                confidence=confidence,
                reason=f"Forecasted missing intervals using SARIMAX(1,1,1)(1,1,1,96) model trained on {len(ts_data)} historical intervals",
                constraints_passed=self.check_constraints(before_values, after_values)
            )
            
        except Exception as e:
            # If SARIMAX fails, fallback to rule-based
            from .rule_based import RuleBasedStrategy
            rule_strategy = RuleBasedStrategy()
            return rule_strategy.propose(df_meter, exception) 