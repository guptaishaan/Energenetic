"""Base class for fix strategies."""

from abc import ABC, abstractmethod
from typing import List

import pandas as pd

from ..schema.types import ExceptionRecord, Patch


class FixStrategy(ABC):
    """Base class for all fix strategies."""
    
    @abstractmethod
    def propose(self, df_meter: pd.DataFrame, exception: ExceptionRecord) -> Patch:
        """Propose a fix for an exception.
        
        Args:
            df_meter: DataFrame for the meter with the exception
            exception: The exception to fix
            
        Returns:
            Patch object with the proposed fix
        """
        pass
    
    def check_constraints(self, before_values: List[float], after_values: List[float]) -> bool:
        """Check if the proposed fix passes all constraints.
        
        Args:
            before_values: Original values
            after_values: Proposed new values
            
        Returns:
            True if constraints are satisfied
        """
        if len(before_values) != len(after_values):
            return False
        
        # Check non-negative constraint
        if any(v < 0 for v in after_values):
            return False
        
        # Check energy balance tolerance (don't increase total by more than 10%)
        before_total = sum(before_values)
        after_total = sum(after_values)
        
        if before_total > 0:
            change_ratio = abs(after_total - before_total) / before_total
            if change_ratio > 0.1:  # 10% tolerance
                return False
        
        return True 