"""Core data types for MDM VEE Exception Auto-Resolver."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

import pandas as pd
from pydantic import BaseModel, Field


class ExceptionType(str, Enum):
    """Types of exceptions that can occur in interval meter data."""
    MISSING_INTERVAL = "missing_interval"
    SPIKE = "spike"
    ROLLOVER = "rollover"


class UsageRecord(BaseModel):
    """A single usage record from an interval meter."""
    meter_id: str
    timestamp: pd.Timestamp
    kwh: float = Field(ge=0.0)
    
    class Config:
        arbitrary_types_allowed = True


class ExceptionRecord(BaseModel):
    """An exception detected in interval meter data."""
    id: str
    meter_id: str
    start_ts: pd.Timestamp
    end_ts: pd.Timestamp
    etype: ExceptionType
    details: Dict[str, Any] = Field(default_factory=dict)
    
    class Config:
        arbitrary_types_allowed = True


class Patch(BaseModel):
    """A proposed fix for an exception."""
    exception_id: str
    meter_id: str
    timestamps: List[pd.Timestamp]
    before_values: List[float]
    after_values: List[float]
    method: str
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    constraints_passed: bool = True
    
    class Config:
        arbitrary_types_allowed = True


class AuditEntry(BaseModel):
    """An audit entry for applied fixes."""
    exception_id: str
    meter_id: str
    timestamps: List[pd.Timestamp]
    before_values: List[float]
    after_values: List[float]
    method: str
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    constraints_passed: bool
    applied_at: datetime
    user: str = "agent"  # "agent" or "human"
    rollback_ref: Optional[str] = None
    
    class Config:
        arbitrary_types_allowed = True 