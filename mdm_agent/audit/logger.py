"""Audit logging for tracking applied fixes."""

import json
from datetime import datetime
from pathlib import Path
from typing import List

import pandas as pd

from ..schema.types import AuditEntry, Patch
from ..io.writer import write_df, write_jsonl


class AuditLogger:
    """Audit logger for tracking all applied fixes."""
    
    def __init__(self, audit_dir: str = "data/processed"):
        """Initialize the audit logger.
        
        Args:
            audit_dir: Directory to store audit logs
        """
        self.audit_dir = Path(audit_dir)
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        
        self.audit_log_path = self.audit_dir / "audit_log.parquet"
        self.audit_jsonl_path = self.audit_dir / "audit_log.jsonl"
        
        # Initialize audit log if it doesn't exist
        if not self.audit_log_path.exists():
            self._initialize_audit_log()
    
    def _initialize_audit_log(self):
        """Initialize empty audit log."""
        empty_df = pd.DataFrame(columns=[
            'exception_id', 'meter_id', 'timestamps', 'before_values', 
            'after_values', 'method', 'confidence', 'reason', 
            'constraints_passed', 'applied_at', 'user', 'rollback_ref'
        ])
        write_df(empty_df, str(self.audit_log_path))
    
    def log_patch(self, patch: Patch, user: str = "agent", rollback_ref: str = None):
        """Log an applied patch to the audit trail.
        
        Args:
            patch: The patch that was applied
            user: Who applied the patch ("agent" or "human")
            rollback_ref: Reference for rollback if applicable
        """
        audit_entry = AuditEntry(
            exception_id=patch.exception_id,
            meter_id=patch.meter_id,
            timestamps=patch.timestamps,
            before_values=patch.before_values,
            after_values=patch.after_values,
            method=patch.method,
            confidence=patch.confidence,
            reason=patch.reason,
            constraints_passed=patch.constraints_passed,
            applied_at=datetime.now(),
            user=user,
            rollback_ref=rollback_ref
        )
        
        # Append to parquet log
        self._append_to_parquet(audit_entry)
        
        # Append to JSONL log
        self._append_to_jsonl(audit_entry)
    
    def _append_to_parquet(self, audit_entry: AuditEntry):
        """Append audit entry to parquet log."""
        # Read existing log
        if self.audit_log_path.exists():
            existing_df = pd.read_parquet(self.audit_log_path)
        else:
            existing_df = pd.DataFrame()
        
        # Convert audit entry to DataFrame row
        new_row = pd.DataFrame([{
            'exception_id': audit_entry.exception_id,
            'meter_id': audit_entry.meter_id,
            'timestamps': str(audit_entry.timestamps),  # Convert list to string for parquet
            'before_values': str(audit_entry.before_values),
            'after_values': str(audit_entry.after_values),
            'method': audit_entry.method,
            'confidence': audit_entry.confidence,
            'reason': audit_entry.reason,
            'constraints_passed': audit_entry.constraints_passed,
            'applied_at': audit_entry.applied_at,
            'user': audit_entry.user,
            'rollback_ref': audit_entry.rollback_ref
        }])
        
        # Append and save
        updated_df = pd.concat([existing_df, new_row], ignore_index=True)
        write_df(updated_df, str(self.audit_log_path))
    
    def _append_to_jsonl(self, audit_entry: AuditEntry):
        """Append audit entry to JSONL log."""
        # Convert to dict for JSON serialization
        entry_dict = audit_entry.model_dump()
        entry_dict['timestamps'] = [str(ts) for ts in audit_entry.timestamps]
        
        # Append to JSONL file
        with open(self.audit_jsonl_path, 'a') as f:
            f.write(json.dumps(entry_dict, default=str) + '\n')
    
    def get_audit_history(self, meter_id: str = None, exception_id: str = None) -> pd.DataFrame:
        """Get audit history for a specific meter or exception.
        
        Args:
            meter_id: Filter by meter ID
            exception_id: Filter by exception ID
            
        Returns:
            DataFrame with audit history
        """
        if not self.audit_log_path.exists():
            return pd.DataFrame()
        
        df = pd.read_parquet(self.audit_log_path)
        
        if meter_id:
            df = df[df['meter_id'] == meter_id]
        
        if exception_id:
            df = df[df['exception_id'] == exception_id]
        
        return df
    
    def get_recent_audits(self, hours: int = 24) -> pd.DataFrame:
        """Get recent audit entries.
        
        Args:
            hours: Number of hours to look back
            
        Returns:
            DataFrame with recent audit entries
        """
        if not self.audit_log_path.exists():
            return pd.DataFrame()
        
        df = pd.read_parquet(self.audit_log_path)
        df['applied_at'] = pd.to_datetime(df['applied_at'])
        
        cutoff_time = datetime.now() - pd.Timedelta(hours=hours)
        recent_df = df[df['applied_at'] >= cutoff_time]
        
        return recent_df 