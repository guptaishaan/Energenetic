"""Data writing utilities."""

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


def write_df(df: pd.DataFrame, path: str) -> None:
    """Write DataFrame to file.
    
    Args:
        df: DataFrame to write
        path: Output file path
    """
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    if file_path.suffix.lower() == '.csv':
        df.to_csv(path, index=False)
    elif file_path.suffix.lower() == '.parquet':
        df.to_parquet(path, index=False)
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")


def write_json(obj: Any, path: str) -> None:
    """Write object to JSON file.
    
    Args:
        obj: Object to serialize
        path: Output file path
    """
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, default=str)


def write_jsonl(records: List[Dict], path: str) -> None:
    """Write list of records to JSONL file.
    
    Args:
        records: List of dictionaries to write
        path: Output file path
    """
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, 'w') as f:
        for record in records:
            f.write(json.dumps(record, default=str) + '\n') 