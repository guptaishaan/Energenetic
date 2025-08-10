#!/usr/bin/env python3
"""Run the complete MDM VEE Agent pipeline."""

import argparse
import sys
from pathlib import Path

# Add the project root to the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from mdm_agent.cli import detect_command, propose_command, apply_command


def main():
    """Run the complete agent pipeline."""
    parser = argparse.ArgumentParser(description="Run MDM VEE Agent pipeline")
    parser.add_argument("--input", "-i", required=True, help="Input data file")
    parser.add_argument("--output", "-o", required=True, help="Output fixed data file")
    parser.add_argument("--audit", "-a", help="Audit log file")
    parser.add_argument("--confidence-threshold", "-c", type=float, default=0.9, help="Confidence threshold")
    parser.add_argument("--temp-dir", "-t", default="data/interim", help="Temporary directory for intermediate files")
    
    args = parser.parse_args()
    
    # Create temp directory
    temp_dir = Path(args.temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Detect exceptions
    print("=== Step 1: Detecting Exceptions ===")
    detected_exceptions = temp_dir / "detected_exceptions.jsonl"
    
    detect_args = argparse.Namespace(
        input=args.input,
        output=str(detected_exceptions)
    )
    detect_command(detect_args)
    
    # Step 2: Generate proposals
    print("\n=== Step 2: Generating Proposals ===")
    proposals = temp_dir / "proposals.jsonl"
    
    propose_args = argparse.Namespace(
        input=args.input,
        exceptions=str(detected_exceptions),
        output=str(proposals)
    )
    propose_command(propose_args)
    
    # Step 3: Apply fixes
    print("\n=== Step 3: Applying Fixes ===")
    apply_args = argparse.Namespace(
        input=args.input,
        proposals=str(proposals),
        output=args.output,
        audit=args.audit,
        confidence_threshold=args.confidence_threshold
    )
    apply_command(apply_args)
    
    print(f"\n=== Pipeline Complete ===")
    print(f"Fixed data written to: {args.output}")
    if args.audit:
        print(f"Audit log written to: {args.audit}")


if __name__ == "__main__":
    main() 