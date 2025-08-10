"""Command-line interface for MDM VEE Agent."""

import argparse
import json
import sys
from pathlib import Path
from typing import List

import pandas as pd

from .detection.rules import run_detection
from .policy.chooser import PolicyChooser
from .audit.logger import AuditLogger
from .evaluation.metrics import calculate_metrics
from .io.loader import load_intervals, load_exceptions
from .io.writer import write_df, write_jsonl
from .utils.timegen import make_time_index


def detect_command(args):
    """Run exception detection."""
    print(f"Loading data from: {args.input}")
    df = load_intervals(args.input)
    
    # Create full time index
    start_date = df['timestamp'].min().date()
    end_date = df['timestamp'].max().date()
    days = (end_date - start_date).days + 1
    full_index = make_time_index(str(start_date), days)
    
    print(f"Running detection on {len(df)} records...")
    exceptions = run_detection(df, full_index)
    
    print(f"Detected {len(exceptions)} exceptions")
    
    # Write exceptions
    exception_dicts = [exc.model_dump() for exc in exceptions]
    write_jsonl(exception_dicts, args.output)
    print(f"Exceptions written to: {args.output}")


def propose_command(args):
    """Generate fix proposals."""
    print(f"Loading data from: {args.input}")
    df = load_intervals(args.input)
    
    print(f"Loading exceptions from: {args.exceptions}")
    exception_dicts = load_exceptions(args.exceptions)
    
    # Convert to ExceptionRecord objects with proper timestamp parsing
    from .schema.types import ExceptionRecord
    exceptions = []
    for exc in exception_dicts:
        # Convert string timestamps to pandas Timestamps
        exc['start_ts'] = pd.to_datetime(exc['start_ts'])
        exc['end_ts'] = pd.to_datetime(exc['end_ts'])
        exceptions.append(ExceptionRecord(**exc))
    
    # Initialize policy chooser
    chooser = PolicyChooser(all_meters_df=df)
    
    print(f"Generating proposals for {len(exceptions)} exceptions...")
    proposals = []
    
    for exception in exceptions:
        meter_df = df[df['meter_id'] == exception.meter_id]
        if len(meter_df) > 0:
            try:
                patch = chooser.choose_and_propose(meter_df, exception)
                proposals.append(patch.model_dump())
            except Exception as e:
                print(f"Error proposing fix for {exception.id}: {e}")
    
    print(f"Generated {len(proposals)} proposals")
    
    # Write proposals
    write_jsonl(proposals, args.output)
    print(f"Proposals written to: {args.output}")


def apply_command(args):
    """Apply fix proposals."""
    print(f"Loading data from: {args.input}")
    df = load_intervals(args.input)
    
    print(f"Loading proposals from: {args.proposals}")
    proposal_dicts = load_exceptions(args.proposals)
    
    # Convert to Patch objects with proper timestamp parsing
    from .schema.types import Patch
    proposals = []
    for prop in proposal_dicts:
        # Convert string timestamps to pandas Timestamps
        prop['timestamps'] = [pd.to_datetime(ts) for ts in prop['timestamps']]
        proposals.append(Patch(**prop))
    
    # Filter by confidence threshold
    high_confidence_proposals = [p for p in proposals if p.confidence >= args.confidence_threshold]
    print(f"Applying {len(high_confidence_proposals)} proposals with confidence >= {args.confidence_threshold}")
    
    # Initialize audit logger
    audit_logger = AuditLogger()
    
    # Apply patches
    modified_df = df.copy()
    applied_count = 0
    
    for proposal in high_confidence_proposals:
        try:
            # Apply the patch
            for i, ts in enumerate(proposal.timestamps):
                mask = (modified_df['meter_id'] == proposal.meter_id) & (modified_df['timestamp'] == ts)
                if mask.any():
                    modified_df.loc[mask, 'kwh'] = proposal.after_values[i]
            
            # Log to audit trail
            audit_logger.log_patch(proposal)
            applied_count += 1
            
        except Exception as e:
            print(f"Error applying patch {proposal.exception_id}: {e}")
    
    print(f"Successfully applied {applied_count} patches")
    
    # Write modified data
    write_df(modified_df, args.output)
    print(f"Modified data written to: {args.output}")
    
    # Write audit log
    if args.audit:
        print(f"Audit log written to: {args.audit}")


def evaluate_command(args):
    """Evaluate fix performance."""
    print(f"Loading fixed data from: {args.fixed}")
    fixed_df = load_intervals(args.fixed)
    
    print(f"Loading truth data from: {args.truth}")
    truth_df = load_intervals(args.truth)
    
    # Calculate metrics
    metrics = calculate_metrics(fixed_df, truth_df)
    
    print("Evaluation Results:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    
    # Write metrics
    if args.output:
        write_jsonl([metrics], args.output)
        print(f"Metrics written to: {args.output}")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(description="MDM VEE Exception Auto-Resolver")
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Detect command
    detect_parser = subparsers.add_parser('detect', help='Detect exceptions')
    detect_parser.add_argument('--input', '-i', required=True, help='Input data file')
    detect_parser.add_argument('--output', '-o', required=True, help='Output exceptions file')
    detect_parser.set_defaults(func=detect_command)
    
    # Propose command
    propose_parser = subparsers.add_parser('propose', help='Generate fix proposals')
    propose_parser.add_argument('--input', '-i', required=True, help='Input data file')
    propose_parser.add_argument('--exceptions', '-e', required=True, help='Exceptions file')
    propose_parser.add_argument('--output', '-o', required=True, help='Output proposals file')
    propose_parser.set_defaults(func=propose_command)
    
    # Apply command
    apply_parser = subparsers.add_parser('apply', help='Apply fix proposals')
    apply_parser.add_argument('--input', '-i', required=True, help='Input data file')
    apply_parser.add_argument('--proposals', '-p', required=True, help='Proposals file')
    apply_parser.add_argument('--output', '-o', required=True, help='Output fixed data file')
    apply_parser.add_argument('--audit', '-a', help='Audit log file')
    apply_parser.add_argument('--confidence-threshold', '-c', type=float, default=0.9, help='Confidence threshold')
    apply_parser.set_defaults(func=apply_command)
    
    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate fix performance')
    eval_parser.add_argument('--fixed', '-f', required=True, help='Fixed data file')
    eval_parser.add_argument('--truth', '-t', required=True, help='Truth data file')
    eval_parser.add_argument('--output', '-o', help='Output metrics file')
    eval_parser.set_defaults(func=evaluate_command)
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    args.func(args)


if __name__ == "__main__":
    main() 