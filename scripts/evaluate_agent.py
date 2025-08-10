#!/usr/bin/env python3
"""Evaluate MDM VEE Agent performance."""

import argparse
import sys
from pathlib import Path

# Add the project root to the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from mdm_agent.cli import evaluate_command


def main():
    """Evaluate agent performance."""
    parser = argparse.ArgumentParser(description="Evaluate MDM VEE Agent performance")
    parser.add_argument("--fixed", "-f", required=True, help="Fixed data file")
    parser.add_argument("--truth", "-t", required=True, help="Truth data file")
    parser.add_argument("--output", "-o", help="Output metrics file")
    parser.add_argument("--reports-dir", "-r", default="reports", help="Reports directory")
    
    args = parser.parse_args()
    
    # Create reports directory
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    
    # Run evaluation
    print("=== Evaluating Agent Performance ===")
    
    eval_args = argparse.Namespace(
        fixed=args.fixed,
        truth=args.truth,
        output=args.output or str(reports_dir / "metrics.json")
    )
    evaluate_command(eval_args)
    
    print(f"\n=== Evaluation Complete ===")
    print(f"Metrics written to: {eval_args.output}")


if __name__ == "__main__":
    main() 