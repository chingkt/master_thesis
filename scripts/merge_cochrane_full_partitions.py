"""Recompute the full Cochrane report from two verified compact inputs."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from study_matcher.cochrane_partitions import merge_partitions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part_1", type=Path)
    parser.add_argument("part_2", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = merge_partitions(args.part_1, args.part_2, args.output)
    print(f"Combined {report['cohort_count']:,} queries. Report: {args.output / 'report.html'}")
