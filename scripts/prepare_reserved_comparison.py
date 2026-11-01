"""Prepare the reserved historical benchmark without network or model calls."""
from pathlib import Path
import argparse
import json

from study_matcher.comparison_benchmark import prepare_reserved_benchmark, load_reserved_benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('.cache/study_matcher/comparison_optimization/datasets/alessandro-comparison-1k-withheld76-v2'))
    parser.add_argument('--output', type=Path, default=Path('.cache/study_matcher/comparison_optimization/benchmarks/alessandro-reserved76-historical-v2'))
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    result = (load_reserved_benchmark(args.output)[0] if args.check_only else
              prepare_reserved_benchmark(args.dataset, args.output))
    if not args.check_only:
        load_reserved_benchmark(args.output)
    print(json.dumps(result['summary'], indent=2))
    print(f'Artifacts: {args.output.resolve()}')


if __name__ == '__main__':
    main()
