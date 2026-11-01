#!/usr/bin/env bash
# Matched standalone-comparison runs; execute from any working directory.
set -euo pipefail
comparison_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$comparison_repo_root"
comparison_pair_id="$(date +%Y%m%d-%H%M%S)"

# Sequential execution avoids competing for the same Gemma server. The second
# arm starts only if the first completes successfully. Existing runs are retained.
for comparison_arm in off on; do
  comparison_analysis_flag="--no-analyze-failures"
  if [[ "$comparison_arm" == on ]]; then
    comparison_analysis_flag="--analyze-failures"
  fi
  .venv/bin/python matcher.py comparison-optimize \
    --config matcher.alessandro-hard-gepa.toml \
    --dataset .cache/study_matcher/comparison_optimization/datasets/alessandro-comparison-1k-withheld76-v2 \
    --seed-prompt prompts/study_matcher/comparison_seed.txt \
    --run-id "alessandro-comparison-v2-analyst-${comparison_arm}-${comparison_pair_id}" \
    --minibatch-size 32 --replay-size 32 --iterations 50 --budget 10000 \
    "$comparison_analysis_flag"
done
