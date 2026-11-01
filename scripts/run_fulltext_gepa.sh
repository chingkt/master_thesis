#!/usr/bin/env bash
# Run comparison optimization first. Main-agent optimization is a separate stage.
set -euo pipefail
gepa_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$gepa_repo_root"
gepa_setup="${1:-both}"
case "$gepa_setup" in original|binary|both) ;; *) echo 'Usage: bash scripts/run_fulltext_gepa.sh [original|binary|both]' >&2; exit 2;; esac
.venv/bin/python scripts/prepare_fulltext_gepa.py --check-only
gepa_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
for gepa_arm in original binary; do
  if [[ "$gepa_setup" != both && "$gepa_setup" != "$gepa_arm" ]]; then continue; fi
  if [[ "$gepa_arm" == original ]]; then
    gepa_dataset='alessandro-comparison-1k-withheld76-v2-fulltext-v1'
    gepa_seed='prompts/study_matcher/comparison_seed.txt'
  else
    gepa_dataset='alessandro-pairwise-all-comparison-failures-1k-v3-fulltext-v1'
    gepa_seed='prompts/study_matcher/pairwise/verification_seed.txt'
  fi
  .venv/bin/python matcher.py comparison-optimize \
    --config "matcher.alessandro-${gepa_arm}-fulltext-gepa.toml" \
    --dataset ".cache/study_matcher/comparison_optimization/datasets/${gepa_dataset}" \
    --seed-prompt "$gepa_seed" \
    --run-id "alessandro-${gepa_arm}-fulltext-gepa-${gepa_stamp}" \
    --minibatch-size 32 --replay-size 32 --iterations 50 --budget 10000 --analyze-failures
done
