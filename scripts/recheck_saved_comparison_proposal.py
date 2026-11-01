"""Revalidate a saved reflection response locally, without any model/API calls."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from study_matcher.config import load_config
from study_matcher.io import read_json, write_json, sha256_file, sha256_text, canonical_json
from study_matcher.optimization_strategy import parse_reflection_response, proposal_quality
from study_matcher.pairwise_optimization import pair_prompt_errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('check_directory', type=Path)
    args = parser.parse_args()
    directory = args.check_directory.resolve()
    provenance = read_json(directory / 'provenance.json')
    proposal = read_json(directory / 'proposals/001.json')
    rows = read_json(directory / 'selected_training_cases.json')
    parent = (Path(provenance['source_run']) / 'seed_prompt.txt').read_text()
    if sha256_text(parent) != proposal['parent_sha256'] or any(r['split'] != 'train' for r in rows):
        raise ValueError('Unexpected parent or non-training observation')
    config = load_config(ROOT / 'matcher.alessandro-pairwise.toml')
    parsed, normalizations = parse_reflection_response(proposal['raw_response'])
    prompt = parsed['prompt'].strip()
    if prompt != proposal['proposed_prompt']:
        raise ValueError('Saved raw response and recorded proposed prompt differ')
    quality = proposal_quality(parent, prompt, canonical_json([r['feedback'] for r in rows]))
    errors = pair_prompt_errors(prompt, config.prompt_optimization.max_prompt_chars) + quality['reasons']
    report = {'source_proposal_sha256': sha256_file(directory / 'proposals/001.json'),
              'validator_sha256': sha256_file(ROOT / 'src/study_matcher/comparison_feedback.py'),
              'previous_error': proposal['error'], 'new_errors': errors,
              'eligible_after_fix': not errors, 'quality': quality, 'normalizations': normalizations,
              'api_calls': 0, 'additional_cost_usd': 0,
              'note': 'Offline eligibility recheck only. Original artifacts unchanged; no accuracy evaluation or promotion.'}
    write_json(directory / 'offline_proposal_recheck.json', report)
    print(canonical_json(report, pretty=True))
    return 0 if not errors else 1


if __name__ == '__main__':
    raise SystemExit(main())
