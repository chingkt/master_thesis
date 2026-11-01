"""Build or locally validate a frozen PDF mapping; never performs OCR or API calls."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from study_matcher.pdf_mapping import build_pdf_mapping, load_pdf_mapping
from study_matcher.io import read_jsonl, write_json, write_jsonl, sha256_file
from study_matcher.pdf_mapping import mapped_profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', default='alessandro-pdfs-v1')
    parser.add_argument('--pdf-store', type=Path, default=Path('/Volumes/master_thesis/alessandro_pdf_store'))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--profiles', type=Path, help='Write a separate mapped-profile artifact from an existing JSONL')
    parser.add_argument('--profiles-output', type=Path)
    args = parser.parse_args()
    if Path(args.version).name != args.version or args.version in {'.', '..'}:
        parser.error('Use a plain mapping version name')
    output = ROOT / '.cache/study_matcher/pdf_mappings' / args.version
    if args.check_only or args.profiles:
        manifest, _ = load_pdf_mapping(output)
    else:
        manifest = build_pdf_mapping(ROOT / '.cache/alessandro_data/studies_dataset.json', args.pdf_store,
            output, version=args.version, workers=args.workers,
            sample_observations=ROOT / 'docs/alessandro_fulltext_preflight_2026-10-21.json')
    if args.profiles:
        if not args.profiles_output or args.profiles_output.exists():
            parser.error('Use a new --profiles-output directory; existing inputs cannot be overwritten')
        profiles = mapped_profiles(list(read_jsonl(args.profiles)), output)
        args.profiles_output.mkdir(parents=True)
        write_jsonl(args.profiles_output / 'publication_profiles.jsonl', profiles)
        write_json(args.profiles_output / 'manifest.json', {
            'kind': 'pdf-linked-publication-profile-overlay-v1', 'source_profiles': str(args.profiles.resolve()),
            'source_profiles_sha256': sha256_file(args.profiles), 'mapping_manifest_sha256': sha256_file(output / 'manifest.json'),
            'publication_profiles_sha256': sha256_file(args.profiles_output / 'publication_profiles.jsonl'),
            'pdf_store': manifest['pdf_store'], 'mapped_publications': sum(bool(r.get('local_pdf')) for r in profiles),
            'policy': 'Profile overlay only; no query/study/split/index/embedding modifications. Not a complete runnable sample.'})
    print(f'Mapping: {output}', flush=True)
    print(manifest['summary'], flush=True)


if __name__ == '__main__':
    main()
