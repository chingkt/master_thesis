# Laptop setup verification — 2026-09-29

## Installed and working

- Python 3.12.9 and uv; rebuilt `.venv` with runtime, test, optimizer, browser,
  and Jupyter-kernel dependencies. `pip check` passed.
- Git 2.56.0 and GNU make. Git resolves through `~/.local/bin/git` in a fresh
  zsh terminal. Run `source ~/.zshrc` in an existing terminal, or restart it.
  VS Code's user settings explicitly select the installed Git executable.
- Docker Desktop and the repository's Qdrant v1.18.3 service.
- TinyTeX/TeX Live, native Biber 2.22, and Poppler.
- VS Code Python, Jupyter, and LaTeX Workshop extensions, with the project
  interpreter and thesis build recipe configured.

Apple Command Line Tools remain unavailable from Apple's installer/catalog.
The standalone tools above support the tested workflows; Apple's compiler/SDK
has not been installed.

## Code and workflow checks

- **131 tests passed**, including the optional full-corpus regression.
- Dependency consistency check passed.
- Playwright launched installed Google Chrome and passed an offline page test.
- Both matcher configurations passed saved sample hash and Qdrant checks.
- All **7 Qdrant collections** answered an actual stored-vector search.
- `make -C latex pdf` succeeded; the generated PDF has **40 pages**. A rendered
  dataset-chapter page was visually inspected. This checks the build, not
  thesis content completeness: template placeholders and existing TeX warnings
  remain outside this setup task.
- `git fsck --full` completed with dangling-tree notices, without corruption
  errors; both submodule revisions are present. Existing uncommitted research
  changes were retained.
- Gemma live connectivity was tested again after the user reported access.
  The request failed before an API response: the configured
  `131.159.30.183:8000` refused TCP connections. The route uses a VPN
  interface (`utun6`), and a Gemma credential is configured. The service may
  have moved or stopped; the model and credential have not been validated.
  Matcher `live_run_ready` is a configuration check, not a successful live
  LLM request.

## Dataset preservation

Compared every non-directory dataset/cache entry in
`/Volumes/master_thesis/master_thesis.zip` with its local counterpart using
the archive's stored byte size and CRC32. Finder `.DS_Store` metadata is
excluded. For Qdrant, compared the backup taken before first server startup,
since a running database updates its storage files.

**42,373 of 42,373 files matched. No files were missing or changed.**

| Dataset/cache | Matching files |
|---|---:|
| Raw Cochrane HTML | 7,630 |
| Parsed Cochrane study JSON | 7,631 |
| Pipeline stages and final exports | 23,050 |
| Matcher datasets, samples, results, optimization, Qdrant | 4,049 |
| Alessandro source data | 2 |
| PubMed abstracts | 2 |
| MeSH data | 3 |
| OpenAlex metadata | 1 |
| PDF URL/probe mappings | 2 |
| Pipeline statistics | 3 |

The final corpus's referential-integrity test also passed:

| Corpus | Studies | Publications | Links |
|---|---:|---:|---:|
| Full retrieval | 72,545 | 100,893 | 100,893 |
| MeSH evaluation | 32,403 | 49,871 | 49,871 |

Both corpora have zero publications linked to multiple studies.

The directories `.cache/trial_registration_lookup` and `.cache/pipeline_snapshot`
are absent from both the local repo and the original ZIP. An inventory of the
second transfer archive, `sap_laptop_downloads.zip` (4,433 entries), also found
no paths naming either directory or TrialSearch. Thus these were not
lost during extraction, but raw WHO pages are not backed up in that ZIP.
The normalized WHO records and final datasets are preserved. This audit proves
preservation relative to the transfer archive, not completeness relative to
everything that may have existed on the old laptop.

## External PDF corpus

The external PDF corpus is separate from the repo ZIP. A resumable full audit
verified all **9,745 manifest publications** against their recorded SHA-256,
file size, PDF structure, and page count. There were **zero errors**. All
**9,374 PDF rows referenced by the final dataset** are present with matching
hashes.

The drive disconnected twice during sustained reads and returned I/O errors.
The audit resumed after each interruption and ultimately read every file, so
the corpus is certified against its manifests. The intermittent connection is
still a hardware or filesystem reliability concern; use a direct port or a
different cable and keep another copy of the drive data.

## Remaining verification limits

Strict `main.py verify --mode snapshot` still rejects the old checkpoints:
recorded absolute paths refer to the previous laptop, stage modes are mixed,
and recorded code/figure hashes predate current versions. A separate relocated
SHA-256 audit matched all recorded data outputs; seven derived SVGs differed
from old checkpoint hashes but matched the original transfer ZIP. Checkpoint
manifests were not rewritten to conceal these differences.

Detailed evidence is retained in `.cache/laptop-archive-dataset-audit.json`,
`.cache/laptop-relocated-hashes.json`, `.cache/laptop-qdrant-collections.json`,
and `.cache/laptop-*` logs. The old virtual environment and pre-start Qdrant
storage are retained as local backups.
