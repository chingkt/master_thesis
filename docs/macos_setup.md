# macOS setup and migration checks

The maintained Python pipeline, matcher, and LaTeX thesis use Python 3.12,
Git, Google Chrome, Docker Desktop (Qdrant), and TeX Live. The separate Medidex
submodules have their own environments and are not needed for these workflows.

## Python

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and use
Python 3.12.9 to match the existing snapshot's recorded interpreter:

```sh
uv python install 3.12.9
uv venv --python 3.12.9 --seed .venv
uv pip install --python .venv/bin/python \
  -r requirements-dev.txt -r requirements-optimizer.txt -e '.[test,optimize]'
uv pip install --python .venv/bin/python ipykernel
.venv/bin/python -m pip check
```

Do not copy a virtual environment between laptops. Its interpreter symlinks
and executable scripts contain absolute paths. Preserve an existing migrated
environment elsewhere before creating `.venv`. On this laptop the original is
saved at `.cache/venv-old-laptop-20260929`.

In VS Code, select `.venv/bin/python` as the interpreter and notebook kernel.
The Python, Jupyter, and LaTeX Workshop extensions are installed. Reload VS Code
after installation so it sees the updated terminal environment.

## Git and make

Normally use Apple's `xcode-select --install`. On this laptop Apple's installer
reported that the software was unavailable, and Software Update did not offer
Command Line Tools. Native conda-forge Git and GNU make were installed instead,
using [micromamba](https://mamba.readthedocs.io/en/stable/installation/micromamba-installation.html),
in `~/.local/share/thesis-tools/bin`. This supplies Git and make, not Apple's
compiler or SDK. The installed Python dependencies use prebuilt wheels.

`~/.zshrc` adds the following user installations to PATH:

```sh
export PATH="$HOME/.local/bin:$HOME/.local/share/thesis-tools/bin:$HOME/Library/TinyTeX/bin/universal-darwin:$PATH"
```

VS Code's user settings point Git to that standalone installation. Open a new
terminal, then check `git --version`, `make --version`, `python3 --version`, and
`uv --version`. User-level `python` and `python3` links point to Python 3.12.9,
so they do not invoke macOS's unavailable developer-tools placeholder.

### Repeated Command Line Tools dialog from VS Code

VS Code was opened before standalone Git was installed. Its built-in Git
extension now uses the configured Git 2.56.0, but the separate agent host was
still running with a GUI PATH that omitted user tools. The VS Code `agenthost.log`
showed repeated `git rev-parse --show-toplevel` failures from `xcode-select`,
which caused the macOS install dialog.

A user-level LaunchAgent at
`~/Library/LaunchAgents/com.kei.thesis-git-path.plist` now adds only
`~/.local/share/thesis-gui-bin` ahead of Apple's system paths for newly
launched GUI apps. That directory contains a `git` link to the working
standalone executable. The LaunchAgent has been bootstrapped in the current GUI
session and will load at login. Check its effective PATH with
`launchctl print gui/$(id -u) | grep 'PATH =>'` and check Git with
`~/.local/share/thesis-gui-bin/git --version`.

**Fully quit VS Code with Command-Q and reopen it** so its agent host inherits
the updated GUI PATH. A window reload alone may retain the old app environment.
The same applies to any other GUI app opened before the change. The standalone
Git works without Apple's Command Line Tools; the macOS dialog does not mean the
repository lacks Git. The Apple installer is still unavailable on this laptop.

## Data, environment, and matcher

Keep credentials in the ignored `.env`; use `.env.example` as a template on a
clean clone. The existing `.env` was retained. The configured external PDF store
is `/Volumes/master_thesis/cochrane_pdf_store`; connect that drive before PDF
verification, acquisition, or matcher full-text access.

Install [Docker Desktop for Apple Silicon](https://docs.docker.com/desktop/setup/install/mac-install/),
open it, and complete its first-run setup. Start the pinned Qdrant service:

```sh
docker compose -f docker-compose.matcher.yml up -d
.venv/bin/python matcher.py verify --config matcher.toml
.venv/bin/python matcher.py verify --config matcher.alessandro.toml
```

Existing vectors are stored under `.cache/study_matcher/qdrant`. The migrated
database was backed up to `.cache/setup/qdrant-before-first-start` before its
first startup. Do not replace it with an empty database or re-embed existing
data just to test the installation.

The matcher `verify` command checks configuration, saved sample hashes, and
Qdrant availability. Its `live_run_ready` flag does **not** prove that the LLM
endpoint or API credentials actually work. Test the configured Gemma transport:

```sh
.venv/bin/python gemma_connection_test.py --timeout 20
```

The configured chair-hosted endpoint may require university network/VPN access.
This command makes a small live model request. Indexing and optimization can
incur provider charges and are not necessary for an installation smoke test.

Chrome is used directly by Playwright (`channel="chrome"`) and by the thesis
figure renderer. A separate Playwright Chromium download is not needed for
these paths.

## Verification

```sh
.venv/bin/python -m pip check
RUN_FULL_PIPELINE_REGRESSION=1 .venv/bin/python -m pytest -q
```

The suite exercises fixture-based end-to-end runs, determinism, references,
deduplication, PDF handling, matcher tools, optimization, and visualizations.
The optional full-data test validates the transferred final corpus and now
loads `.env` in the same way as the command-line entry point.

For complete recorded pipeline provenance, also run:

```sh
.venv/bin/python main.py verify --config pipeline.toml --mode snapshot
```

The migrated checkpoints currently fail this stricter command: they contain
absolute paths under the previous laptop's username, mixed live/snapshot modes,
and fingerprints from older pipeline code and figure versions. Passing the
tests does not make these checkpoints current. They were preserved rather than
rewritten to claim a fresh run. The original WHO HTML snapshot directory is
also absent, so a complete offline replay requires recovering those original
inputs first. Do not overwrite the transferred results to repair provenance.

## LaTeX

[TinyTeX](https://yihui.org/tinytex/) is installed at `~/Library/TinyTeX`.
The thesis needs `latexmk`, `pdflatex`, `biber`, and `xindy`, plus the packages
listed in `latex/settings.tex`. Additional package names needed on this setup
include `lstaddons` (provides `lstautogobble`), `psnfss` (provides `pifont`),
`babel-english`, `babel-german`, `hyphen-german`, `colortbl`, `xifthen`,
`ifmtarg`, and `lscapeenhanced`.

Biber's universal macOS launcher also requires Apple's `lipo`. Since Command
Line Tools were unavailable, the official binary's native arm64 slice was
extracted and installed in its place (Biber 2.22). The untouched universal
binary is preserved at `.cache/setup/biber-universal-original`. A TeX Live
Biber update may restore the universal launcher; install Apple's tools when
available, or repeat the native-slice extraction then.

```sh
make -C latex pdf
```

This regenerates pipeline SVG/PNG figures and compiles `latex/build/main.pdf`.
VS Code's **Thesis: figures + PDF** recipe runs the same command. Generated
figure PNGs can have small binary differences between Chrome/macOS versions.
After installing a missing TeX package, use `latexmk -g` to retry if latexmk
remembers a previous failed compilation.

## Local verification logs

Setup evidence is saved in ignored `.cache/laptop-*` files, including the test
log, pipeline verification errors, relocated output hash audit, matcher
verification reports, Qdrant read-query checks, Gemma connection test, and
LaTeX build logs. These are local machine checks, not a claim of a new full
live collection or benchmark evaluation.

See [the laptop verification report](laptop_verification.md) for the measured
results and remaining limits.
