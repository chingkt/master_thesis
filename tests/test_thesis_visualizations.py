import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_thesis_uses_every_generated_pipeline_visualization() -> None:
    sync_script = (
        ROOT / "latex" / "scripts" / "sync-cochrane-visuals.sh"
    ).read_text(encoding="utf-8")
    chapter = (
        ROOT / "latex" / "chapters" / "02_cochrane_dataset.tex"
    ).read_text(encoding="utf-8")

    generated_stems = set(
        re.findall(r"^([a-z0-9_]+)\.svg$", sync_script, re.MULTILINE)
    )
    thesis_stems = set(
        re.findall(r"\{cochrane_pipeline/([a-z0-9_]+)\}", chapter)
    )

    assert generated_stems == thesis_stems
    assert '"$PROJECT_DIR/main.py" visualize' in sync_script
    assert "--config \"$PROJECT_DIR/pipeline.toml\"" in sync_script


def test_all_thesis_build_modes_refresh_pipeline_figures() -> None:
    makefile = (ROOT / "latex" / "Makefile").read_text(encoding="utf-8")

    assert re.search(r"^pdf: check-latexmk figures$", makefile, re.MULTILINE)
    assert re.search(r"^watch: check-latexmk figures$", makefile, re.MULTILINE)
