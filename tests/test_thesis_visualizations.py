import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_optional_pipeline_graphics_match_tracked_documentation() -> None:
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

    graphics = ROOT / "latex" / "figures" / "cochrane_pipeline"
    assert generated_stems == {p.stem for p in graphics.glob("*.png")}
    assert not thesis_stems
    assert r"\begin{tikzpicture}" in chapter
    assert '"$PROJECT_DIR/main.py" visualize' in sync_script
    assert "--config \"$PROJECT_DIR/pipeline.toml\"" in sync_script


def test_manuscript_build_is_independent_of_optional_pipeline_rendering() -> None:
    makefile = (ROOT / "latex" / "Makefile").read_text(encoding="utf-8")

    assert re.search(r"^pdf: check-latexmk$", makefile, re.MULTILINE)
    assert re.search(r"^watch: check-latexmk$", makefile, re.MULTILINE)
    assert "figures:\n\t./scripts/sync-cochrane-visuals.sh" in makefile
