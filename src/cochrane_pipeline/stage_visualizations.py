from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

from .io import write_text


BLUE = "#0065BD"
LIGHT_BLUE = "#EAF4FB"
MID_BLUE = "#74B5E5"
GREEN = "#4F8F5B"
LIGHT_GREEN = "#EAF5EC"
GOLD = "#D89B00"
LIGHT_GOLD = "#FFF4CC"
TEAL = "#007C78"
LIGHT_TEAL = "#E5F5F3"
RED = "#C4071B"
GRAY = "#6D7479"
LIGHT_GRAY = "#EEF1F3"
TEXT = "#1A1A1A"
WIDTH = 1600
HEIGHT = 900


def _int(row: dict[str, Any], key: str) -> int:
    value = row.get(key)
    if not isinstance(value, int):
        raise ValueError(f"Missing integer stage statistic: {key}")
    return value


def _fmt(value: int | float) -> str:
    if isinstance(value, float):
        return f"{value:,.1f}"
    return f"{value:,}"


def _pct(numerator: int, denominator: int) -> str:
    return f"{numerator / denominator * 100:.1f}%" if denominator else "0.0%"


def _svg_start(
    stage: str,
    title: str,
    subtitle: str,
    *,
    width: int = WIDTH,
    height: int = HEIGHT,
) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
        f"<title>{escape(stage)}: {escape(title)}</title>",
        f'<rect width="{width}" height="{height}" fill="#FFFFFF"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#1A1A1A}.stage{font-size:18px;font-weight:700;fill:#0065BD}.title{font-size:38px;font-weight:700;fill:#0065BD}.subtitle{font-size:20px;fill:#4A4A4A}.section{font-size:25px;font-weight:700;fill:#0065BD}.kpi-value{font-size:31px;font-weight:700;font-variant-numeric:tabular-nums}.kpi-label{font-size:17px;fill:#4A4A4A}.label{font-size:18px;font-weight:700}.value{font-size:19px;font-weight:700;font-variant-numeric:tabular-nums}.small{font-size:16px;fill:#4A4A4A}.note{font-size:17px;fill:#4A4A4A}.node-title{font-size:17px;font-weight:700}.node-value{font-size:24px;font-weight:700;font-variant-numeric:tabular-nums}.white{fill:#FFFFFF}</style>',
        f'<text class="stage" x="50" y="34">{escape(stage)}</text>',
        f'<text class="title" x="50" y="78">{escape(title)}</text>',
        f'<text class="subtitle" x="50" y="112">{escape(subtitle)}</text>',
    ]


def _finish(svg: list[str], output_path: Path) -> Path:
    svg.append("</svg>")
    write_text(output_path, "\n".join(svg))
    return output_path


def _kpis(
    svg: list[str],
    items: list[tuple[str, str]],
    *,
    y: int = 145,
    x: int = 50,
    total_width: int = 1500,
) -> None:
    gap = 12
    item_width = (total_width - gap * (len(items) - 1)) / len(items)
    for index, (label, value) in enumerate(items):
        item_x = x + index * (item_width + gap)
        fill = LIGHT_BLUE if index % 2 == 0 else "#F5F8FA"
        svg.append(
            f'<rect x="{item_x:.1f}" y="{y}" width="{item_width:.1f}" height="105" rx="6" fill="{fill}"/>'
        )
        svg.append(
            f'<text class="kpi-value" x="{item_x + 18:.1f}" y="{y + 47}">{escape(value)}</text>'
        )
        svg.append(
            f'<text class="kpi-label" x="{item_x + 18:.1f}" y="{y + 79}">{escape(label)}</text>'
        )


def _note_box(
    svg: list[str],
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    title: str,
    lines: list[str],
) -> None:
    svg.append(
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="6" '
        f'fill="{LIGHT_GRAY}"/>'
    )
    svg.append(
        f'<text class="label" x="{x + 18}" y="{y + 31}">{escape(title)}</text>'
    )
    for index, line in enumerate(lines):
        svg.append(
            f'<text class="note" x="{x + 18}" y="{y + 61 + index * 25}">'
            f"{escape(line)}</text>"
        )


def _bar(
    svg: list[str],
    *,
    label: str,
    value: int,
    maximum: int,
    x: int,
    y: int,
    width: int,
    color: str,
    suffix: str = "",
) -> None:
    bar_width = width * value / maximum if maximum else 0
    svg.append(f'<text class="label" x="{x}" y="{y + 17}">{escape(label)}</text>')
    svg.append(
        f'<rect x="{x + 230}" y="{y}" width="{width}" height="24" rx="3" fill="{LIGHT_GRAY}"/>'
    )
    svg.append(
        f'<rect x="{x + 230}" y="{y}" width="{bar_width:.1f}" height="24" rx="3" fill="{color}"/>'
    )
    svg.append(
        f'<text class="value" x="{x + 245 + bar_width:.1f}" y="{y + 19}">{_fmt(value)}{escape(suffix)}</text>'
    )


def _flow_node(
    svg: list[str],
    *,
    x: int,
    y: int,
    width: int,
    title: str,
    value: str,
    fill: str = LIGHT_BLUE,
) -> None:
    title_lines = title.split("\n")
    svg.append(
        f'<rect x="{x}" y="{y}" width="{width}" height="92" rx="6" fill="{fill}" stroke="{BLUE}" stroke-width="1.5"/>'
    )
    title_y = y + (25 if len(title_lines) > 1 else 33)
    for index, line in enumerate(title_lines):
        svg.append(
            f'<text class="node-title" x="{x + width / 2:.1f}" '
            f'y="{title_y + index * 20}" text-anchor="middle">{escape(line)}</text>'
        )
    svg.append(
        f'<text class="node-value" x="{x + width / 2:.1f}" '
        f'y="{y + (76 if len(title_lines) > 1 else 67)}" '
        f'text-anchor="middle">{escape(value)}</text>'
    )


def _arrow(svg: list[str], x1: int, y1: int, x2: int, y2: int) -> None:
    svg.append(
        f'<line x1="{x1}" y1="{y1}" x2="{x2 - 12}" y2="{y2}" stroke="{BLUE}" stroke-width="2"/>'
    )
    svg.append(
        f'<path d="M {x2 - 12} {y2 - 6} L {x2} {y2} L {x2 - 12} {y2 + 6} Z" fill="{BLUE}"/>'
    )


def _path_arrow(
    svg: list[str],
    path: str,
    *,
    end_x: int,
    end_y: int,
    color: str = BLUE,
    dashed: bool = False,
) -> None:
    dash = ' stroke-dasharray="7 6"' if dashed else ""
    svg.append(
        f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2"{dash}/>'
    )
    svg.append(
        f'<path d="M {end_x - 12} {end_y - 6} L {end_x} {end_y} '
        f'L {end_x - 12} {end_y + 6} Z" fill="{color}"/>'
    )


def _vertical_arrow(
    svg: list[str],
    *,
    x: int,
    y1: int,
    y2: int,
    dashed: bool = False,
) -> None:
    dash = ' stroke-dasharray="8 7"' if dashed else ""
    svg.append(
        f'<line x1="{x}" y1="{y1}" x2="{x}" y2="{y2 - 12}" '
        f'stroke="{BLUE}" stroke-width="2"{dash}/>'
    )
    svg.append(
        f'<path d="M {x - 6} {y2 - 12} L {x} {y2} L {x + 6} {y2 - 12} Z" '
        f'fill="{BLUE}"/>'
    )


def _study_icon(svg: list[str], *, x: int, y: int, color: str = BLUE) -> None:
    svg.append(f'<circle cx="{x}" cy="{y - 8}" r="9" fill="{color}"/>')
    svg.append(
        f'<path d="M {x - 16} {y + 17} Q {x} {y + 2} {x + 16} {y + 17}" '
        f'fill="none" stroke="{color}" stroke-width="7" stroke-linecap="round"/>'
    )


def _publication_icon(
    svg: list[str], *, x: int, y: int, color: str = BLUE
) -> None:
    svg.append(
        f'<rect x="{x}" y="{y}" width="28" height="36" rx="3" '
        f'fill="#FFFFFF" stroke="{color}" stroke-width="2"/>'
    )
    for offset in (10, 17, 24):
        svg.append(
            f'<line x1="{x + 6}" y1="{y + offset}" x2="{x + 22}" '
            f'y2="{y + offset}" stroke="{color}" stroke-width="2"/>'
        )


def _data_model(summary: dict[str, Any], output_path: Path) -> Path:
    del summary
    svg = _svg_start(
        "Conceptual Model",
        "Dataset Units and Relationships",
        "Concrete corpus example: ARCTOS records resolve into linked study and publication identities",
        width=1800,
        height=960,
    )
    columns = [
        (40, 590, "1. Review-specific records"),
        (660, 510, "2. Resolve identities independently"),
        (1200, 560, "3. Link resolved identities"),
    ]
    for x, width, label in columns:
        svg.append(
            f'<rect x="{x}" y="145" width="{width}" height="42" rx="5" fill="{BLUE}"/>'
        )
        svg.append(
            f'<text class="label white" x="{x + width / 2:.1f}" y="173" '
            f'text-anchor="middle">{escape(label)}</text>'
        )

    review_cards = [
        (
            60,
            "Review 1",
            ["Darbepoetin for", "anaemia of CKD"],
            ["ARCTOS Study", "2008"],
        ),
        (
            250,
            "Review 2",
            ["CERA for anaemia", "of CKD"],
            ["ARCTOS Study", "2008"],
        ),
        (
            440,
            "Review 3",
            ["ESA network", "meta-analysis"],
            ["ARCTOS 2008"],
        ),
    ]
    for x, review, review_title, entry_lines in review_cards:
        svg.append(
            f'<rect x="{x}" y="220" width="170" height="400" rx="8" '
            f'fill="#FFFFFF" stroke="{MID_BLUE}" stroke-width="2"/>'
        )
        _publication_icon(svg, x=x + 18, y=235, color=BLUE)
        svg.append(f'<text class="label" x="{x + 58}" y="260">{review}</text>')
        for index, line in enumerate(review_title):
            svg.append(
                f'<text class="small" x="{x + 15}" y="{292 + index * 21}">'
                f'{escape(line)}</text>'
            )
        svg.append(
            f'<rect x="{x + 5}" y="325" width="160" height="245" rx="6" '
            f'fill="{LIGHT_GREEN}"/>'
        )
        _study_icon(svg, x=x + 85, y=348, color=GREEN)
        svg.append(
            f'<text x="{x + 85}" y="383" text-anchor="middle" font-size="16" '
            f'font-weight="700" fill="{TEXT}">Study entry</text>'
        )
        entry_y = 402 if len(entry_lines) > 1 else 411
        for index, line in enumerate(entry_lines):
            svg.append(
                f'<text class="small" x="{x + 85}" y="{entry_y + index * 18}" '
                f'text-anchor="middle" font-size="14" font-weight="700">'
                f'{escape(line)}</text>'
            )
        for index, citation_label in enumerate(
            ("Macdougall 2008", "Kessler 2010")
        ):
            y = 455 + index * 55
            svg.append(
                f'<rect x="{x + 10}" y="{y}" width="150" height="42" rx="5" '
                f'fill="{LIGHT_BLUE}"/>'
            )
            _publication_icon(svg, x=x + 17, y=y + 4, color=BLUE)
            svg.append(
                f'<text x="{x + 53}" y="{y + 27}" font-size="14" '
                f'fill="{TEXT}">{citation_label}</text>'
            )

    _note_box(
        svg,
        x=60,
        y=650,
        width=550,
        height=105,
        title="Registration evidence",
        lines=["NCT00081471 occurs in Review 3's structured field and notes."],
    )
    _note_box(
        svg,
        x=685,
        y=220,
        width=460,
        height=165,
        title="Study deduplication",
        lines=[
            "Three ARCTOS entries",
            "PMID-set Jaccard = 1.0 for every pair",
            "resolve to one deduplicated ARCTOS study",
        ],
    )
    _arrow(svg, 610, 300, 685, 300)
    svg.append('<text class="small" x="648" y="286" text-anchor="middle">entries</text>')

    _note_box(
        svg,
        x=685,
        y=420,
        width=460,
        height=220,
        title="Publication deduplication by PMID",
        lines=[
            "Macdougall 2008 x 3  ->  PMID 18287255",
            "    ->  one PubMed article",
            "Kessler 2010 x 3  ->  PMID 19888948",
            "    ->  one PubMed article",
        ],
    )
    _arrow(svg, 610, 520, 685, 520)
    svg.append('<text class="small" x="648" y="506" text-anchor="middle">citations</text>')

    _note_box(
        svg,
        x=685,
        y=680,
        width=460,
        height=145,
        title="WHO augmentation",
        lines=[
            "NCT00081471 resolves to one accepted",
            "WHO registry record after validation.",
        ],
    )
    _arrow(svg, 610, 730, 685, 730)
    svg.append('<text class="small" x="648" y="716" text-anchor="middle">registry ID</text>')

    svg.append(
        f'<rect x="1225" y="220" width="510" height="670" rx="10" '
        f'fill="{LIGHT_TEAL}" stroke="{TEAL}" stroke-width="2"/>'
    )
    svg.append(f'<circle cx="1480" cy="315" r="66" fill="{BLUE}"/>')
    _study_icon(svg, x=1480, y=297, color="#FFFFFF")
    svg.append('<text class="label white" x="1480" y="342" text-anchor="middle">ARCTOS</text>')
    svg.append('<text class="small white" x="1480" y="363" text-anchor="middle">study</text>')

    final_publications = [
        (1260, 500, 210, BLUE, "PubMed article", "Macdougall 2008"),
        (1500, 500, 210, BLUE, "PubMed article", "Kessler 2010"),
        (
            1360,
            680,
            250,
            TEAL,
            "WHO registry record",
            "NCT00081471",
        ),
    ]
    for x, y, width, color, title, identifier in final_publications:
        svg.append(
            f'<rect x="{x}" y="{y}" width="{width}" height="100" rx="7" '
            f'fill="#FFFFFF" stroke="{color}" stroke-width="2"/>'
        )
        _publication_icon(svg, x=x + 18, y=y + 22, color=color)
        svg.append(f'<text class="label" x="{x + 60}" y="{y + 43}">{title}</text>')
        svg.append(f'<text class="small" x="{x + 60}" y="{y + 72}">{identifier}</text>')
    svg.append(
        f'<path d="M 1450 377 L 1365 500" fill="none" stroke="{BLUE}" stroke-width="3"/>'
    )
    svg.append(
        f'<path d="M 1510 377 L 1605 500" fill="none" stroke="{BLUE}" stroke-width="3"/>'
    )
    svg.append(
        f'<path d="M 1480 381 L 1480 680" fill="none" stroke="{TEAL}" '
        f'stroke-width="3" stroke-dasharray="8 6"/>'
    )
    svg.append(
        '<text class="small" x="1480" y="645" text-anchor="middle">Stage 5 augmentation</text>'
    )
    svg.append(
        '<text class="note" x="1480" y="845" text-anchor="middle">'
        'One study can link to several publications.</text>'
    )
    svg.append(
        '<text class="note" x="1480" y="872" text-anchor="middle">'
        'Each retained publication links to exactly one study.</text>'
    )

    _arrow(svg, 1145, 300, 1225, 300)
    _arrow(svg, 1145, 530, 1225, 530)
    _arrow(svg, 1145, 745, 1225, 745)
    svg.append(
        '<text class="small" x="900" y="910" text-anchor="middle">'
        'Concrete example from the processed corpus; review titles are shortened for readability.</text>'
    )
    return _finish(svg, output_path)


def _study_deduplication_logic(
    summary: dict[str, Any], output_path: Path
) -> Path:
    threshold = float((summary.get("method") or {}).get("jaccard_threshold") or 0.5)
    svg = _svg_start(
        "Stage 03 Method",
        "Conservative Study Deduplication",
        "Automatic merges require shared publication evidence and group-wide compatibility",
        width=1800,
        height=1030,
    )
    svg.append('<text class="section" x="50" y="175">Decision Process</text>')
    decisions = [
        (
            210,
            "Candidate study-entry pair",
            ["Only entries sharing at least one PMID are candidates."],
        ),
        (
            345,
            "Shared PMID?",
            ["A name match alone can never create a merge."],
        ),
        (
            480,
            "Sufficient pair evidence?",
            [
                f"Jaccard >= {threshold:.1f}, or shared PMID plus compatible names."
            ],
        ),
        (
            615,
            "Entries from the same review?",
            ["Same-review entries are protected from automatic merging."],
        ),
        (
            750,
            "Complete-link group check",
            ["Every pair across both proposed groups must be compatible."],
        ),
    ]
    for index, (y, title, lines) in enumerate(decisions):
        _note_box(
            svg,
            x=50,
            y=y,
            width=540,
            height=100,
            title=title,
            lines=lines,
        )
        if index < len(decisions) - 1:
            _vertical_arrow(svg, x=320, y1=y + 100, y2=decisions[index + 1][0])
    _note_box(
        svg,
        x=50,
        y=885,
        width=540,
        height=95,
        title="Merge the two groups",
        lines=["The accepted relation and its evidence remain auditable."],
    )
    _vertical_arrow(svg, x=320, y1=850, y2=885)

    outcomes = [
        (345, "No", "Do not merge", ["No shared publication evidence."]),
        (480, "No", "Do not merge", ["Pair evidence is insufficient."]),
        (615, "Yes", "Audit only", ["No automatic same-review merge."]),
        (750, "No", "Block group join", ["Prevents a transitive over-merge."]),
    ]
    for y, branch, title, lines in outcomes:
        _arrow(svg, 590, y + 50, 670, y + 50)
        svg.append(
            f'<text class="small" x="630" y="{y + 37}" text-anchor="middle">{branch}</text>'
        )
        _note_box(
            svg,
            x=670,
            y=y,
            width=250,
            height=100,
            title=title,
            lines=lines,
        )
    for y in (445, 580, 715, 850):
        svg.append(
            f'<text class="small" x="340" y="{y - 8}" text-anchor="start">'
            f'{"No" if y == 715 else "Yes"}</text>'
        )

    svg.append('<text class="section" x="1010" y="175">Complete-Link Example</text>')
    svg.append(
        f'<rect x="985" y="205" width="510" height="185" rx="8" '
        f'fill="{LIGHT_GREEN}" stroke="{GREEN}" stroke-width="2"/>'
    )
    svg.append('<text class="label" x="1010" y="235">Existing accepted group</text>')
    example_nodes = [(1010, "A"), (1290, "B"), (1570, "C")]
    for x, label in example_nodes:
        _flow_node(
            svg,
            x=x,
            y=255,
            width=180,
            title=f"Entry {label}",
            value=label,
            fill=LIGHT_GREEN if label in {"A", "B"} else LIGHT_BLUE,
        )
    svg.append(
        f'<line x1="1190" y1="301" x2="1290" y2="301" stroke="{GREEN}" stroke-width="4"/>'
    )
    svg.append('<text class="small" x="1240" y="285" text-anchor="middle">accepted earlier</text>')
    svg.append(
        f'<line x1="1470" y1="301" x2="1570" y2="301" stroke="{GRAY}" stroke-width="4" stroke-dasharray="8 6"/>'
    )
    svg.append('<text class="small" x="1520" y="285" text-anchor="middle">B-C fails</text>')
    svg.append(
        f'<path d="M 1100 360 L 1100 420 L 1660 420 L 1660 360" fill="none" stroke="{GREEN}" stroke-width="3"/>'
    )
    svg.append('<text class="small" x="1380" y="445" text-anchor="middle">A-C passes</text>')
    svg.append(
        f'<rect x="1010" y="490" width="740" height="82" rx="6" fill="{LIGHT_GOLD}"/>'
    )
    svg.append('<text class="label" x="1030" y="520">Ordering cue</text>')
    svg.append(
        '<text class="note" x="1030" y="550">A-B is accepted first in stable ID order; C must then pass against both A and B.</text>'
    )
    _note_box(
        svg,
        x=1050,
        y=625,
        width=300,
        height=115,
        title="Final group",
        lines=["{A, B}"],
    )
    _note_box(
        svg,
        x=1430,
        y=625,
        width=280,
        height=115,
        title="Separate group",
        lines=["{C}"],
    )
    svg.append(
        f'<line x1="1372" y1="664" x2="1408" y2="700" '
        f'stroke="{RED}" stroke-width="7" stroke-linecap="round"/>'
    )
    svg.append(
        f'<line x1="1408" y1="664" x2="1372" y2="700" '
        f'stroke="{RED}" stroke-width="7" stroke-linecap="round"/>'
    )
    svg.append(
        f'<text class="small" x="1390" y="730" text-anchor="middle" '
        f'fill="{RED}">join blocked</text>'
    )
    return _finish(svg, output_path)


def _mesh_selection_logic(summary: dict[str, Any], output_path: Path) -> Path:
    selected_stage = summary["stages"]["selected"]
    method = selected_stage["selection_method"]
    category_definitions: list[str] = []
    for category in method.get("categories") or []:
        name = str(category.get("name") or category.get("category_id") or "")
        for prefix in category.get("tree_prefixes") or []:
            suffix = f" ({prefix})"
            display_name = name[: -len(suffix)] if name.endswith(suffix) else name
            category_definitions.append(f"{prefix} = {display_name}")
    maximum_year = int(method.get("maximum_publication_year") or 2026)
    svg = _svg_start(
        "Stage 06 Method",
        "MeSH Evaluation Selection Logic",
        "A PubMed article selects its linked study only when every eligibility condition passes",
        width=1800,
        height=650,
    )
    svg.append(
        f'<rect x="35" y="145" width="1740" height="460" rx="8" fill="#F7FAFC"/>'
    )

    # Trigger publication card.
    svg.append(
        f'<rect x="65" y="245" width="255" height="210" rx="8" fill="#FFFFFF" '
        f'stroke="{BLUE}" stroke-width="2"/>'
    )
    svg.append(f'<rect x="65" y="245" width="255" height="12" rx="6" fill="{BLUE}"/>')
    svg.append('<text class="label" x="90" y="295">Candidate article</text>')
    svg.append(
        f'<rect x="90" y="320" width="92" height="30" rx="15" fill="{LIGHT_BLUE}"/>'
    )
    svg.append('<text class="small" x="136" y="341" text-anchor="middle">PubMed</text>')
    svg.append('<text class="note" x="90" y="385">Carries PMID metadata</text>')
    svg.append('<text class="note" x="90" y="413">and may trigger selection.</text>')
    _arrow(svg, 320, 350, 395, 350)

    # Eligibility gate with the configured MeSH roots written out in full.
    svg.append(
        f'<rect x="395" y="175" width="1000" height="400" rx="8" fill="#FFFFFF" '
        f'stroke="{GOLD}" stroke-width="3"/>'
    )
    svg.append(f'<rect x="395" y="175" width="1000" height="52" rx="6" fill="{LIGHT_GOLD}"/>')
    svg.append('<text class="label" x="420" y="208">Eligibility gate: every condition must pass</text>')
    checklist = [
        (270, "Text available", "Title or abstract is non-empty"),
        (
            350,
            "Selected MeSH category",
            "A descriptor tree number equals or descends from a configured root",
        ),
        (485, "Year in scope", f"Publication year <= {maximum_year}"),
    ]
    for y, title, detail in checklist:
        svg.append(f'<circle cx="430" cy="{y}" r="15" fill="{GREEN}"/>')
        svg.append(f'<text class="label white" x="430" y="{y + 6}" text-anchor="middle">&#10003;</text>')
        svg.append(f'<text class="label" x="460" y="{y - 2}">{escape(title)}</text>')
        svg.append(f'<text class="small" x="460" y="{y + 22}">{escape(detail)}</text>')
    for index, definition in enumerate(category_definitions):
        column = index % 2
        row = index // 2
        svg.append(
            f'<text class="note" x="{500 + column * 450}" y="{410 + row * 28}">'
            f'{escape(definition)}</text>'
        )
    _arrow(svg, 1395, 375, 1460, 375)
    svg.append(
        f'<rect x="1460" y="300" width="290" height="150" rx="8" '
        f'fill="{LIGHT_TEAL}" stroke="{TEAL}" stroke-width="2"/>'
    )
    svg.append(
        '<text class="label" x="1605" y="340" text-anchor="middle">Result</text>'
    )
    svg.append(
        '<text class="note" x="1605" y="375" text-anchor="middle">'
        'The study linked to the</text>'
    )
    svg.append(
        '<text class="note" x="1605" y="402" text-anchor="middle">'
        'article is selected for</text>'
    )
    svg.append(
        '<text class="note" x="1605" y="429" text-anchor="middle">'
        'evaluation.</text>'
    )
    return _finish(svg, output_path)


def _stage_01(summary: dict[str, Any], output_path: Path) -> Path:
    parsed = summary["stages"]["parsed"]
    studies = _int(parsed, "study_entity_count")
    publications = _int(parsed, "publication_record_count")
    svg = _svg_start(
        "Stage 01",
        "Parse Cochrane Review HTML",
        "One deterministic review JSON per source HTML; no filtering is applied yet",
        height=500,
    )
    svg.append('<text class="section" x="50" y="180">Parser Boundary</text>')
    _flow_node(svg, x=50, y=220, width=310, title="Review HTML", value=_fmt(_int(parsed, "review_count")))
    _arrow(svg, 360, 266, 415, 266)
    _flow_node(svg, x=415, y=220, width=330, title="Review JSON files", value=_fmt(_int(parsed, "review_count")))
    _arrow(svg, 745, 266, 800, 266)
    _flow_node(svg, x=800, y=220, width=330, title="Study entries", value=_fmt(studies))
    _arrow(svg, 1130, 266, 1185, 266)
    _flow_node(svg, x=1185, y=220, width=365, title="Publication records", value=_fmt(publications))
    return _finish(svg, output_path)


def _stage_02(summary: dict[str, Any], output_path: Path) -> Path:
    parsed = summary["stages"]["parsed"]
    included = summary["stages"]["included"]
    total_studies = _int(parsed, "study_entity_count")
    total_publications = _int(parsed, "publication_record_count")
    included_studies = _int(included, "study_entity_count")
    excluded_studies = _int(included, "excluded_study_entity_count")
    included_publications = _int(included, "publication_record_count")
    excluded_publications = _int(included, "excluded_publication_record_count")
    svg = _svg_start(
        "Stage 02",
        "Keep Included Studies Only",
        "Excluded Cochrane studies and their publications are removed from every downstream stage",
    )
    svg.append('<text class="section" x="50" y="175">Included Versus Excluded</text>')
    _bar(svg, label="Included studies", value=included_studies, maximum=total_studies, x=50, y=215, width=900, color=BLUE)
    _bar(svg, label="Excluded studies", value=excluded_studies, maximum=total_studies, x=50, y=270, width=900, color=GRAY)
    _bar(svg, label="Included publications", value=included_publications, maximum=total_publications, x=50, y=345, width=900, color=BLUE)
    _bar(svg, label="Excluded publications", value=excluded_publications, maximum=total_publications, x=50, y=400, width=900, color=GRAY)
    one = _int(included, "included_studies_with_one_publication")
    multiple = _int(included, "included_studies_with_more_than_one_publication")
    zero = included_studies - one - multiple
    svg.append('<text class="section" x="50" y="515">Included Study Multiplicity</text>')
    for index, (label, value, color) in enumerate(
        (("0 publications", zero, GRAY), ("1 publication", one, MID_BLUE), (">1 publications", multiple, GREEN))
    ):
        x = 50 + index * 500
        svg.append(f'<rect x="{x}" y="550" width="460" height="85" rx="5" fill="{LIGHT_GRAY}"/>')
        svg.append(f'<rect x="{x}" y="550" width="12" height="85" fill="{color}"/>')
        svg.append(f'<text class="value" x="{x + 30}" y="585">{_fmt(value)} ({_pct(value, included_studies)})</text>')
        svg.append(f'<text class="small" x="{x + 30}" y="615">{escape(label)}</text>')
    return _finish(svg, output_path)


def _stage_03(summary: dict[str, Any], output_path: Path) -> Path:
    normalized = summary["stages"]["normalized"]
    deduplicated_study_count = (
        _int(normalized, "study_entity_count")
        - _int(normalized, "duplicate_study_entities_removed")
    )
    svg = _svg_start(
        "Stage 03",
        "Normalize PMIDs and Deduplicate",
        (
            "Publications deduplicate by PMID, study entries merge across "
            "reviews, and publications linked to multiple studies are removed"
        ),
        height=780,
    )
    svg.append('<text class="section" x="50" y="175">Publication Track</text>')
    publication_nodes = [
        ("Included publication occurrences", _int(normalized, "source_publication_records_seen")),
        ("Valid PMID occurrences", _int(normalized, "source_publication_records_with_valid_pmid")),
        (
            "Unique PMID publications",
            _int(
                normalized,
                "deduplicated_pmid_publication_count_before_one_to_one_filter",
            ),
        ),
        (
            "Publications after\nambiguity filter",
            _int(normalized, "unique_pmid_publication_count"),
        ),
    ]
    for index, (label, value) in enumerate(publication_nodes):
        x = 50 + index * 380
        _flow_node(svg, x=x, y=205, width=330, title=label, value=_fmt(value))
        if index < len(publication_nodes) - 1:
            _arrow(svg, x + 330, 251, x + 380, 251)
    svg.append('<text class="section" x="50" y="350">Cross-Review Study Deduplication</text>')
    study_nodes = [
        ("Included study entries", _int(normalized, "included_study_entities_seen")),
        ("Study entries with PMID links", _int(normalized, "study_entity_count")),
        ("Deduplicated studies", deduplicated_study_count),
        (
            "Studies retained after\nPMID ambiguity filter",
            _int(normalized, "study_cluster_count"),
        ),
    ]
    for index, (label, value) in enumerate(study_nodes):
        x = 50 + index * 380
        _flow_node(
            svg,
            x=x,
            y=380,
            width=330,
            title=label,
            value=_fmt(value),
            fill=LIGHT_GREEN if index == 3 else LIGHT_BLUE,
        )
        if index < len(study_nodes) - 1:
            _arrow(svg, x + 330, 426, x + 380, 426)
    _note_box(
        svg,
        x=50,
        y=535,
        width=1500,
        height=125,
        title="PMID ambiguity filter",
        lines=[
            "A PMID is ambiguous when it remains linked to more than one deduplicated study.",
            "The publication and all of its links are removed so every retained publication has one study label.",
        ],
    )
    return _finish(svg, output_path)


def _stage_04(summary: dict[str, Any], output_path: Path) -> Path:
    available = summary["stages"]["pdf_available"]
    downloaded = summary["stages"]["pdf_downloaded"]
    normalized_count = _int(available, "source_normalized_publication_count")
    candidate_count = _int(available, "computed_openalex_pdf_available_publication_count")
    target_count = _int(downloaded, "endpoint_verified_target_publication_count")
    downloaded_count = _int(downloaded, "downloaded_verified_publication_count")
    svg = _svg_start(
        "Stage 04",
        "Enrich Metadata and Audit PDF Coverage",
        "Text determines dataset eligibility; PDF qualification is tracked independently from membership",
        height=680,
    )
    svg.append('<text class="section" x="50" y="175">PDF Qualification and Download Funnel</text>')
    funnel = [
        ("Publications enriched with\nPubMed + OpenAlex metadata", normalized_count),
        ("OpenAlex availability signal", candidate_count),
        ("Public no-API-key URL verified", target_count),
        ("Downloaded and verified", downloaded_count),
    ]
    for index, (label, value) in enumerate(funnel):
        x = 50 + index * 370
        _flow_node(
            svg,
            x=x,
            y=205,
            width=315,
            title=label,
            value=_fmt(value),
            fill=LIGHT_GREEN if index == 3 else LIGHT_BLUE,
        )
        if index < len(funnel) - 1:
            _arrow(svg, x + 315, 251, x + 370, 251)
    gate_labels = [
        ("route signal", 393),
        ("public URL + PDF signature", 763),
        ("full-file validation", 1133),
    ]
    for label, x in gate_labels:
        svg.append(
            f'<text class="small" x="{x}" y="315" text-anchor="middle">'
            f"{escape(label)}</text>"
        )
    svg.append('<text class="section" x="50" y="385">Funnel Definitions</text>')
    _note_box(
        svg,
        x=50,
        y=420,
        width=480,
        height=165,
        title="Metadata enriched",
        lines=[
            "PubMed title, abstract and MeSH metadata,",
            "plus OpenAlex work and access metadata,",
            "are joined to each PMID publication.",
        ],
    )
    _note_box(
        svg,
        x=560,
        y=420,
        width=480,
        height=165,
        title="OpenAlex availability signal",
        lines=[
            "OpenAlex reports a candidate PDF location.",
            "This is an availability hint, not proof that",
            "the URL returns a valid PDF.",
        ],
    )
    _note_box(
        svg,
        x=1070,
        y=420,
        width=480,
        height=165,
        title="No-API-key URL",
        lines=[
            "The route is accessible without an OpenAlex",
            "content API key and must pass HTTP and",
            "PDF-signature verification.",
        ],
    )
    return _finish(svg, output_path)


def _stage_06_mesh(summary: dict[str, Any], output_path: Path) -> Path:
    selected_stage = summary["stages"]["selected"]
    vector = selected_stage["scopes"]["vector"]
    selected = selected_stage["scopes"]["selected"]
    method = selected_stage["selection_method"]
    svg = _svg_start(
        "Stage 06",
        "Select MeSH Categories",
        (
            "Create a multi-label evaluation corpus in which each publication "
            "links to exactly one study"
        ),
    )
    _kpis(
        svg,
        [
            ("Full-corpus studies", _fmt(_int(vector, "study_count"))),
            (
                "Full-corpus publications",
                _fmt(_int(vector, "unique_publication_count")),
            ),
            ("Evaluation studies", _fmt(_int(selected, "study_count"))),
            ("Evaluation publications", _fmt(_int(selected, "unique_publication_count"))),
        ],
    )
    svg.append(
        '<text class="section" x="50" y="315">'
        "Evaluation Studies by Category</text>"
    )
    category_labels = {
        str(row["category_id"]): str(row["name"])
        for row in method.get("categories") or []
    }
    category_counts = (selected.get("study_category_overlap") or {}).get("category_label_counts") or {}
    category_rows = [
        (category_labels.get(category_id, category_id), int(count))
        for category_id, count in category_counts.items()
    ]
    maximum_category = max([value for _, value in category_rows] + [1])
    for index, (label, value) in enumerate(category_rows):
        _bar(svg, label=label, value=value, maximum=maximum_category, x=50, y=350 + index * 56, width=600, color=BLUE)
    svg.append(
        '<text class="section" x="1050" y="315">'
        "Evaluation PubMed Publication Years</text>"
    )
    strata = selected.get("publication_year_strata") or {}
    strata_rows = [
        ("Before 2000", int(strata.get("before_2000", 0))),
        ("2000-2009", int(strata.get("2000_2009", 0))),
        ("2010-2019", int(strata.get("2010_2019", 0))),
        (f"2020-{method.get('maximum_publication_year', 2026)}", int(strata.get(f"2020_{method.get('maximum_publication_year', 2026)}", 0))),
    ]
    maximum_year = max([value for _, value in strata_rows] + [1])
    for index, (label, value) in enumerate(strata_rows):
        _bar(
            svg,
            label=label,
            value=value,
            maximum=maximum_year,
            x=1050,
            y=350 + index * 56,
            width=190,
            color=GREEN,
        )
    return _finish(svg, output_path)


def _stage_05_who(summary: dict[str, Any], output_path: Path) -> Path:
    who = summary["stages"]["who"]
    in_progress = who.get("collection_status") == "in_progress"
    accepted = _int(who, "who_publication_count")
    association_filter = who.get("trial_registration_association_filter") or {}
    pre_filter_associations = _int(
        association_filter, "pre_filter_study_registration_association_count"
    )
    pre_filter_studies = _int(
        association_filter, "pre_filter_candidate_study_count"
    )
    pre_filter_ids = _int(
        association_filter, "pre_filter_candidate_trial_registration_id_count"
    )
    eligible_pairs = _int(
        association_filter, "eligible_study_registration_association_count"
    )
    excluded_pairs = _int(
        association_filter, "excluded_study_registration_association_count"
    )
    rejected = _int(who, "rejected_html_page_count")
    missing_response = eligible_pairs - accepted - rejected
    stored_responses = eligible_pairs - missing_response
    svg = _svg_start(
        "Stage 05",
        (
            "WHO TrialSearch Augmentation (In Progress)"
            if in_progress
            else "WHO TrialSearch Augmentation"
        ),
        (
            "Read-only progress snapshot; validated HTML is retained while the live collector continues"
            if in_progress
            else "Require a unique study-ID association, then retain only populated TrialSearch records"
        ),
        height=1120,
    )
    svg.append(
        '<text class="section" x="50" y="170">Association and Page-Validation Funnel</text>'
    )
    svg.append(
        f'<text class="note" x="50" y="205">Before filtering, '
        f'{_fmt(pre_filter_associations)} associations connect '
        f'{_fmt(pre_filter_studies)} studies to {_fmt(pre_filter_ids)} unique IDs.</text>'
    )
    funnel = [
        ("Candidate study-ID\nassociations", pre_filter_associations),
        ("Eligible one-to-one\npairs", eligible_pairs),
        ("Stored HTML\nresponses", stored_responses),
        ("Accepted WHO\nregistry records", accepted),
    ]
    for index, (label, value) in enumerate(funnel):
        x = 50 + index * 380
        _flow_node(
            svg,
            x=x,
            y=230,
            width=330,
            title=label,
            value=_fmt(value),
            fill=LIGHT_GREEN if index == 3 else LIGHT_BLUE,
        )
        if index < len(funnel) - 1:
            _arrow(svg, x + 330, 276, x + 380, 276)
    transition_labels = [
        (f"{_fmt(excluded_pairs)} ambiguous excluded", 405),
        (f"{_fmt(missing_response)} response unavailable", 785),
        (f"{_fmt(rejected)} pages rejected", 1165),
    ]
    for label, x in transition_labels:
        svg.append(
            f'<text class="small" x="{x}" y="345" text-anchor="middle">'
            f"{escape(label)}</text>"
        )
    svg.append('<text class="section" x="50" y="405">Funnel Definitions</text>')
    _note_box(
        svg,
        x=50,
        y=430,
        width=720,
        height=130,
        title="Ambiguous association",
        lines=[
            "Excluded before lookup when one study has multiple candidate IDs,",
            "or one registration ID is associated with multiple studies.",
        ],
    )
    _note_box(
        svg,
        x=800,
        y=430,
        width=750,
        height=130,
        title="Rejected page",
        lines=[
            "Stored HTML that lacks a matching dedicated ID or title,",
            "or contains fewer than four populated registry fields.",
        ],
    )
    svg.append(
        f'<text class="section" x="50" y="620">'
        f"Accepted WHO Registry Records by Source ({_fmt(accepted)} total)</text>"
    )
    registry_display_names = {
        "Clinical Trials Registry India": "CTRI",
    }
    all_registry_rows = sorted(
        (
            (registry_display_names.get(str(name), str(name)), int(value))
            for name, value in (who.get("registry_counts") or {}).items()
        ),
        key=lambda row: (-row[1], row[0]),
    )
    registry_rows = all_registry_rows[:7]
    other_count = accepted - sum(value for _, value in registry_rows)
    if other_count > 0:
        registry_rows.append(("Other registries", other_count))
    registry_maximum = max([value for _, value in registry_rows] + [1])
    for index, (label, value) in enumerate(registry_rows):
        _bar(
            svg,
            label=label,
            value=value,
            maximum=registry_maximum,
            x=50,
            y=655 + index * 55,
            width=1050,
            color=BLUE,
        )
    return _finish(svg, output_path)


def _stage_07(summary: dict[str, Any], output_path: Path) -> Path:
    final = summary["final"]
    selected = final["selected_evaluation"]
    categories = final.get("category_statistics") or []
    rows = [
        ("Full retrieval corpus", final["vector"], LIGHT_BLUE),
        ("MeSH evaluation corpus", final["selected_evaluation"], "#F5F8FA"),
    ]
    svg = _svg_start(
        "Stage 07",
        "Final Publication Corpora",
        "PubMed articles and WHO registry records are reported separately",
        height=1120,
    )
    headers = [
        "Corpus",
        "Studies",
        "PubMed articles",
        "WHO registry records",
        "Studies >1 pub.",
    ]
    widths = [440, 220, 300, 320, 220]
    x0 = 50
    y0 = 145
    header_height = 68
    row_height = 68
    svg.append(f'<rect x="{x0}" y="{y0}" width="1500" height="{header_height}" rx="6" fill="{BLUE}"/>')
    x = x0
    for header, width in zip(headers, widths, strict=True):
        svg.append(f'<text class="label white" x="{x + width / 2:.1f}" y="{y0 + 41}" text-anchor="middle">{escape(header)}</text>')
        x += width
    for index, (dataset, row, fill) in enumerate(rows):
        y = y0 + header_height + index * row_height
        publication_types = row.get("publication_type_counts") or {}
        studies = _int(row, "study_count")
        multiple = _int(row, "studies_with_more_than_one_publication")
        values = [
            dataset,
            _fmt(studies),
            _fmt(int(publication_types.get("pubmed_article", 0))),
            _fmt(int(publication_types.get("who_trial_registration", 0))),
            _fmt(multiple),
        ]
        svg.append(f'<rect x="{x0}" y="{y}" width="1500" height="{row_height}" fill="{fill}"/>')
        x = x0
        for column, (value, width) in enumerate(zip(values, widths, strict=True)):
            anchor = "start" if column == 0 else "middle"
            text_x = x + 16 if column == 0 else x + width / 2
            svg.append(f'<text class="value" x="{text_x:.1f}" y="{y + 43}" text-anchor="{anchor}">{escape(value)}</text>')
            x += width

    svg.append('<text class="section" x="50" y="385">MeSH Evaluation Corpus by Category</text>')
    category_headers = [
        "Category",
        "Studies",
        "Studies >1 pub.",
        "PubMed articles",
        "WHO registry records",
    ]
    category_widths = [460, 190, 250, 270, 330]
    category_y = 410
    category_header_height = 62
    category_row_height = 58
    svg.append(
        f'<rect x="{x0}" y="{category_y}" width="1500" height="{category_header_height}" rx="6" fill="{BLUE}"/>'
    )
    x = x0
    for header, width in zip(category_headers, category_widths, strict=True):
        svg.append(
            f'<text class="label white" x="{x + width / 2:.1f}" '
            f'y="{category_y + 38}" text-anchor="middle">{escape(header)}</text>'
        )
        x += width
    for index, row in enumerate(categories):
        y = category_y + category_header_height + index * category_row_height
        studies = _int(row, "study_count")
        multiple = _int(row, "studies_with_more_than_one_publication")
        publication_types = row.get("publication_type_counts") or {}
        values = [
            str(row.get("category_name") or row.get("category_id") or ""),
            _fmt(studies),
            _fmt(multiple),
            _fmt(int(publication_types.get("pubmed_article", 0))),
            _fmt(int(publication_types.get("who_trial_registration", 0))),
        ]
        fill = LIGHT_BLUE if index % 2 == 0 else "#F5F8FA"
        svg.append(
            f'<rect x="{x0}" y="{y}" width="1500" height="{category_row_height}" fill="{fill}"/>'
        )
        x = x0
        for column, (value, width) in enumerate(
            zip(values, category_widths, strict=True)
        ):
            anchor = "start" if column == 0 else "middle"
            text_x = x + 14 if column == 0 else x + width / 2
            svg.append(
                f'<text class="value" x="{text_x:.1f}" y="{y + 37}" '
                f'text-anchor="{anchor}">{escape(value)}</text>'
            )
            x += width

    svg.append('<text class="section" x="50" y="785">MeSH-Corpus PubMed Publication Years</text>')
    maximum_year = int((summary.get("method") or {}).get("maximum_publication_year") or 2026)
    year_counts = selected.get("publication_year_six_ranges") or {}
    year_rows = [
        ("Before 1980", int(year_counts.get("before_1980", 0))),
        ("1980-1989", int(year_counts.get("1980_1989", 0))),
        ("1990-1999", int(year_counts.get("1990_1999", 0))),
        ("2000-2009", int(year_counts.get("2000_2009", 0))),
        ("2010-2019", int(year_counts.get("2010_2019", 0))),
        (
            f"2020-{maximum_year}",
            int(year_counts.get(f"2020_{maximum_year}", 0)),
        ),
    ]
    year_maximum = max([value for _, value in year_rows] + [1])
    for index, (label, value) in enumerate(year_rows):
        y = 820 + index * 42
        _bar(
            svg,
            label=label,
            value=value,
            maximum=year_maximum,
            x=50,
            y=y,
            width=440,
            color=MID_BLUE,
        )

    coverage_x = 860
    publication_types = selected.get("publication_type_counts") or {}
    pubmed_count = int(publication_types.get("pubmed_article", 0))
    composition_width = 640
    svg.append(
        f'<text class="section" x="{coverage_x}" y="785">Downloaded PDF Coverage</text>'
    )
    downloaded = _int(selected, "downloaded_pdf_publication_count")
    downloaded_width = (
        composition_width * downloaded / pubmed_count if pubmed_count else 0
    )
    svg.append(
        f'<rect x="{coverage_x}" y="830" width="{composition_width}" height="32" rx="3" fill="{LIGHT_GRAY}"/>'
    )
    svg.append(
        f'<rect x="{coverage_x}" y="830" width="{downloaded_width:.1f}" height="32" rx="3" fill="{GREEN}"/>'
    )
    svg.append(
        f'<text class="value" x="{coverage_x}" y="900">'
        f'{_fmt(downloaded)} of {_fmt(pubmed_count)} PubMed publications ({_pct(downloaded, pubmed_count)})</text>'
    )
    return _finish(svg, output_path)


def _pipeline_overview(summary: dict[str, Any], output_path: Path) -> Path:
    parsed = summary["stages"]["parsed"]
    included = summary["stages"]["included"]
    normalized = summary["stages"]["normalized"]
    downloaded = summary["stages"]["pdf_downloaded"]
    vector = summary["stages"]["selected"]["scopes"]["vector"]
    selected = summary["stages"]["selected"]["scopes"]["selected"]
    who = summary["stages"]["who"]
    final = summary["final"]
    width = 1800
    height = 1250
    svg = _svg_start(
        "Pipeline Overview",
        "Reproducible Cochrane Study-Publication Pipeline",
        "Parallel study and publication tracks; counts change only at the explicitly labeled filter or augmentation",
        width=width,
        height=height,
    )
    stage_labels = [
        ("01 Parse", "HTML -> review JSON"),
        ("02 Included", "remove excluded studies"),
        ("03 Normalize", "PMID and study dedup"),
        ("04 Enrich", "metadata and PDF audit"),
        ("05 WHO", "strict study-ID augmentation"),
        ("06 MeSH", "evaluation corpus"),
        ("07 Export", "final views"),
    ]
    for index, (label, detail) in enumerate(stage_labels):
        x = 50 + index * 245
        svg.append(f'<rect x="{x}" y="145" width="215" height="72" rx="5" fill="{LIGHT_BLUE}"/>')
        svg.append(f'<text class="label" x="{x + 15}" y="174">{escape(label)}</text>')
        svg.append(f'<text class="small" x="{x + 15}" y="200">{escape(detail)}</text>')
        if index < len(stage_labels) - 1:
            _arrow(svg, x + 215, 181, x + 245, 181)
    svg.append('<text class="section" x="50" y="280">Study Track</text>')
    study_track = [
        ("Raw study entries", _int(parsed, "study_entity_count")),
        ("Included study entries", _int(included, "study_entity_count")),
        (
            "Studies retained after\nPMID ambiguity filter",
            _int(normalized, "study_cluster_count"),
        ),
        ("Final full-corpus studies", _int(vector, "study_count")),
    ]
    for index, (label, value) in enumerate(study_track):
        x = 50 + index * 380
        _flow_node(svg, x=x, y=310, width=315, title=label, value=_fmt(value))
        if index < len(study_track) - 1:
            _arrow(svg, x + 315, 356, x + 380, 356)
    selected_x = 50 + (len(study_track) - 1) * 380
    _vertical_arrow(svg, x=selected_x + 157, y1=402, y2=430)
    _flow_node(
        svg,
        x=selected_x,
        y=430,
        width=315,
        title="MeSH evaluation studies",
        value=_fmt(_int(selected, "study_count")),
        fill="#F5F8FA",
    )
    svg.append('<text class="section" x="50" y="560">Publication Track</text>')
    publication_track = [
        ("Raw records", _int(parsed, "publication_record_count")),
        ("Included records", _int(included, "publication_record_count")),
        (
            "PMID publications after\nambiguity filter",
            _int(normalized, "unique_pmid_publication_count"),
        ),
        ("Full retrieval corpus", _int(vector, "unique_publication_count")),
    ]
    for index, (label, value) in enumerate(publication_track):
        x = 50 + index * 380
        _flow_node(svg, x=x, y=590, width=315, title=label, value=_fmt(value))
        if index < len(publication_track) - 1:
            _arrow(svg, x + 315, 636, x + 380, 636)
    coverage_x = 50 + (len(publication_track) - 1) * 380
    _vertical_arrow(
        svg,
        x=coverage_x + 157,
        y1=682,
        y2=710,
        dashed=True,
    )
    _flow_node(
        svg,
        x=coverage_x,
        y=710,
        width=315,
        title="Optional downloaded PDFs",
        value=_fmt(_int(downloaded, "downloaded_verified_publication_count")),
        fill=LIGHT_GREEN,
    )
    svg.append('<text class="section" x="50" y="730">WHO Augmentation</text>')
    svg.append(f'<text class="value" x="50" y="775">{_fmt(_int(who, "who_publication_count"))} verified WHO publications</text>')
    svg.append(
        '<text class="small" x="50" y="805">Linked to studies with '
        "text-eligible PubMed publications; each retained publication links "
        "to exactly one study</text>"
    )
    svg.append('<text class="section" x="50" y="865">Final Dataset Views</text>')
    final_rows = [
        ("Full retrieval corpus", final["vector"], BLUE),
        ("MeSH evaluation corpus", final["selected_evaluation"], MID_BLUE),
    ]
    for index, (label, row, color) in enumerate(final_rows):
        x = 50 + index * 430
        svg.append(f'<rect x="{x}" y="895" width="395" height="155" rx="6" fill="#F5F8FA" stroke="{color}" stroke-width="3"/>')
        svg.append(f'<text class="label" x="{x + 18}" y="930">{escape(label)}</text>')
        svg.append(f'<text class="node-value" x="{x + 18}" y="970">{_fmt(_int(row, "study_count"))} studies</text>')
        svg.append(f'<text class="value" x="{x + 18}" y="1005">{_fmt(_int(row, "unique_publication_count"))} publications</text>')
        svg.append(f'<text class="small" x="{x + 18}" y="1033">{_fmt(_int(row, "studies_with_more_than_one_publication"))} multi-publication studies</text>')
    return _finish(svg, output_path)


def render_pipeline_stage_visualizations(
    run_summary: dict[str, Any], output_dir: Path
) -> list[Path]:
    renderers = [
        ("01_parse.svg", _stage_01),
        ("02_included_only.svg", _stage_02),
        ("03_normalize_deduplicate.svg", _stage_03),
        ("04_pdf_acquisition.svg", _stage_04),
        ("05_who_augmentation.svg", _stage_05_who),
        ("06_mesh_selection.svg", _stage_06_mesh),
        ("07_final_datasets.svg", _stage_07),
        ("pipeline_overview.svg", _pipeline_overview),
        ("data_model.svg", _data_model),
        ("03_study_deduplication_logic.svg", _study_deduplication_logic),
        ("06_mesh_selection_logic.svg", _mesh_selection_logic),
    ]
    return [
        renderer(run_summary, output_dir / filename)
        for filename, renderer in renderers
    ]
