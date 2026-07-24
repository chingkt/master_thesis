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


def _stage_01(summary: dict[str, Any], output_path: Path) -> Path:
    parsed = summary["stages"]["parsed"]
    studies = _int(parsed, "study_entity_count")
    publications = _int(parsed, "publication_record_count")
    zero = _int(parsed, "studies_with_zero_publications")
    one = _int(parsed, "studies_with_one_publication")
    multiple = _int(parsed, "studies_with_more_than_one_publication")
    svg = _svg_start(
        "Stage 01",
        "Parse Cochrane Review HTML",
        "One deterministic review JSON per source HTML; no filtering is applied yet",
    )
    _kpis(
        svg,
        [
            ("Cochrane reviews", _fmt(_int(parsed, "review_count"))),
            ("Raw study entities", _fmt(studies)),
            ("Raw publication records", _fmt(publications)),
            ("Publications per study entity", f"{publications / studies:.2f}"),
        ],
    )
    svg.append('<text class="section" x="50" y="315">Raw Study Multiplicity</text>')
    _bar(svg, label="No publication", value=zero, maximum=studies, x=50, y=350, width=850, color=GRAY)
    _bar(svg, label="One publication", value=one, maximum=studies, x=50, y=405, width=850, color=MID_BLUE)
    _bar(svg, label=">1 publications", value=multiple, maximum=studies, x=50, y=460, width=850, color=GREEN)
    svg.append('<text class="section" x="50" y="565">Parser Boundary</text>')
    _flow_node(svg, x=50, y=600, width=310, title="Review HTML", value=_fmt(_int(parsed, "review_count")))
    _arrow(svg, 360, 646, 415, 646)
    _flow_node(svg, x=415, y=600, width=330, title="Review JSON files", value=_fmt(_int(parsed, "review_count")))
    _arrow(svg, 745, 646, 800, 646)
    _flow_node(svg, x=800, y=600, width=330, title="Study entities", value=_fmt(studies))
    _arrow(svg, 1130, 646, 1185, 646)
    _flow_node(svg, x=1185, y=600, width=365, title="Publication records", value=_fmt(publications))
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
    _kpis(
        svg,
        [
            ("Included study entities", _fmt(included_studies)),
            ("Study retention", _pct(included_studies, total_studies)),
            ("Included publication records", _fmt(included_publications)),
            ("Publication retention", _pct(included_publications, total_publications)),
        ],
    )
    svg.append('<text class="section" x="50" y="315">Included Versus Excluded</text>')
    _bar(svg, label="Included studies", value=included_studies, maximum=total_studies, x=50, y=350, width=900, color=BLUE)
    _bar(svg, label="Excluded studies", value=excluded_studies, maximum=total_studies, x=50, y=405, width=900, color=GRAY)
    _bar(svg, label="Included publications", value=included_publications, maximum=total_publications, x=50, y=480, width=900, color=BLUE)
    _bar(svg, label="Excluded publications", value=excluded_publications, maximum=total_publications, x=50, y=535, width=900, color=GRAY)
    one = _int(included, "included_studies_with_one_publication")
    multiple = _int(included, "included_studies_with_more_than_one_publication")
    zero = included_studies - one - multiple
    svg.append('<text class="section" x="50" y="640">Included Study Multiplicity</text>')
    for index, (label, value, color) in enumerate(
        (("0 publications", zero, GRAY), ("1 publication", one, MID_BLUE), (">1 publications", multiple, GREEN))
    ):
        x = 50 + index * 500
        svg.append(f'<rect x="{x}" y="675" width="460" height="85" rx="5" fill="{LIGHT_GRAY}"/>')
        svg.append(f'<rect x="{x}" y="675" width="12" height="85" fill="{color}"/>')
        svg.append(f'<text class="value" x="{x + 30}" y="710">{_fmt(value)} ({_pct(value, included_studies)})</text>')
        svg.append(f'<text class="small" x="{x + 30}" y="740">{escape(label)}</text>')
    return _finish(svg, output_path)


def _stage_03(summary: dict[str, Any], output_path: Path) -> Path:
    normalized = summary["stages"]["normalized"]
    svg = _svg_start(
        "Stage 03",
        "Normalize PMIDs and Deduplicate",
        "Publication occurrences deduplicate by PMID; duplicate source study entities merge across reviews",
    )
    _kpis(
        svg,
        [
            ("Valid PMID occurrences", _fmt(_int(normalized, "source_publication_records_with_valid_pmid"))),
            ("Unique PMID publications", _fmt(_int(normalized, "unique_pmid_publication_count"))),
            ("Deduplicated studies", _fmt(_int(normalized, "study_cluster_count"))),
            ("Study-publication links", _fmt(_int(normalized, "study_publication_link_count"))),
            ("Studies with >1 publication", _fmt(_int(normalized, "studies_with_more_than_one_publication"))),
        ],
    )
    svg.append('<text class="section" x="50" y="315">Publication Track</text>')
    publication_nodes = [
        ("Included publication occurrences", _int(normalized, "source_publication_records_seen")),
        ("Valid PMID occurrences", _int(normalized, "source_publication_records_with_valid_pmid")),
        ("Unique PMID publications", _int(normalized, "unique_pmid_publication_count")),
    ]
    for index, (label, value) in enumerate(publication_nodes):
        x = 50 + index * 365
        _flow_node(svg, x=x, y=345, width=310, title=label, value=_fmt(value))
        if index < len(publication_nodes) - 1:
            _arrow(svg, x + 310, 391, x + 365, 391)
    svg.append('<text class="section" x="50" y="490">Cross-Review Study Deduplication</text>')
    study_nodes = [
        ("Included source study entities", _int(normalized, "included_study_entities_seen")),
        ("Source entities with PMID links", _int(normalized, "study_entity_count")),
        ("Deduplicated studies", _int(normalized, "study_cluster_count")),
    ]
    for index, (label, value) in enumerate(study_nodes):
        x = 50 + index * 365
        _flow_node(svg, x=x, y=520, width=310, title=label, value=_fmt(value), fill=LIGHT_GREEN if index == 2 else LIGHT_BLUE)
        if index < len(study_nodes) - 1:
            _arrow(svg, x + 310, 566, x + 365, 566)
    svg.append('<text class="section" x="1160" y="315">Study Deduplication Audit</text>')
    audit_items = [
        ("Duplicate PMID occurrences", _int(normalized, "duplicate_pmid_occurrence_count")),
        ("Source study entities merged", _int(normalized, "duplicate_study_entities_removed")),
        ("Accepted duplicate-entity pairs", _int(normalized, "accepted_edge_count")),
        ("Same-review candidate pairs not merged", _int(normalized, "skipped_same_review_pair_count")),
        ("Group joins blocked: incomplete evidence", _int(normalized, "blocked_transitive_component_merge_count")),
        ("Studies represented by >1 source entity", _int(normalized, "multi_entity_cluster_count")),
    ]
    for index, (label, value) in enumerate(audit_items):
        y = 350 + index * 48
        svg.append(f'<text class="small" x="1160" y="{y}">{escape(label)}</text>')
        svg.append(f'<text class="value" x="1515" y="{y}" text-anchor="end">{_fmt(value)}</text>')
    svg.append('<text class="section" x="50" y="680">Trial Registration Extraction</text>')
    svg.append(f'<text class="value" x="50" y="725">{_fmt(_int(normalized, "trial_registration_id_evidence_count"))}</text>')
    svg.append('<text class="small" x="50" y="750">accepted study-registration ID associations</text>')
    svg.append(f'<text class="value" x="500" y="725">{_fmt(_int(normalized, "trial_registration_trace_hint_count"))}</text>')
    svg.append('<text class="small" x="500" y="750">registration-related text traces without an accepted ID</text>')
    return _finish(svg, output_path)


def _stage_04(summary: dict[str, Any], output_path: Path) -> Path:
    available = summary["stages"]["pdf_available"]
    downloaded = summary["stages"]["pdf_downloaded"]
    normalized_count = _int(available, "source_normalized_publication_count")
    embeddable_count = _int(available, "embeddable_publication_count")
    abstract_count = _int(available, "abstract_nonempty_publication_count")
    candidate_count = _int(available, "computed_openalex_pdf_available_publication_count")
    target_count = _int(downloaded, "endpoint_verified_target_publication_count")
    downloaded_count = _int(downloaded, "downloaded_verified_publication_count")
    failed_count = _int(downloaded, "unavailable_publication_count")
    svg = _svg_start(
        "Stage 04",
        "Enrich Metadata and Audit PDF Coverage",
        "Text determines dataset eligibility; PDF qualification is tracked independently from membership",
    )
    _kpis(
        svg,
        [
            ("PubMed + OpenAlex metadata", _fmt(normalized_count)),
            ("Text-embeddable", _fmt(embeddable_count)),
            ("Abstract available", _fmt(abstract_count)),
            ("Downloaded verified PDFs", _fmt(downloaded_count)),
            ("PDF coverage", _pct(downloaded_count, embeddable_count)),
        ],
    )
    svg.append('<text class="section" x="50" y="315">PDF Qualification and Download Funnel</text>')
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
            y=345,
            width=315,
            title=label,
            value=_fmt(value),
            fill=LIGHT_GREEN if index == 3 else LIGHT_BLUE,
        )
        if index < len(funnel) - 1:
            _arrow(svg, x + 315, 391, x + 370, 391)
    gate_labels = [
        ("route signal", 393),
        ("public URL + PDF signature", 763),
        ("full-file validation", 1133),
    ]
    for label, x in gate_labels:
        svg.append(
            f'<text class="small" x="{x}" y="455" text-anchor="middle">'
            f"{escape(label)}</text>"
        )
    svg.append('<text class="section" x="50" y="500">Successful Retrieval Routes</text>')
    transports = downloaded.get("downloaded_by_transport_type") or {}
    sources = downloaded.get("downloaded_by_source_type") or {}
    route_rows = [
        ("Standard HTTP", int(transports.get("standard", 0)), BLUE),
        ("Open-ended range", int(transports.get("open_ended_range", 0)), GREEN),
        ("Recovered local PDFs", int(transports.get("recovered_existing", 0)), MID_BLUE),
        ("Browser recovery", int(sources.get("browser_recovered_public_url", 0)), GRAY),
    ]
    maximum_route = max(value for _, value, _ in route_rows)
    for index, (label, value, color) in enumerate(route_rows):
        _bar(svg, label=label, value=value, maximum=maximum_route, x=50, y=535 + index * 48, width=650, color=color)
    svg.append('<text class="section" x="1040" y="500">Stored Corpus</text>')
    size = downloaded.get("file_size_bytes") or {}
    stored_gib = _int(downloaded, "total_stored_bytes") / (1024**3)
    corpus_items = [
        ("Stored size", f"{stored_gib:.2f} GiB"),
        ("Median PDF", f"{int(size.get('median', 0)) / 1024:.0f} KiB"),
        ("95th percentile", f"{int(size.get('p95', 0)) / 1024 / 1024:.2f} MiB"),
        ("Duplicate PDF hash groups", _fmt(_int(downloaded, "duplicate_sha256_count"))),
        ("Unavailable targets", _fmt(failed_count)),
    ]
    for index, (label, value) in enumerate(corpus_items):
        y = 540 + index * 52
        svg.append(f'<text class="small" x="1040" y="{y}">{escape(label)}</text>')
        svg.append(f'<text class="value" x="1500" y="{y}" text-anchor="end">{escape(value)}</text>')
    return _finish(svg, output_path)


def _stage_06_mesh(summary: dict[str, Any], output_path: Path) -> Path:
    selected_stage = summary["stages"]["selected"]
    vector = selected_stage["scopes"]["vector"]
    selected = selected_stage["scopes"]["selected"]
    method = selected_stage["selection_method"]
    svg = _svg_start(
        "Stage 06",
        "Select MeSH Categories",
        "Select a multi-label evaluation scope from WHO-finalized study clusters",
    )
    _kpis(
        svg,
        [
            ("Vector studies", _fmt(_int(vector, "study_count"))),
            ("Vector publications", _fmt(_int(vector, "unique_publication_count"))),
            ("Selected studies", _fmt(_int(selected, "study_count"))),
            ("Selected publications", _fmt(_int(selected, "unique_publication_count"))),
            ("Selected study retention", _pct(_int(selected, "study_count"), _int(vector, "study_count"))),
        ],
    )
    svg.append(
        '<text class="section" x="50" y="315">'
        "Selected Studies by Category</text>"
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
        "Selected PubMed Publication Years</text>"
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
    candidate_ids = _int(who, "candidate_trial_registration_id_count")
    accepted = _int(who, "who_publication_count")
    locally_available = int(
        who.get("locally_available_html_count", accepted)
    )
    rejected = int(who.get("rejected_html_page_count", 0))
    remaining = (
        _int(who, "remaining_candidate_count")
        if in_progress
        else candidate_ids - accepted
    )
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
            else "Reuse cached HTML and retain only structurally populated TrialSearch records as publications"
        ),
    )
    _kpis(
        svg,
        [
            (
                "Vector studies before WHO",
                _fmt(_int(who.get("vector_scope_before_who") or {}, "study_count")),
            ),
            ("Unique registration IDs", _fmt(candidate_ids)),
            ("Useful WHO publications", _fmt(accepted)),
            (
                "Final vector studies",
                _fmt(_int(who.get("vector_scope_after_who") or {}, "study_count")),
            ),
            (
                "Remaining candidate IDs"
                if in_progress
                else "Merged duplicate studies",
                _fmt(
                    remaining
                    if in_progress
                    else _int(who, "study_reduction_from_verified_registration_ids")
                ),
            ),
        ],
    )
    svg.append('<text class="section" x="50" y="315">Local HTML Content Filtering</text>')
    lookup_nodes = [
        ("Candidate IDs", candidate_ids),
        ("Locally available HTML", locally_available),
        ("Useful trial records", accepted),
        ("Rejected empty/invalid", rejected),
    ]
    for index, (label, value) in enumerate(lookup_nodes):
        x = 50 + index * 370
        fill = (
            LIGHT_GREEN
            if index == 2
            else LIGHT_GRAY
            if index == 3
            else LIGHT_BLUE
        )
        _flow_node(
            svg,
            x=x,
            y=345,
            width=315,
            title=label,
            value=_fmt(value),
            fill=fill,
        )
        if index < 2:
            _arrow(svg, x + 315, 391, x + 370, 391)
    svg.append(
        '<text class="section" x="50" y="500">'
        "Accepted WHO Publications by Registry</text>"
    )
    registry_display_names = {
        "Clinical Trials Registry India": "CTRI",
    }
    registry_rows = sorted(
        (
            (registry_display_names.get(str(name), str(name)), int(value))
            for name, value in (who.get("registry_counts") or {}).items()
        ),
        key=lambda row: (-row[1], row[0]),
    )[:7]
    registry_maximum = max([value for _, value in registry_rows] + [1])
    for index, (label, value) in enumerate(registry_rows):
        _bar(
            svg,
            label=label,
            value=value,
            maximum=registry_maximum,
            x=50,
            y=535 + index * 39,
            width=1050,
            color=BLUE,
        )
    return _finish(svg, output_path)


def _stage_07(summary: dict[str, Any], output_path: Path) -> Path:
    final = summary["final"]
    selected = final["selected_evaluation"]
    categories = final.get("category_statistics") or []
    rows = [
        ("Vector store", final["vector"], LIGHT_BLUE),
        ("Selected evaluation", final["selected_evaluation"], "#F5F8FA"),
    ]
    svg = _svg_start(
        "Stage 07",
        "Final Datasets and Selected Evaluation",
        "Vector and selected datasets include WHO publications; downloaded PDFs are independent coverage",
        height=1250,
    )
    headers = [
        "Dataset",
        "Studies",
        "Publications",
        "WHO",
        "Links",
        "Studies >1",
        "Multi-publication rate",
        "Downloaded PDFs",
    ]
    widths = [260, 150, 170, 130, 170, 170, 180, 270]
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
            _fmt(_int(row, "unique_publication_count")),
            _fmt(int(publication_types.get("who_trial_registration", 0))),
            _fmt(_int(row, "study_publication_link_count")),
            _fmt(multiple),
            _pct(multiple, studies),
            _fmt(_int(row, "downloaded_pdf_publication_count")),
        ]
        svg.append(f'<rect x="{x0}" y="{y}" width="1500" height="{row_height}" fill="{fill}"/>')
        x = x0
        for column, (value, width) in enumerate(zip(values, widths, strict=True)):
            anchor = "start" if column == 0 else "middle"
            text_x = x + 16 if column == 0 else x + width / 2
            svg.append(f'<text class="value" x="{text_x:.1f}" y="{y + 43}" text-anchor="{anchor}">{escape(value)}</text>')
            x += width

    svg.append('<text class="section" x="50" y="385">Selected Evaluation by MeSH Category</text>')
    category_headers = [
        "Category",
        "Studies",
        "Studies >1",
        "Rate",
        "Publications",
        "WHO",
        "Links",
        "Downloaded PDFs",
    ]
    category_widths = [300, 160, 170, 180, 180, 140, 190, 180]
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
        values = [
            str(row.get("category_name") or row.get("category_id") or ""),
            _fmt(studies),
            _fmt(multiple),
            _pct(multiple, studies),
            _fmt(_int(row, "unique_publication_count")),
            _fmt(int(row.get("who_trialsearch_publication_count") or 0)),
            _fmt(_int(row, "study_publication_link_count")),
            _fmt(_int(row, "downloaded_pdf_publication_count")),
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

    svg.append('<text class="section" x="50" y="785">Selected PubMed Publication Years</text>')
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

    composition_x = 860
    svg.append(
        f'<text class="section" x="{composition_x}" y="785">Selected Publication Composition</text>'
    )
    publication_types = selected.get("publication_type_counts") or {}
    pubmed_count = int(publication_types.get("pubmed_article", 0))
    who_count = int(publication_types.get("who_trial_registration", 0))
    total_count = _int(selected, "unique_publication_count")
    composition_width = 640
    pubmed_width = composition_width * pubmed_count / total_count if total_count else 0
    who_width = composition_width * who_count / total_count if total_count else 0
    svg.append(
        f'<rect x="{composition_x}" y="830" width="{pubmed_width:.1f}" height="38" fill="{MID_BLUE}"/>'
    )
    svg.append(
        f'<rect x="{composition_x + pubmed_width:.1f}" y="830" width="{who_width:.1f}" height="38" fill="{GRAY}"/>'
    )
    svg.append(
        f'<text class="value" x="{composition_x}" y="905">'
        f'{_fmt(pubmed_count)} PubMed + {_fmt(who_count)} WHO = {_fmt(total_count)} publications</text>'
    )
    svg.append(
        f'<text class="section" x="{composition_x}" y="975">Downloaded PDF Coverage</text>'
    )
    downloaded = _int(selected, "downloaded_pdf_publication_count")
    downloaded_width = (
        composition_width * downloaded / pubmed_count if pubmed_count else 0
    )
    svg.append(
        f'<rect x="{composition_x}" y="1000" width="{composition_width}" height="32" rx="3" fill="{LIGHT_GRAY}"/>'
    )
    svg.append(
        f'<rect x="{composition_x}" y="1000" width="{downloaded_width:.1f}" height="32" rx="3" fill="{GREEN}"/>'
    )
    svg.append(
        f'<text class="value" x="{composition_x}" y="1068">'
        f'{_fmt(downloaded)} of {_fmt(pubmed_count)} PubMed publications ({_pct(downloaded, pubmed_count)})</text>'
    )
    one = _int(selected, "studies_with_one_publication")
    multiple = _int(selected, "studies_with_more_than_one_publication")
    study_total = _int(selected, "study_count")
    svg.append(
        f'<text class="section" x="{composition_x}" y="1135">Selected Study Multiplicity</text>'
    )
    svg.append(
        f'<text class="value" x="{composition_x}" y="1175">'
        f'{_fmt(one)} with 1 publication   |   {_fmt(multiple)} with >1 ({_pct(multiple, study_total)})</text>'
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
        ("05 WHO", "augment and finalize studies"),
        ("06 MeSH", "selected categories"),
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
        ("Raw entities", _int(parsed, "study_entity_count")),
        ("Included entities", _int(included, "study_entity_count")),
        ("Deduplicated studies", _int(normalized, "study_cluster_count")),
        ("Vector studies after WHO", _int(vector, "study_count")),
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
        title="Selected studies",
        value=_fmt(_int(selected, "study_count")),
        fill="#F5F8FA",
    )
    svg.append('<text class="section" x="50" y="560">Publication Track</text>')
    publication_track = [
        ("Raw records", _int(parsed, "publication_record_count")),
        ("Included records", _int(included, "publication_record_count")),
        ("Unique PMIDs", _int(normalized, "unique_pmid_publication_count")),
        ("Vector publications after WHO", _int(vector, "unique_publication_count")),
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
    svg.append(f'<text class="value" x="50" y="775">{_fmt(_int(who, "who_publication_count"))} validated WHO publications</text>')
    svg.append('<text class="small" x="50" y="805">Linked to text-eligible vector studies; selected studies inherit linked WHO publications</text>')
    svg.append('<text class="section" x="50" y="865">Final Dataset Views</text>')
    final_rows = [
        ("Final vector store", final["vector"], BLUE),
        ("Final selected evaluation", final["selected_evaluation"], MID_BLUE),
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
    ]
    return [
        renderer(run_summary, output_dir / filename)
        for filename, renderer in renderers
    ]
