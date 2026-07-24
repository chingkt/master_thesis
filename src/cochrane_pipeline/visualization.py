from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

from .io import write_text


SVG_WIDTH = 1800
SVG_HEIGHT = 760


def _count(summary: dict[str, Any], key: str) -> int:
    value = summary.get(key)
    if not isinstance(value, int):
        raise ValueError(f"Missing integer summary field: {key}")
    return value


def _format_count(value: int) -> str:
    return f"{value:,}"


def render_final_dataset_comparison(
    run_summary: dict[str, Any], output_path: Path
) -> Path:
    final = run_summary.get("final") or {}
    rows = [
        (
            "Vector store",
            final.get("vector") or {},
            "#EAF4FB",
        ),
        (
            "Selected evaluation",
            final.get("selected_evaluation") or {},
            "#F4F9FC",
        ),
    ]
    headers = [
        "Dataset",
        "Studies",
        "Downloaded\nPDFs",
        "WHO\npublications",
        "Total\npublications",
        "Study-publication\nlinks",
        "Studies with\n>1 publication",
    ]
    widths = [300, 190, 210, 200, 220, 280, 280]
    table_x = 40
    table_y = 190
    header_height = 96
    row_height = 92
    table_width = sum(widths)

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{SVG_WIDTH}" height="{SVG_HEIGHT}" viewBox="0 0 {SVG_WIDTH} {SVG_HEIGHT}" role="img" aria-labelledby="title description">',
        '<title id="title">Final dataset summary</title>',
        '<desc id="description">Vector and selected evaluation datasets with independent PDF coverage statistics.</desc>',
        '<rect width="1800" height="760" fill="#FFFFFF"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#1A1A1A}.title{font-size:40px;font-weight:700;fill:#0065BD}.subtitle{font-size:22px;fill:#4A4A4A}.header{font-size:19px;font-weight:700;fill:#FFFFFF}.label{font-size:21px;font-weight:700}.value{font-size:23px;font-weight:700;font-variant-numeric:tabular-nums}.legend{font-size:18px;fill:#4A4A4A}</style>',
        '<text class="title" x="40" y="62">Final Dataset Summary</text>',
        '<text class="subtitle" x="40" y="104">Final datasets; PDF access is independent coverage</text>',
        '<rect x="40" y="130" width="18" height="18" rx="2" fill="#0065BD"/>',
        '<text class="legend" x="68" y="145">Downloaded public PDFs</text>',
        f'<rect x="{table_x}" y="{table_y}" width="{table_width}" height="{header_height}" rx="6" fill="#0065BD"/>',
    ]

    x = table_x
    for header, width in zip(headers, widths, strict=True):
        lines = header.split("\n")
        line_height = 23
        first_y = table_y + (header_height - line_height * (len(lines) - 1)) / 2 + 7
        for index, line in enumerate(lines):
            svg.append(
                f'<text class="header" x="{x + width / 2:.1f}" y="{first_y + index * line_height:.1f}" text-anchor="middle">{escape(line)}</text>'
            )
        x += width

    for row_index, (dataset, summary, fill) in enumerate(rows):
        y = table_y + header_height + row_index * row_height
        svg.append(
            f'<rect x="{table_x}" y="{y}" width="{table_width}" height="{row_height}" fill="{fill}"/>'
        )
        publication_types = summary.get("publication_type_counts") or {}
        values = [
            dataset,
            _format_count(_count(summary, "study_count")),
            _format_count(_count(summary, "downloaded_pdf_publication_count")),
            _format_count(int(publication_types.get("who_trial_registration", 0))),
            _format_count(_count(summary, "unique_publication_count")),
            _format_count(_count(summary, "study_publication_link_count")),
            _format_count(_count(summary, "studies_with_more_than_one_publication")),
        ]
        x = table_x
        for column_index, (value, width) in enumerate(
            zip(values, widths, strict=True)
        ):
            text_anchor = "start" if column_index == 0 else "middle"
            text_x = x + 18 if column_index == 0 else x + width / 2
            css_class = "label" if column_index == 0 else "value"
            svg.append(
                f'<text class="{css_class}" x="{text_x:.1f}" y="{y + 56}" text-anchor="{text_anchor}">{escape(str(value))}</text>'
            )
            x += width
        svg.append(
            f'<line x1="{table_x}" y1="{y + row_height}" x2="{table_x + table_width}" y2="{y + row_height}" stroke="#C9D2D8" stroke-width="1"/>'
        )

    x = table_x
    for width in widths[:-1]:
        x += width
        svg.append(
            f'<line x1="{x}" y1="{table_y}" x2="{x}" y2="{table_y + header_height + len(rows) * row_height}" stroke="#C9D2D8" stroke-width="1"/>'
        )
    svg.append("</svg>")
    write_text(output_path, "\n".join(svg))
    return output_path


def _year_range_counts(
    summary: dict[str, Any], maximum_year: int
) -> list[tuple[str, int]]:
    keys_and_labels = [
        ("before_1980", "Before 1980"),
        ("1980_1989", "1980-1989"),
        ("1990_1999", "1990-1999"),
        ("2000_2009", "2000-2009"),
        ("2010_2019", "2010-2019"),
        (f"2020_{maximum_year}", f"2020-{maximum_year}"),
    ]
    stored = summary.get("publication_year_six_ranges")
    if isinstance(stored, dict) and all(
        isinstance(stored.get(key), int) for key, _ in keys_and_labels
    ):
        counts = [(label, int(stored[key])) for key, label in keys_and_labels]
        after_maximum = summary.get("publication_year_after_maximum_count")
        if not isinstance(after_maximum, int):
            after_maximum = 0
        unknown = summary.get("publication_year_unknown_count")
        if not isinstance(unknown, int):
            unknown = int(
                (summary.get("publication_year_distribution") or {}).get(
                    "unknown", 0
                )
            )
        return [
            *counts,
            (f"After {maximum_year}", after_maximum),
            ("Unknown", unknown),
        ]

    exact = summary.get("publication_year_distribution") or {}
    counts = {key: 0 for key, _ in keys_and_labels}
    after_maximum = 0
    unknown = int(exact.get("unknown", 0))
    for value, count in exact.items():
        if value == "unknown":
            continue
        try:
            year = int(value)
            count_value = int(count)
        except (TypeError, ValueError):
            continue
        if year < 1980:
            counts["before_1980"] += count_value
        elif year < 1990:
            counts["1980_1989"] += count_value
        elif year < 2000:
            counts["1990_1999"] += count_value
        elif year < 2010:
            counts["2000_2009"] += count_value
        elif year < 2020:
            counts["2010_2019"] += count_value
        elif year <= maximum_year:
            counts[f"2020_{maximum_year}"] += count_value
        else:
            after_maximum += count_value
    return [
        *((label, counts[key]) for key, label in keys_and_labels),
        (f"After {maximum_year}", after_maximum),
        ("Unknown", unknown),
    ]


def _append_table_headers(
    svg: list[str],
    headers: list[str],
    widths: list[int],
    *,
    x: int,
    y: int,
    height: int,
    css_class: str = "header",
) -> None:
    column_x = x
    for header, width in zip(headers, widths, strict=True):
        lines = header.split("\n")
        line_height = 22
        first_y = y + (height - line_height * (len(lines) - 1)) / 2 + 7
        for index, line in enumerate(lines):
            svg.append(
                f'<text class="{css_class}" x="{column_x + width / 2:.1f}" '
                f'y="{first_y + index * line_height:.1f}" text-anchor="middle">'
                f"{escape(line)}</text>"
            )
        column_x += width


def render_selected_evaluation_comparison(
    run_summary: dict[str, Any], output_path: Path
) -> Path:
    final = run_summary.get("final") or {}
    selected = final.get("selected_evaluation") or {}
    categories = final.get("category_statistics") or []
    methodology = run_summary.get("method") or {}
    maximum_year = int(methodology.get("maximum_publication_year") or 2026)
    if not isinstance(categories, list):
        raise ValueError("Category statistics must be arrays")
    if not categories:
        raise ValueError("Selected evaluation category statistics are missing")

    width = 1800
    height = 1200
    table_x = 60
    table_width = 1680
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="selected-title selected-description">',
        '<title id="selected-title">Selected evaluation dataset</title>',
        '<desc id="selected-description">Detailed selected MeSH evaluation statistics and independent PDF coverage.</desc>',
        f'<rect width="{width}" height="{height}" fill="#FFFFFF"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#1A1A1A}.title{font-size:40px;font-weight:700;fill:#0065BD}.subtitle{font-size:21px;fill:#4A4A4A}.section{font-size:27px;font-weight:700;fill:#0065BD}.header{font-size:18px;font-weight:700;fill:#FFFFFF}.label{font-size:20px;font-weight:700}.value{font-size:21px;font-weight:700;font-variant-numeric:tabular-nums}.small{font-size:17px;fill:#4A4A4A}.bar-label{font-size:17px;font-weight:700}.bar-value{font-size:16px;font-weight:700;font-variant-numeric:tabular-nums}</style>',
        '<text class="title" x="60" y="58">Selected Evaluation Dataset</text>',
        '<text class="subtitle" x="60" y="98">Category-selected studies retain all text-embeddable linked publications</text>',
        '<rect x="60" y="122" width="18" height="18" rx="2" fill="#0065BD"/>',
        '<text class="small" x="88" y="137">Dataset membership</text>',
        '<rect x="560" y="122" width="18" height="18" rx="2" fill="#4F8F5B"/>',
        '<text class="small" x="588" y="137">Independent full-text coverage</text>',
    ]

    overall_y = 160
    overall_header_height = 76
    overall_row_height = 68
    overall_widths = [300, 170, 190, 190, 190, 170, 220, 250]
    overall_headers = [
        "Dataset",
        "Studies",
        "Studies with\n>1 publication",
        "Multi-publication\nstudy rate",
        "Downloaded\nPDFs",
        "WHO\npublications",
        "Total\npublications",
        "Study-publication\nlinks",
    ]
    svg.append(
        f'<rect x="{table_x}" y="{overall_y}" width="{table_width}" height="{overall_header_height}" rx="6" fill="#0065BD"/>'
    )
    _append_table_headers(
        svg,
        overall_headers,
        overall_widths,
        x=table_x,
        y=overall_y,
        height=overall_header_height,
    )
    overall_rows = [("Selected evaluation", selected, "#EAF4FB")]
    for row_index, (label, summary, fill) in enumerate(overall_rows):
        y = overall_y + overall_header_height + row_index * overall_row_height
        studies = _count(summary, "study_count")
        multiple = _count(summary, "studies_with_more_than_one_publication")
        publication_types = summary.get("publication_type_counts") or {}
        values = [
            label,
            _format_count(studies),
            _format_count(multiple),
            f"{multiple / studies * 100:.1f}%" if studies else "0.0%",
            _format_count(_count(summary, "downloaded_pdf_publication_count")),
            _format_count(int(publication_types.get("who_trial_registration", 0))),
            _format_count(_count(summary, "unique_publication_count")),
            _format_count(_count(summary, "study_publication_link_count")),
        ]
        svg.append(
            f'<rect x="{table_x}" y="{y}" width="{table_width}" height="{overall_row_height}" fill="{fill}"/>'
        )
        x = table_x
        for index, (value, column_width) in enumerate(
            zip(values, overall_widths, strict=True)
        ):
            anchor = "start" if index == 0 else "middle"
            text_x = x + 18 if index == 0 else x + column_width / 2
            svg.append(
                f'<text class="value" x="{text_x:.1f}" y="{y + 43}" '
                f'text-anchor="{anchor}">{escape(str(value))}</text>'
            )
            x += column_width

    svg.append('<text class="section" x="60" y="355">Category Breakdown</text>')
    category_y = 385
    category_header_height = 78
    category_row_height = 70
    category_widths = [340, 160, 170, 190, 190, 190, 160, 280]
    category_headers = [
        "Category",
        "Studies",
        "Studies\n>1",
        "Multi-publication\nrate",
        "Publications",
        "Downloaded\nPDFs",
        "WHO",
        "Study-publication\nlinks",
    ]
    svg.append(
        f'<rect x="{table_x}" y="{category_y}" width="{table_width}" height="{category_header_height}" rx="6" fill="#0065BD"/>'
    )
    _append_table_headers(
        svg,
        category_headers,
        category_widths,
        x=table_x,
        y=category_y,
        height=category_header_height,
    )
    for row_index, row in enumerate(categories):
        studies = _count(row, "study_count")
        multiple = _count(row, "studies_with_more_than_one_publication")
        values = [
            str(row.get("category_name")),
            _format_count(studies),
            _format_count(multiple),
            f"{multiple / studies * 100:.1f}%" if studies else "0.0%",
            _format_count(_count(row, "unique_publication_count")),
            _format_count(_count(row, "downloaded_pdf_publication_count")),
            _format_count(int(row.get("who_trialsearch_publication_count") or 0)),
            _format_count(_count(row, "study_publication_link_count")),
        ]
        y = category_y + category_header_height + row_index * category_row_height
        fill = "#F5F8FA" if row_index % 2 else "#EAF4FB"
        svg.append(
            f'<rect x="{table_x}" y="{y}" width="{table_width}" height="{category_row_height}" fill="{fill}"/>'
        )
        x = table_x
        for index, (value, column_width) in enumerate(
            zip(values, category_widths, strict=True)
        ):
            anchor = "start" if index == 0 else "middle"
            text_x = x + 18 if index == 0 else x + column_width / 2
            color = ' style="fill:#2F6F3B"' if index == 5 else ""
            svg.append(
                f'<text class="value" x="{text_x:.1f}" y="{y + 44}" '
                f'text-anchor="{anchor}"{color}>{escape(str(value))}</text>'
            )
            x += column_width
    svg.append('<text class="section" x="60" y="825">Publication Years</text>')
    svg.extend(
        [
            '<rect x="650" y="807" width="16" height="16" rx="2" fill="#74B5E5"/>',
            '<text class="small" x="676" y="822">Selected publications</text>',
        ]
    )
    selected_years = _year_range_counts(selected, maximum_year)
    year_maximum = max([count for _, count in selected_years] + [1])
    bar_x = 205
    bar_width = 650
    year_start_y = 860
    year_step = 36
    for index, (label, count) in enumerate(selected_years):
        y = year_start_y + index * year_step
        selected_width = bar_width * count / year_maximum
        svg.append(
            f'<text class="bar-label" x="60" y="{y + 10}">{escape(label)}</text>'
        )
        svg.append(
            f'<rect x="{bar_x}" y="{y}" width="{selected_width:.1f}" height="20" rx="2" fill="#74B5E5"/>'
        )
        svg.append(
            f'<text class="bar-value" x="{bar_x + selected_width + 8:.1f}" y="{y + 16}">{_format_count(count)}</text>'
        )

    composition_x = 1020
    svg.append(
        f'<text class="section" x="{composition_x}" y="825">Publication Composition</text>'
    )
    downloaded = _count(selected, "downloaded_pdf_publication_count")
    who = int(
        (selected.get("publication_type_counts") or {}).get(
            "who_trial_registration", 0
        )
    )
    total = _count(selected, "unique_publication_count")
    pubmed = total - who
    if pubmed < 0 or downloaded > pubmed:
        raise ValueError(
            "Selected publication composition or PDF coverage is inconsistent"
        )
    composition_rows = [
        (
            "Selected evaluation",
            pubmed,
            who,
            total,
        ),
    ]
    composition_maximum = max([row[3] for row in composition_rows] + [1])
    composition_width = 690
    for index, (label, pubmed, who, total) in enumerate(
        composition_rows
    ):
        y = 865 + index * 105
        svg.append(
            f'<text class="label" x="{composition_x}" y="{y}">{escape(label)}</text>'
        )
        segment_x = composition_x
        for count, color in (
            (pubmed, "#74B5E5"),
            (who, "#6D7479"),
        ):
            segment_width = composition_width * count / composition_maximum
            if segment_width:
                svg.append(
                    f'<rect x="{segment_x:.1f}" y="{y + 14}" width="{segment_width:.1f}" height="30" fill="{color}"/>'
                )
            segment_x += segment_width
        svg.append(
            f'<text class="small" x="{composition_x}" y="{y + 68}">'
            f'{_format_count(pubmed)} PubMed + {_format_count(who)} WHO = '
            f'{_format_count(total)} publications</text>'
        )
        svg.append(
            f'<text class="small" x="{composition_x}" y="{y + 91}">'
            f'{_format_count(downloaded)} PubMed publications have downloaded PDFs</text>'
        )
    svg.extend(
        [
            '<rect x="1020" y="1035" width="15" height="15" rx="2" fill="#74B5E5"/>',
            '<text class="small" x="1045" y="1049">PubMed article</text>',
            '<rect x="1260" y="1035" width="15" height="15" rx="2" fill="#6D7479"/>',
            '<text class="small" x="1285" y="1049">WHO publication</text>',
            '</svg>',
        ]
    )
    write_text(output_path, "\n".join(svg))
    return output_path
