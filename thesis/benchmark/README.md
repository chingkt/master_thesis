# Cochrane linkage benchmark

Download [study_mapping.csv](study_mapping.csv) and [validate_mapping.py](validate_mapping.py) into the same directory. Run `python3 validate_mapping.py` there to check the file checksum, record identifiers and reference counts. The check uses only the Python standard library.

The CSV fixes study membership for the evaluated snapshot. To evaluate another system, use these groups directly. A fresh scrape can change group membership and study IDs.

## Reconstructing the evaluation

- Read all fields as strings. Each row represents one searchable record in the evaluation snapshot. The 100,892 rows group into 72,545 studies. Use the opaque study ID for grouping, the PMID for a publication and the trial page URL for a registry record. DOI is optional.
- Use the 32,403 rows with `is_query=1` individually. Hide the current record in search, candidate inspection and comparison. Leave the other queries visible. Never provide the query’s study ID or the full mapping to the matcher.
- Score the exact study ID when another row of the study remains (7,771 queries). Otherwise score a recommendation to create a record (24,632). No standalone profile qualifies. This is a snapshot task, not a reconstruction of the historical database.
- The CSV contains 93,496 PubMed IDs, 79,358 DOIs and 7,396 trial page URLs. One publication in the source export exceeded the embedding limit and was absent from the evaluated index. This also accounts for the difference between 9,374 stored PDFs and 9,373 indexed PDF source links.
- A PDF source URL records a location from the snapshot. Session and other nonessential parameters have been removed. Availability and content may change. The CSV does not recreate curated profiles or the exact search index. Retrieve records independently under the applicable access conditions.

## Building a comparable corpus

The [Cochrane parser](../../src/cochrane_pipeline/cochrane_parser.py) reads locally saved review reference pages. Supply your own HTML files in `.cache/html/` and follow the [repository setup](../../README.md). From a fresh checkout, run `python main.py run --mode live --to 01-parse` to extract review-local study groups. The [deduplication code](../../src/cochrane_pipeline/dedup.py) reconciles groups across reviews. Each study ID depends on the sorted set of source study entries in its group.

The [snapshot export script](../../scripts/export_benchmark_mapping.py) documents how the CSV was produced. It requires the archived final pipeline files, the evaluation manifest and the combined query results. These inputs are unnecessary for checking the CSV. Source HTML, article PDFs, human ratings and individual model outputs are excluded from this benchmark package.
