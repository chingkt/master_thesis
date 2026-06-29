# Cochrane Data Processing Pipeline

This diagram shows the current thesis data flow from the original Cochrane review
HTML scrape to the two final LLM-ready datasets.

```mermaid
flowchart TD
    A["Cochrane review pages"] --> B["Scraped HTML<br/>.cache/html<br/>7,630 HTML files"]

    B --> C["Structured Cochrane JSON<br/>parse_cochrane_html_batch.py<br/>cochrane_study_parser.py<br/>7,530 parsed reviews<br/>409,433 studies<br/>528,502 publication records"]

    C --> D["PMID-only Cochrane dataset<br/>extract_cochrane_pmid_dataset.py<br/>210,589 unique PMIDs<br/>265,504 PMID publication occurrences"]

    D --> E["PubMed abstract backfill<br/>fetch_pubmed_abstracts.py<br/>backfill_cochrane_pmid_abstracts.py<br/>191,875 PMIDs with abstract"]

    D --> F["PubMed MeSH enrichment<br/>fetch_all_pubmed_mesh_terms.py<br/>201,569 PMIDs with MeSH<br/>2,893,658 MeSH assignments<br/>18,300 descriptor records"]

    F --> G["Selected MeSH domains<br/>F03 Mental disorders<br/>C04 Cancer / neoplasms<br/>C14 Cardiovascular diseases<br/>C01 Infections"]

    D --> H["OpenAlex PDF metadata<br/>fetch_openalex_oa_status.py<br/>193,400 OpenAlex rows<br/>186,756 matched works<br/>51,434 PMIDs with PDF available"]

    H --> I["Public no-key PDF probe<br/>download_openalex_pdfs.py<br/>21,862 verified public PDF URLs<br/>+251 high-confidence candidates<br/>+46 medium-confidence candidates"]

    E --> J["Selected-category PDF subset<br/>analyze_selected_pdf_available_dataset.py<br/>22,511 selected-category PDF-available PMIDs<br/>21,394 with abstracts"]
    G --> J
    H --> J
    I --> J

    J --> K["Final Dataset 1<br/>LLM evaluation input<br/>selected_pdf_available_category_year_included_studies_dataset.json<br/>11,243 records<br/>13,366 included-study occurrences<br/>220 category-year strata"]

    E --> L["Final Dataset 2<br/>Vector DB backbone<br/>pdf_available_included_studies_dataset.json<br/>25,214 records<br/>29,815 included-study occurrences<br/>all categories"]
    H --> L
    I --> L

    classDef source fill:#eff6ff,stroke:#2563eb,color:#111827;
    classDef enrich fill:#fefce8,stroke:#ca8a04,color:#111827;
    classDef final fill:#ecfdf5,stroke:#059669,color:#111827;
    classDef filter fill:#f5f3ff,stroke:#7c3aed,color:#111827;

    class A,B,C,D source;
    class E,F,H,I enrich;
    class G,J filter;
    class K,L final;
```

## Funnel Counts

| Stage | Records / PMIDs | Notes |
|---|---:|---|
| Cochrane publication records | 528,502 | Extracted from parsed review HTML |
| PMID publication occurrences | 265,504 | Cochrane publication occurrences with a PMID |
| Unique PMIDs | 210,589 | PMID-level deduplication |
| PMIDs with PubMed abstract | 191,875 | Abstract backfilled from PubMed |
| PMIDs with MeSH terms | 201,569 | PubMed EFetch MeSH headings |
| OpenAlex matched works | 186,756 | Matched from PMID to OpenAlex work |
| OpenAlex PDF-available PMIDs | 51,434 | Any OpenAlex PDF URL/content signal |
| Verified public no-key PDF PMIDs | 21,862 | Probe verified PDF signature without storing PDFs |
| Selected-category PDF-available PMIDs | 22,511 | F03, C04, C14, C01 |
| Selected-category included-study LLM dataset | 11,243 | Final Dataset 1 |
| All-category included-study PDF dataset | 25,214 | Final Dataset 2 |

## Final Dataset Roles

| Dataset | Path | Role |
|---|---|---|
| Selected-category LLM evaluation dataset | `.cache/cochrane_llm_dataset/selected_pdf_available_category_year_included_studies_dataset.json` | Controlled thesis evaluation input, stratified by selected medical category and publication year |
| All-category vector DB dataset | `.cache/cochrane_llm_dataset/pdf_available_included_studies_dataset.json` | Broader retrieval corpus/backbone for the vector database |

