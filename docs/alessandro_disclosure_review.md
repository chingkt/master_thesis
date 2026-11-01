# Review of the 40 Alessandro disclosure-inconsistency cases

This is a provenance and retrieval-route review of the 40 cases originally classified as `target_disclosure_inconsistency` in the 2,000-study seed sweep. It checks what search results the agent actually received against the independent retrieval audit. It does not validate the Alessandro reference links; those remain for domain adjudication.

## Finding

- None of the 40 expected studies appeared in an agent-visible search result.
- In 39 cases, the audit ranked the target within reach on a route the agent never called. Most agents called lexical search at depth five, while the low audit rank came from semantic or aspect search.
- In one case (`bibliographic_report:27834`), all searched routes stopped before the target: lexical rank 12 versus depth 5; dense rank 58 versus depth 15.
- The original diagnostic compared the best rank across all routes with the maximum depth on any route. Those numbers are not comparable. The corrected classifier uses each route’s own rank and depth.
- Exact decision accuracy is unaffected; only the automatic failure-cause labels change.

I also scanned the query and companion titles and available abstracts for all 40 pairs. Most have a plausible shared trial topic or a protocol-to-results relationship, but this metadata-only check cannot certify study identity. Three deserve particular reference-link review:

- `bibliographic_report:17409` versus `14973`: both involve pyrimethamine, but the available descriptions give different sample sizes (60 versus 40) and different treatment details. Confirm whether these are the same randomized study.
- `bibliographic_report:27834` versus the MECCA/DIALOG study group: the PANSS methods paper says it analyzed 507 DIALOG participants. Confirm that its participant data came from the same underlying trial represented by the MECCA records.
- `bibliographic_report:14460` versus `17214`: both concern sibutramine and schizophrenia, but the earlier report has no abstract in this dataset. Confirm the shared trial from the source before using this pair as an optimization example.

| Query report | Audit best rank | Agent searches (depth) | Target rank on searched routes | Best uncalled route (target rank) | Revised cause |
|---|---:|---|---|---|---|
| bibliographic_report:12591 | 2 | lexical 5 | lexical 7 | aspect_condition 2 | relevant route not called |
| bibliographic_report:14460 | 2 | lexical 5 | none | dense 2 | relevant route not called |
| bibliographic_report:15390 | 1 | lexical 5 | lexical 6 | aspect_condition 1 | relevant route not called |
| bibliographic_report:17409 | 4 | aspect_intervention 5, lexical 5 | lexical 19 | dense 4 | relevant route not called |
| bibliographic_report:18417 | 3 | lexical 5 | lexical 6 | aspect_intervention 3 | relevant route not called |
| bibliographic_report:18868 | 5 | aspect_participants 5, lexical 5 | aspect_participants 24, lexical 15 | dense 5 | relevant route not called |
| bibliographic_report:22743 | 5 | aspect_participants 5, dense 5, lexical 5 | aspect_participants 8, dense 7, lexical 15 | aspect_intervention 5 | relevant route not called |
| bibliographic_report:24486 | 4 | lexical 5 | lexical 30 | aspect_intervention 4 | relevant route not called |
| bibliographic_report:24888 | 3 | lexical 5 | none | aspect_outcome 3 | relevant route not called |
| bibliographic_report:24978 | 1 | lexical 5 | lexical 33 | dense 1 | relevant route not called |
| bibliographic_report:27834 | 12 | aspect_participants 5, dense 15, lexical 5 | aspect_participants 80, dense 58, lexical 12 | none within tool limit | insufficient search depth |
| bibliographic_report:29162 | 4 | aspect_intervention 5, lexical 5 | aspect_intervention 9 | dense 4 | relevant route not called |
| bibliographic_report:29810 | 4 | lexical 5 | lexical 98 | dense 4 | relevant route not called |
| bibliographic_report:31933 | 1 | lexical 5 | lexical 56 | aspect_condition 1 | relevant route not called |
| bibliographic_report:33043 | 1 | lexical 5 | lexical 6 | aspect_condition 1 | relevant route not called |
| bibliographic_report:33527 | 1 | lexical 5 | lexical 7 | aspect_participants 1 | relevant route not called |
| bibliographic_report:34122 | 1 | lexical 5 | lexical 17 | aspect_condition 1 | relevant route not called |
| bibliographic_report:35211 | 2 | lexical 5 | none | dense 2 | relevant route not called |
| bibliographic_report:35379 | 4 | lexical 5 | none | aspect_intervention 4 | relevant route not called |
| bibliographic_report:3598 | 1 | lexical 5 | none | dense 1 | relevant route not called |
| bibliographic_report:36361 | 1 | lexical 5 | none | aspect_condition 1 | relevant route not called |
| bibliographic_report:36406 | 2 | lexical 5 | lexical 11 | aspect_condition 2 | relevant route not called |
| bibliographic_report:38433 | 1 | lexical 5 | none | dense 1 | relevant route not called |
| bibliographic_report:38645 | 2 | lexical 5 | none | aspect_condition 2 | relevant route not called |
| bibliographic_report:38983 | 4 | lexical 5 | none | aspect_condition 4 | relevant route not called |
| bibliographic_report:39393 | 1 | lexical 5 | lexical 13 | aspect_condition 1 | relevant route not called |
| bibliographic_report:40368 | 2 | lexical 5 | none | aspect_condition 2 | relevant route not called |
| bibliographic_report:40371 | 1 | lexical 5 | lexical 99 | aspect_condition 1 | relevant route not called |
| bibliographic_report:40375 | 5 | lexical 5 | none | aspect_intervention 5 | relevant route not called |
| bibliographic_report:40929 | 2 | lexical 5 | none | aspect_intervention 2 | relevant route not called |
| bibliographic_report:41002 | 4 | lexical 5 | none | aspect_intervention 4 | relevant route not called |
| bibliographic_report:41075 | 4 | lexical 5 | lexical 12 | aspect_participants 4 | relevant route not called |
| bibliographic_report:41186 | 4 | lexical 5 | none | aspect_condition 4 | relevant route not called |
| bibliographic_report:41250 | 2 | lexical 5 | lexical 7 | aspect_intervention 2 | relevant route not called |
| bibliographic_report:41389 | 4 | lexical 5 | none | aspect_condition 4 | relevant route not called |
| bibliographic_report:42352 | 2 | lexical 5 | lexical 19 | aspect_condition 2 | relevant route not called |
| bibliographic_report:44227 | 3 | lexical 5 | lexical 16 | dense 3 | relevant route not called |
| bibliographic_report:44795 | 1 | lexical 5 | none | dense 1 | relevant route not called |
| bibliographic_report:7591 | 3 | lexical 5 | lexical 7 | aspect_outcome 3 | relevant route not called |
| bibliographic_report:8238 | 5 | lexical 5 | lexical 12 | dense 5 | relevant route not called |

## Interpretation

The independent audit demonstrates that retrieval *could* find these companion studies. It does not imply the agent saw them. Prompt or search-policy work should encourage complementary route use when the first route is inconclusive. Whether each source study association is clinically valid is a separate manual-review question.
