# GEPA v1: iteration-by-iteration prompt review

Run: `alessandro-hard-mix-1k-v1`. Sources: `gepa/run_log.json`, `gepa/run_log.txt`, `gepa_result.json`, and the frozen 800-case training split.

**Interpretation.** Each row compares the proposed prompt with the selected parent prompt on the *same* 32 training cases. `+1` means correct, `0` means missed existing study, and `-1` means another error. A fix is a parent score below 1 becoming 1; a regression is a parent score of 1 becoming below 1. Other transitions change severity but remain wrong. The 25 minibatches are mutually disjoint (800 distinct cases). Thus no row tests the failure cases from the immediately preceding iteration. Rejected proposals did not proceed to full validation.

**Validation warning.** The reported full-validation values after acceptance are contaminated by a GEPA cache collision: train and validation examples shared numeric cache IDs. For example, candidate 2 has only 190 of 200 corresponding validation metric records. The initial seed validation score (0.625) preceded those train cache writes. Do not treat reported candidate validation scores as verified improvement or use the saved best candidate without a fresh evaluation using split-prefixed IDs.

| Iteration | Parent → proposal | Prompt change | 32-case score | Fixed / regressed | Other wrong-case transitions | Decision; reported validation* |
|---:|---|---|---:|---:|---|---|
| 1 | C0 → P1 | Stronger repeat-search rule; require subagent corroboration and default to create_new on ambiguity. | +20 → +15 | 0 / 2 | +0→-1 (1) | Rejected; — |
| 2 | C0 → P2 | Adds mandatory inspection of retrieved publications and a final evidence check. | +19 → +20 | 1 / 0 | — | Accepted C1; 0.625* |
| 3 | C1 → P3 | Tightens candidate-by-candidate inspection; explicitly prefers a missed match to a false match. | +21 → +21 | 1 / 1 | +0→-1 (1) | Rejected; — |
| 4 | C1 → P4 | Balances caution with recall: revisit a supported target before rejecting it. | +20 → +21 | 2 / 0 | +0→-1 (1) | Accepted C2; 0.665* |
| 5 | C1 → P5 | Emphasizes deep-ranked results, zero-omission inspection and false-match prevention. | +20 → +23 | 3 / 0 | — | Accepted C3; 0.650* |
| 6 | C3 → P6 | Adds comparison of all plausible candidates and best-match verification. | +25 → +23 | 0 / 1 | — | Rejected; — |
| 7 | C1 → P7 | Adds final scans for lower-ranked candidates and cross-checks subagent claims. | +25 → +22 | 0 / 1 | +0→-1 (1) | Rejected; — |
| 8 | C2 → P8 | Adds explicit instruction to accept a logically supported match, while checking for false support. | +17 → +21 | 2 / 0 | — | Accepted C4; 0.605* |
| 9 | C3 → P9 | Combines inspection and comparison for every plausible retrieved candidate. | +22 → +21 | 2 / 2 | — | Rejected; — |
| 10 | C4 → P10 | Expands search routes by trial ID, intervention, population and deeper offsets. | +24 → +22 | 0 / 1 | — | Rejected; — |
| 11 | C1 → P11 | Adds author/method searches and says to re-search after ambiguous comparison. | +25 → +24 | 0 / 1 | — | Rejected; — |
| 12 | C2 → P12 | Adds counter-evidence check for generic-term false support and a final recall check. | +15 → +19 | 3 / 1 | -1→+0 (1) | Accepted C5; 0.615* |
| 13 | C4 → P13 | Introduces selection among multiple supported candidates, choosing the strongest specific match. | +27 → +26 | 0 / 1 | — | Rejected; — |
| 14 | C1 → P14 | Simplifies to broader/alternative search plus strict evidence and ambiguity handling. | +24 → +24 | 0 / 1 | -1→+0 (1) | Rejected; — |
| 15 | C4 → P15 | Pushes retrieval to maximum available depth/offset before creating new. | +15 → +16 | 2 / 1 | +0→-1 (1) | Accepted C6; 0.640* |
| 16 | C3 → P16 | Adds a search pivot after near misses and prioritizes avoiding false assignments. | +20 → +20 | 1 / 1 | — | Rejected; — |
| 17 | C2 → P17 | Adds explicit disqualification of candidates with conflicting metadata and a subagent sanity check. | +14 → +16 | 4 / 2 | — | Accepted C7; 0.625* |
| 18 | C1 → P18 | Demands inspection of every search result and rejects supported targets only for direct contradiction. | +26 → +26 | 2 / 1 | +0→-1 (1) | Rejected; — |
| 19 | C1 → P19 | Requires unique study-specific evidence, not thematic similarity, after multi-route search. | +22 → +23 | 1 / 1 | — | Accepted C8; 0.665* |
| 20 | C8 → P20 | Adds final review of all comparison outputs before create_new. | +22 → +23 | 1 / 0 | — | Accepted C9; 0.665* |
| 21 | C5 → P21 | Adds exact/conceptual/synonym search routes and a three-question pre-create_new audit. | +19 → +16 | 0 / 2 | — | Rejected; — |
| 22 | C4 → P22 | Adds search pivot after empty results and re-checks that subagent support is specific. | +22 → +19 | 1 / 2 | +0→-1 (1) | Rejected; — |
| 23 | C7 → P23 | Adds trial-ID/intervention/design search pivots and inspection of every disclosed candidate. | +20 → +18 | 1 / 1 | +0→-1 (1) | Rejected; — |
| 24 | C1 → P24 | Emphasizes respecting negative comparison results and never forcing a match. | +24 → +24 | 0 / 0 | — | Rejected; — |
| 25 | C1 → P25 | Adds secondary comparison after ambiguous or contradictory subagent output. | +20 → +18 | 0 / 1 | — | Rejected; — |

*The validation values are the run’s recorded values, not trustworthy out-of-sample estimates.*

## Case-level transitions

The numbers below are train row indices (0–799); each maps to one stable `query_id` in the frozen train file. A transition such as `-1→+1` is a local fix. None of these transitions proves that the same case stays fixed in later candidate prompts.

- **01, C0:** +0→-1: 231 (`query:bibliographic_report:29227`); +1→-1: 205 (`query:bibliographic_report:24490`), 432 (`query:bibliographic_report:38983`)
- **02, C0:** +0→+1: 598 (`query:bibliographic_report:9500`)
- **03, C1:** +0→-1: 391 (`query:bibliographic_report:41029`); +1→+0: 458 (`query:bibliographic_report:42218`); -1→+1: 767 (`query:bibliographic_report:42399`)
- **04, C1:** +0→+1: 13 (`query:bibliographic_report:35211`), 451 (`query:bibliographic_report:44164`); +0→-1: 299 (`query:bibliographic_report:39320`)
- **05, C1:** +0→+1: 601 (`query:bibliographic_report:5725`), 750 (`query:bibliographic_report:2399`), 768 (`query:bibliographic_report:3640`)
- **06, C3:** +1→-1: 405 (`query:bibliographic_report:29207`)
- **07, C1:** +0→-1: 622 (`query:bibliographic_report:22743`); +1→-1: 228 (`query:bibliographic_report:13340`)
- **08, C2:** -1→+1: 135 (`query:bibliographic_report:11997`), 721 (`query:bibliographic_report:38562`)
- **09, C3:** +0→+1: 141 (`query:bibliographic_report:21925`); +1→-1: 278 (`query:bibliographic_report:9705`), 480 (`query:bibliographic_report:28220`); -1→+1: 748 (`query:bibliographic_report:19366`)
- **10, C4:** +1→-1: 772 (`query:bibliographic_report:8575`)
- **11, C1:** +1→+0: 444 (`query:bibliographic_report:44795`)
- **12, C2:** +0→+1: 799 (`query:bibliographic_report:40368`); +1→-1: 478 (`query:bibliographic_report:40243`); -1→+0: 327 (`query:bibliographic_report:39189`); -1→+1: 644 (`query:bibliographic_report:19035`), 145 (`query:bibliographic_report:28322`)
- **13, C4:** +1→+0: 185 (`query:bibliographic_report:20786`)
- **14, C1:** +1→+0: 538 (`query:bibliographic_report:43262`); -1→+0: 201 (`query:bibliographic_report:37951`)
- **15, C4:** +0→+1: 569 (`query:bibliographic_report:1817`); +0→-1: 210 (`query:bibliographic_report:38499`); +1→+0: 247 (`query:bibliographic_report:44740`); -1→+1: 770 (`query:bibliographic_report:9208`)
- **16, C3:** +1→-1: 600 (`query:bibliographic_report:18894`); -1→+1: 212 (`query:bibliographic_report:37554`)
- **17, C2:** +0→+1: 8 (`query:bibliographic_report:17409`), 650 (`query:bibliographic_report:36406`); +1→-1: 342 (`query:bibliographic_report:24062`), 230 (`query:bibliographic_report:41377`); -1→+1: 276 (`query:bibliographic_report:17453`), 163 (`query:bibliographic_report:8363`)
- **18, C1:** +0→+1: 445 (`query:bibliographic_report:18519`); +0→-1: 693 (`query:bibliographic_report:41368`); +1→-1: 511 (`query:bibliographic_report:29221`); -1→+1: 666 (`query:bibliographic_report:9198`)
- **19, C1:** +1→+0: 214 (`query:bibliographic_report:36361`); -1→+1: 404 (`query:bibliographic_report:39282`)
- **20, C8:** +0→+1: 620 (`query:bibliographic_report:18417`)
- **21, C5:** +1→+0: 544 (`query:bibliographic_report:42829`); +1→-1: 782 (`query:bibliographic_report:17601`)
- **22, C4:** +0→+1: 618 (`query:bibliographic_report:35379`); +0→-1: 460 (`query:bibliographic_report:45126`); +1→+0: 133 (`query:bibliographic_report:24260`); +1→-1: 446 (`query:bibliographic_report:28672`)
- **23, C7:** +0→+1: 742 (`query:bibliographic_report:41250`); +0→-1: 217 (`query:bibliographic_report:28246`); +1→-1: 757 (`query:bibliographic_report:40568`)
- **24, C1:** no case-score changes.
- **25, C1:** +1→-1: 749 (`query:bibliographic_report:17938`)

## Conclusion

The run produced local, paired minibatch gains in nine accepted proposals, but these gains are small and sometimes swap one error for another. The proposals mainly rephrase four themes—deeper search, explicit inspection, mandatory comparison, and careful acceptance of supported matches. The existing log does not show that iteration N fixed iteration N−1 failures, because those cases were not retested. The corrupted validation cache also prevents a reliable claim that any accepted prompt improved over the seed on held-out data. Re-evaluate seed and candidate prompts on the same clean 200-case validation set, and run case-level regression tests on earlier failures before selecting a prompt.
