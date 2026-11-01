# Reserved 76-study comparison benchmark

Prepared offline on 16 October 2026. **No new evaluation, analyst, reflection or embedding calls were made.** Structural preparation is complete; clinical review and seed-versus-C1 scoring remain pending.

## Prepared artifacts

Active benchmark: [alessandro-reserved76-historical-v2](../.cache/study_matcher/comparison_optimization/benchmarks/alessandro-reserved76-historical-v2/manifest.json).

| Item | Count |
|---|---:|
| Reserved source studies | 76 |
| Structurally eligible primary packets | 76 |
| Excluded primary packets | 0 |
| Reference candidate present | 13 |
| No-match source label | 63 |
| All saved historical comparison calls | 99 |
| Primary packets with automated review flags | 15 |
| Queries without an abstract | 10 |
| Packets with high title similarity to a nonreference candidate | 5 |

One packet also has a candidate with no abstract; flags overlap. These signals do not establish incorrect labels. In particular, title similarity is a reason to inspect the evidence, not an automatic correction.

The exclusion audit verified that **all 76 reserved study IDs and 94 associated publication IDs have zero overlap with the 1,000-case optimization packets**, as either queries or candidate evidence. This audits the standalone comparison dataset, not every artifact ever inspected during earlier project development.

Useful outputs:

- [Review index](../.cache/study_matcher/comparison_optimization/benchmarks/alessandro-reserved76-historical-v2/review.md): one row per study, flags and links to full packets.
- [Primary benchmark](../.cache/study_matcher/comparison_optimization/benchmarks/alessandro-reserved76-historical-v2/benchmark.jsonl): 76 final-call packets.
- [All calls](../.cache/study_matcher/comparison_optimization/benchmarks/alessandro-reserved76-historical-v2/all_calls.jsonl): 99 packets for secondary analyses.
- [Historical archive](../.cache/study_matcher/comparison_optimization/benchmarks/alessandro-reserved76-historical-v2/historical_archive.jsonl): original unaliased inputs, related events/outputs, historical final decisions and automatic diagnoses.
- [Review template](../.cache/study_matcher/comparison_optimization/benchmarks/alessandro-reserved76-historical-v2/review_template.jsonl): all 76 reviews initially `unreviewed`; copy this to a separate adjudication file before editing, preserving the hashed template.
- [Manifest](../.cache/study_matcher/comparison_optimization/benchmarks/alessandro-reserved76-historical-v2/manifest.json): source hashes, packet/file hashes, selection contract, counts and limitations.

The preliminary `historical-v1` preparation is preserved. Use **v2**, which additionally records the complete 94-publication exclusion audit.

## How the packets were constructed

The reserved identities come from `withheld_cases.json` in the existing comparison development dataset. That file identifies the original 2,000-study sweep cases automatically categorized as `comparison_failure`. The preparation verifies its saved source hashes and reads the actual sweep `traces.jsonl`.

Every reserved study has at least one `comparison_started` event: **54 studies have one call, 21 have two, and one has three**. For the primary benchmark we select the **last recorded comparison call per study**, by event order. This rule is fixed before evaluating seed or C1 and does not depend on which historical output was right. We retain all calls for secondary inspection without counting repeat calls as independent studies.

Each primary input contains the historical incoming publication and the candidate evidence actually supplied on that call. We preserve candidate order, source metadata, available abstracts and any targeted full-text evidence. We do not refresh the metadata, add a missing reference, select new distractors or rerun retrieval. Candidate counts therefore differ from the five-candidate training packets:

| Supplied candidates | Studies |
|---|---:|
| 1 | 53 |
| 2 | 15 |
| 3 | 4 |
| 5 | 4 |

The only input-format adaptations are:

1. Replace actual study/publication identifiers with packet-local `S1…` / `P1…` aliases, including occurrences in prose and full-text dictionary keys. Alias mappings remain outside model input.
2. Add the standard neutral `identity_question` used by the current comparison task. All 99 older inputs lack that field; no historical manager rationale or answer is inserted in its place.

The original inputs remain intact in the archive. Full abstracts are not shortened during preparation. Runtime context handling during a future evaluation must be recorded separately.

## Structural eligibility versus clinical review

All 76 final packets pass these automated checks:

- One unique reserved source study and query per primary packet.
- One to five distinct candidates, each with publication evidence.
- The incoming publication is excluded from candidate publication lists.
- Every target-present packet contains its source reference candidate.
- The historical final input has no recorded model-input compaction.
- Input and file hashes are consistent.

These checks establish that packets can be scored against their **original source membership labels**. They do not establish that those labels are clinically justified by the visible evidence. The automatic historical `comparison_failure` category is also not an independently adjudicated causal diagnosis.

Review the 15 flagged studies first using the review index, then the remaining cases. Record whether visible evidence supports the source label, whether the evidence is insufficient, or whether the label is disputed. Preserve the original reference and record any proposed correction separately. Do not remove difficult cases or change labels after seeing seed/C1 results. A planned source-label result and a separately reported, predefined adjudicated subset can answer different questions.

## Evaluation contract and interpretation

The intended comparison is the **frozen v4 seed versus frozen v4 C1** on identical primary packets. C1 is saved at [comparison_v4_c1.txt](../prompts/study_matcher/frozen/comparison_v4_c1.txt); its provenance points to the source v4 run, which also preserves the exact seed.

Use the existing comparison utility and output/citation validity rules. Report valid decision accuracy, exact selection accuracy, mean utility, target-present recall, no-match specificity, false support, invalid outputs and execution failures. Given the **13/63 class imbalance**, report class-specific metrics alongside overall accuracy. An all-null rule would have 63/76 correct source-label selections (82.9%); a high aggregate accuracy alone would conceal failure to identify the 13 true matches.

Pair prompts on the same packets with shuffled execution order. Prefer repeated evaluation to characterize the previously observed output variability. For three repetitions, the primary design entails **76 × 2 × 3 = 456 task evaluations**, plus any existing task retries. It needs no analyst, reflection or embedding calls. Average repetitions within study before paired bootstrap uncertainty estimates; all-call secondary analysis must also group by source study. Thirteen target-present studies will yield imprecise recall estimates.

This is a **previously inspected, failure-selected historical regression benchmark**. It measures behavior on the tasks that the old workflow supplied, including its candidate-selection limitations. It cannot estimate population accuracy, establish retrieval improvement or replace fresh Alessandro/Cochrane evaluation. Do not feed these packets, outcomes or analyst summaries back into GEPA training if they are to remain a reserved evaluation set.

The existing `comparison-evaluate` command checks that its dataset matches the optimization dataset and evaluates its validation split. It deliberately does **not** accept this separate reserved benchmark. A dedicated [evaluation script](../scripts/evaluate_reserved_comparison.py) now handles the reserved packets without bypassing that safeguard.

Run the frozen seed versus C1 on the **original source labels**, with three repetitions and four concurrent task workers:

```sh
cd /Users/kei/master_thesis && .venv/bin/python scripts/evaluate_reserved_comparison.py --repeats 3 --workers 4
```

Use `--dry-run` for offline integrity checks only. The script verifies benchmark and frozen prompt hashes, creates a timestamped evaluation directory, saves every task output/trace/token-usage record, and produces `summary.json` and `report.md` with class-specific metrics and paired study bootstrap intervals. It records that clinical review remains pending; this command does not apply unrecorded label corrections or perform adjudication. Connection/authentication errors stop pending work and preserve partial artifacts. After a failed run, rerunning starts a fresh directory rather than resuming partial observations.

## Reproducibility and verification

Check the prepared files without network calls:

```sh
cd /Users/kei/master_thesis && .venv/bin/python scripts/prepare_reserved_comparison.py --check-only
```

For a fresh preparation, give `--output` a new empty directory. Existing benchmark directories are never overwritten.

Implementation: [comparison_benchmark.py](../src/study_matcher/comparison_benchmark.py), [preparation script](../scripts/prepare_reserved_comparison.py). Tests: [test_comparison_benchmark.py](../tests/test_comparison_benchmark.py), covering final-call selection, preservation of historical evidence, aliasing in rationale text, missing references, query leakage, missing neutral questions, compaction, tampering and overwrite protection.
