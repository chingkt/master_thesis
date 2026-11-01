# Study matcher: statistical evaluation during agent development

Status: analysis plan with an initial offline paired-comparison pilot. The
1,000-study development cohort, promotion workflow, repeatability runs, and
final held-out test have not yet been executed.

## Purpose and scope

Over the next month, changes to retrieval, tools, evidence handling, comparison,
manager behavior, and prompts should be assessed as changes to the **whole
matcher**. Each comparison asks whether a proposed version improves decisions,
which cases it fixes or breaks, where in the pipeline the effect arises, and
what time and model usage it costs. Small development gains are diagnostic; a
separate untouched evaluation is needed for final thesis claims.

This plan uses the 32,403-study Cochrane MeSH evaluation corpus as the intended
population. It complements the manager-prompt experiment in
[`prompt_optimization.md`](prompt_optimization.md); prompt optimization and
agent-version evaluation must have distinct dataset roles.

## Cases, reference labels, and cohorts

The sampling and splitting unit is a **source study**. The current benchmark
constructs one query from a selected publication of each study and withholds
that publication from the searchable index. A study with another publication
has reference outcome `match_existing` and its source study ID is the expected
match. A singleton has reference outcome `create_new` and no expected match ID.
These labels are already derived from the dataset; they are not newly annotated
review-study relevance judgments. The agent must never receive the reference
outcome or source study ID as input.

The study's source-review IDs remain metadata for checking correlated cases and
subgroup behavior. A review-study pair is not the primary unit in this
benchmark. If future tasks ask whether a study is relevant to a particular
review, that is a different task requiring different labels and metrics.

Create a fixed **1,000-study development cohort** from the MeSH corpus:
**500 multi-publication studies and 500 singletons**. The seed is
`study-matcher-agent-dev-1k-v1`. Exclude all study IDs in the existing MVP and
GEPA cohorts before sampling. Within each class, use the repository's
deterministic proportional stratification by category, query year, and WHO
evidence. Record the seed, source-data hash, study IDs, query-publication IDs,
class counts, and strata. Preserve one query per study and use the *same*
cases and source-corpus snapshot for paired version comparisons. Hold the index
fixed unless changing the index is the intervention being tested; in that case,
record both index snapshots and the indexing change. Select a fixed 100-case
diagnostic subset (50 from each class) by deterministic hash rank from the
1,000; use it for fast checks, then use all 1,000 cases for promotion decisions.
Diagnostic cases are part of development data, not a separate test set. The
MeSH source corpus currently has 7,771 multi-publication studies and 24,632
singletons, so this development cohort is deliberately balanced rather than
population-representative. Do not interpret its pooled accuracy or precision
as a full-corpus estimate; always report both classes separately.

Keep the development cohort study-disjoint from the existing 1,000-study GEPA
cohort (800 training, 200 validation), which supplies prompt-optimization
feedback. The earlier 100-study MVP benchmark was used during development and
is not a pristine final test. Reserve a further, previously unused,
study-disjoint **1,000-study, naturally sampled** cohort for the final
frozen-agent evaluation, using seed `study-matcher-agent-final-1k-v1` after
excluding all development, MVP, and GEPA study IDs. Record any
publication or source-review overlap between cohorts; if review-level
generalization is claimed, split by review as well and handle studies appearing
in multiple reviews explicitly.

The derived reference association may be untestable or questionable when
companion evidence is absent, malformed, or inconsistent. Audit index presence
before scoring. Flag an existing-study case as automatically ineligible for a
secondary *eligible-case* analysis only if no companion publication remains,
no companion has a valid searchable index entry, or the indexed study ID or
content hash is inconsistent with the source. A singleton with remaining
companions is likewise a benchmark/data failure. A target beyond retrieval
depth stays **eligible**: that is a retrieval limitation to measure, not a
reason to remove the case. Missing titles, abstracts, or weak semantic
similarity trigger review but do not automatically remove a case. A reviewer
may mark a source association questionable after inspecting both publications
without seeing which agent version produced the result; record the reason and
obtain a second review for disputed exclusions. Retain the original label and
report exclusions and adjudications separately. Never silently drop difficult
cases or relabel them because an agent disagrees. The **all-attempts result is
primary**; the eligible-case result is secondary and shows its denominator.

## Version and run records

An **agent version** is an immutable combination of code commit, manager and
comparison prompt hashes, tool implementations and settings, model/provider
identifiers and generation parameters, retrieval and embedding settings,
decision schema, and corpus/index snapshot. A readable name such as
`agent-v0.4` points to that record; it is not sufficient provenance alone.

An **evaluation run** additionally records the cohort manifest/hash, timestamp,
run ID, random seed where applicable, software environment, and the exact
version evaluated. Save one row per query with the reference outcome, predicted
decision and study ID, status, retrieved candidates and ranks, inspected and
compared candidates, evidence references, tool errors, token usage, and runtime.
Preserve the existing trace and failure-analysis artifacts. Reports and
adjudications should refer to immutable case and run IDs; never overwrite a
previous run. If a case is corrected, issue a revised cohort manifest and
re-evaluate both versions against it.

Change one major component at a time where practical. When a tool change also
requires a prompt change, record them as one combined intervention and use an
ablation when the separate contribution matters. The comparison report should
contain a short hypothesis and a decision note: promote, reject, or investigate.

## Metrics and scoring rules

Let a **true positive (TP)** be a correct `match_existing` decision with the
**exact** expected study ID, and a **true negative (TN)** a correct `create_new`
decision. A wrong existing-study ID counts as both one false positive (FP) and
one false negative (FN) for exact-study precision/recall, while counting as only
one incorrect case for exact-outcome accuracy. A missed existing study is an FN;
a false match for a singleton is an FP. Report failed or incomplete runs as a
separate count and score them as incorrect in all-attempts decision metrics.
These conventions match the current `evaluate_predictions` function in
`src/study_matcher/metrics.py`.

| Measure | Definition | Role |
| --- | --- | --- |
| Existing-study recall | TP / (TP + FN) | Primary measure of missed matches; also report FN count and rate among existing-study cases. |
| Exact-outcome accuracy | Correct study IDs plus correct `create_new` decisions, divided by all cases | Overall decision quality; wrong-ID matches fail. |
| Exact-study precision | TP / (TP + FP) | Guardrail against false matches and wrong-ID assignments. |
| New-study accuracy | TN / all singleton cases | Shows whether recall gains force incorrect matches. |
| F1 and confusion counts | Harmonic mean of exact-study precision and recall, plus TP/FP/FN/TN | Secondary summary; show wrong-ID, false-match, and missed-match counts separately. |
| Completion rate | Completed queries / attempted queries | Reliability guardrail. |
| Retrieval recall@k | Existing-study queries whose correct study appears in the independent top-*k* retrieval audit / auditable existing-study queries | Locates retrieval limits; report configured *k* and audit eligibility. |
| Inspection and comparison coverage | Existing-study queries where the correct disclosed candidate was inspected or compared / corresponding eligible queries | Locates agent orchestration failures. |
| Evidence support rate | Decisions whose cited evidence passes a documented, blinded rubric / adjudicated decisions | Secondary quality measure; distinguish missing citations from unsupported citations. |
| Efficiency | Median and 95th-percentile latency, tool calls, model tokens, and estimated cost per attempted case | Measures trade-offs without replacing decision-quality gates. |

For a zero denominator, report the measure as undefined, not as a good score.
Always show numerators, denominators, class mix, and the number of excluded or
failed cases. The current scorer returns zero for some undefined ratios; a
future comparison report should make this distinction explicit.

Failure analysis uses the existing categories in
[`study_matcher_plan.md`](study_matcher_plan.md#failure-analysis): benchmark/data,
retrieval, search orchestration, candidate inspection, comparison, final
decision, and execution failures. A category count is a diagnostic, not an
independent success metric. Manually inspect a sample of correct cases as well
as failures to detect unsupported but accidentally correct decisions.

## Paired comparison and statistical analysis

Compare a challenger with the current champion on identical cases, reference
labels, and source-corpus snapshot. Keep the index fixed unless it is the
intervention. Report each version's metrics, absolute differences
in percentage points and counts, and a per-case transition table: both correct,
both wrong, champion-only correct, challenger-only correct. Include the
corresponding transitions separately for existing-study and singleton cases,
plus the failure categories of cases fixed and broken. Report paired confidence
intervals for the primary metric differences, using resampling at study level;
if source-review clustering is material, resample by review or use another
cluster-aware method and describe how multi-review studies are handled.

For paired binary exact correctness, an exact McNemar test can supplement the
transition table. Its information comes from the *discordant* cases, not from
the total number of runs. State the p-value and interval with the effect size;
do not use a p-value alone as a promotion rule. Repeatedly trying many
versions on the same cohort makes nominal p-values optimistic for a selected
winner. Treat development comparisons as exploratory and use the untouched
cohort for confirmatory claims.

Check stochasticity before trusting a small difference. For the first champion,
run the fixed 100-case diagnostic subset **three times** with unchanged inputs
and settings. Repeat this check after a model or generation-setting change;
otherwise do it weekly. Record the fraction of cases whose decisions differ
across runs, per-case flips, and the range of recall and exact accuracy. If more
than 2% of cases flip, or the proposed gain is no larger than the observed
metric range, run champion and challenger **three times each** on the full
1,000-case cohort before promotion and summarize mean effect and run-to-run
range. Record run order and generation settings; a seed alone does not imply
determinism. These repeated runs measure model variability and must not be
treated as additional independent studies.

Use these **default development promotion rules**, set before challenger
results are viewed. They are practical decision thresholds, not claims of
statistical significance:

1. For a change intended to improve matching quality, seek at least **+2
   percentage points in existing-study recall** (10 additional correct matches
   among 500 existing-study cases), or at least **+1 percentage point in
   exact-outcome accuracy** (10 additional correct decisions among 1,000).
   State which is the intended primary effect before the run. If recall is the
   target, exact-outcome accuracy may fall by no more than **1 percentage
   point**; if accuracy is the target, existing-study recall may fall by no
   more than **1 percentage point**.
2. Do not promote if exact-study precision falls by more than **2 percentage
   points**, new-study accuracy falls by more than **1 percentage point**
   (five additional false matches among 500 singletons), or completion rate
   falls by more than **0.5 percentage points** (five extra incomplete cases).
   Always inspect every newly introduced wrong-study assignment and false
   match, even when these guardrails pass.
3. A change aimed primarily at efficiency or reliability may be promoted
   without a quality gain if its declared target improves materially: at least
   **20% lower median latency or token usage**, or at least **1 percentage
   point higher completion rate**. For such a change, existing-study recall
   and exact-outcome accuracy may each decline by no more than **1 percentage
   point**; the precision and new-study guardrails above still apply.
4. A change aimed at evidence quality may use a **+5 percentage point** gain
   in blinded evidence-support rate on the same adjudicated cases as its target,
   with the same decision-quality non-regression limits as an efficiency change.
   Do not score different hand-picked cases for the two versions.
5. A quality change that increases median latency or token usage by more than
   **25%** requires an explicit benefit/cost rationale before promotion.
   Smaller cost changes are reported, not ignored.

Compare paired case transitions and confidence intervals with these rules. If
a threshold is met only because of a few questionable labels, or the effect is
comparable to run-to-run variability, mark the result **investigate**, not a
clear improvement. A promotion need not require a small p-value, but its
rationale and uncertainty must be documented. Revise thresholds only as a
versioned amendment effective for future challengers, never retrospectively.

## Sustainable evaluation cadence

Use one champion and one challenger at a time; do not build a matrix of every
historical version against every other version. During implementation, run the
small diagnostic subset and inspect traces. Before promotion, run the complete
1,000-study cohort, produce the standard paired report, and record the decision.
Manually review every case whose correctness changed, every automatic
benchmark/data failure, and a fixed 10% hash sample of unchanged correct and
unchanged incorrect cases. This is more sustainable than re-reading every case
after every version while still checking for unsupported successes and recurring
failures. Keep reviewer notes linked to case IDs and version-blind where
feasible.
Keep earlier runs and a short changelog so a later version can be traced back
to the change that produced it. Periodically check a fresh, unused cohort for
overfitting, but do not tune repeatedly to that cohort. Freeze the final version
before evaluating it on the final test set.

The 1,000-study development collection is smaller than the planned 32,403-study
deployment index. Candidate competition and retrieval depth can change at full
scale, so a final small-collection result does not by itself estimate
full-corpus performance. Recheck retrieval, decisions, throughput, and cost on
an appropriately held-out sample of the full index before making deployment
claims.

## Frozen defaults and checks before the first comparison

The cohort sizes, seeds, balanced development sampling, diagnostic subset,
eligibility rules, promotion thresholds, and repeat-run budget above are the
initial defaults. Use a **paired study-level bootstrap with 10,000 resamples
and percentile 95% intervals** for metric differences, resampling separately
within the two development classes so each replicate retains 500/500 cases.
This estimates uncertainty for the deliberately balanced development cohort,
not the natural corpus mix. As a sensitivity analysis, also cluster by a
study's lexicographically first source-review ID, with studies lacking a review
ID as individual clusters; disclose that multi-review membership makes this
only an approximation to full review dependence. If a few very large review
clusters dominate, report that limitation rather than treating the interval as
precise. Apply the natural class mix to the final cohort without forcing a
500/500 bootstrap.

Before the first comparison, verify that the disjoint cohorts can be drawn,
that all reference and index audits are available, and that the initial champion
has a complete run and repeatability estimate. These are readiness checks,
not open choices about the analysis design.

## Offline pilot of the comparison flow

The `compare-runs` command compares archived runs without model or embedding
calls. Before calling it, review the saved provenance and write a brief version
summary in the development chat. Save that text in a JSON artifact with
`baseline_run`, `challenger_run`, both `*_config_hash` values, and `summary`.
Pass the artifact through `--version-summary-file`; the command rejects a
mismatched identity, copies the artifact into the comparison directory, and
places the reviewed text above its deterministic provenance diff. It requires
identical query IDs and matching SHA-256 hashes for query
labels, publication and study profiles, and the index manifest. It writes an
immutable summary, per-case transitions, and a Markdown report under
`.cache/study_matcher/comparisons/<comparison-id>/`. The current pilot computes
an automated version-difference section from saved Git revisions, prompt text
and hashes, model/execution settings, and source-file hashes. It includes up to
five intervening commit subjects when the repository contains the recorded
history. A dirty worktree is flagged because its changes cannot be recovered
from the commit alone; the report does not infer a causal explanation from the
version difference.

The pilot also computes
the main decision metrics, completion rate, class-stratified paired bootstrap
intervals, and an exact McNemar p-value for binary exact correctness. It now
also reports per-run median and 95th-percentile latency, total tokens, and
search calls; paired mean differences with study-resampled intervals; causes
of newly fixed and broken cases; and a review-cluster bootstrap sensitivity
interval. Multi-review studies are assigned to the lexicographically first
review DOI for this sensitivity analysis, and the count is disclosed. These
efficiency measures use all attempts and report the number of complete pairs.
Evidence rubrics, priced cost comparisons, repeatability runs, and automatic
promotion decisions remain future work.

```bash
.venv/bin/python matcher.py compare-runs --config matcher.toml \
  --baseline gemma-mvp-100-v2 \
  --challenger gemma-mvp-100-20261001 \
  --version-summary-file .cache/study_matcher/version_summaries/gemma-v2-vs-20261001.json \
  --comparison-id gemma-v2-vs-20261001-pilot-v6
```

The first pilot used two archived Gemma runs on the same 100 MVP queries and
index. Exact accuracy was 80/100 for the older run and 93/100 for the newer
run; 16 cases became correct and three became wrong. This demonstrates that
the pairing, provenance check, and report generation work. It is **not** a
controlled attribution: the runs differ in several agent components, the MVP
set has been used during development, and repeated version selection makes the
nominal p-value exploratory. Do not apply the 1,000-case promotion thresholds
to this deliberately smaller and imbalanced pilot.
