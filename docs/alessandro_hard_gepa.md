# Alessandro hard-case GEPA cohort

`matcher.alessandro-hard-gepa.toml` builds a deterministic 1,000-query cohort
from the completed `alessandro-seed-sweep-2k-v1` run. It includes every one of
the 275 seed-prompt failures and selects 725 correct cases from the same sweep.
The selection is balanced: 500 existing-study and 500 new-study queries.

The 800/200 split is study-disjoint and stratified by decision class and seed
outcome. The prepared cohort currently has:

| Split | Existing | New | Seed failures | Seed successes |
|---|---:|---:|---:|---:|
| Train | 400 | 400 | 220 | 580 |
| Validation | 100 | 100 | 55 | 145 |

Both splits index the full 2,000-study sweep corpus (4,564 publications),
while scoring only their own queries. This preserves the candidate-search
difficulty observed in the sweep. The collections are separate from the
original Alessandro MVP and earlier GEPA collections. Previously embedded
publication texts should be served from the persistent cache; verify the
`embedded_vector_count` in each indexing result before assuming zero new API
usage. The Alessandro full-text tool is disabled.

The cohort is intentionally enriched for seed failures. Its validation score
measures improvement on this development mixture, not performance on the
natural Alessandro distribution. The three potentially questionable reference
links identified in [the disclosure review](alessandro_disclosure_review.md)
remain in the cohort because all 275 failures were requested; inspect them
before drawing conclusions from individual cases. Seven seed execution
failures are also included and may not be reproducible.

Preparation and indexing have both been run. The two optimization collections
and retrieval audits are ready, and indexing reused every cached vector.
GEPA uses the current manager seed prompt, eight workers, 32-case reflection
minibatches, and up to 25 candidate proposals. Keep the 100-study Alessandro MVP outside this optimization loop
for a later paired seed-versus-best check. The later Cochrane MeSH corpus
remains the generalization evaluation.

## First optimization run and cache correction

The first `alessandro-hard-mix-1k-v1` run completed all 25 proposal iterations
and covered all 800 training examples, but its candidate validation scores
must not be used to select a prompt. GEPA's default list loaders gave training
and validation examples overlapping numeric cache IDs. Training minibatch
scores could therefore be reused for unrelated validation examples. The
selected candidate had only 190 actual validation evaluations in the metric
log; one of the ten reused scores was `0` on a new-study case, which is
impossible under the configured scorer. The seed's initial full validation
evaluation preceded the collision and recorded a score of 0.625.

The optimizer now passes split-prefixed example IDs through GEPA loaders.
The prepared dataset and Qdrant indexes are unchanged, so do **not** re-index
for this fix. Rerun optimization with a fresh run ID:

```bash
.venv/bin/python matcher.py optimize-prompt --config matcher.alessandro-hard-gepa.toml \
  --run-id alessandro-hard-mix-1k-v2 --budget 8000
```

Only use a candidate after its class-specific validation metrics are complete
and it has been checked on the separate MVP sample.

## Next experiment: evidence and tool context

The implementation now provides richer training evidence, actual tool limits,
explicit scoring guidance and a separate hypothesis for every proposal. The
existing prepared cohort/config can be reused. Start this experiment with:

```bash
.venv/bin/python matcher.py optimize-prompt --config matcher.alessandro-hard-gepa.toml \
  --run-id alessandro-hard-mix-1k-evidence-v3 --budget 8000
```

The new training regression gate is implemented but defaults to off, so the first
experiment measures the feedback/context changes. See the [configuration and
artifact guide](prompt_optimization.md#evidence-driven-proposals-and-optional-regression-replay)
to enable it for a later comparison or supply reviewed training-case explanations.
Full-text remains disabled. No live optimization is launched by the code tests.
