# Alessandro seed-prompt failure sweep

`matcher.alessandro-sweep-2k.toml` defines a fixed 2,000-study Alessandro
sample for finding hard cases before another GEPA experiment. It contains
1,000 multi-publication and 1,000 singleton studies; this is deliberately
balanced for failure mining, not representative of the full Alessandro class
prevalence. The sample excludes the existing 100-study Alessandro MVP and the
1,000-study GEPA train/validation cohort. Its Qdrant collection prefix is
separate, so indexing does not replace either existing collection. The sample
manifest records the exclusion-manifest hashes and source-data hashes.

Alessandro has no locally linked PDFs in this sample. The full-text tool is
disabled in this config and in `matcher.alessandro.toml`; the Cochrane config
retains it. The completed seed sweep predates this switch, so its 363 full-text
calls all returned `no_local_pdf`.

Preparation and indexing are one-time steps. The run uses the current seed
manager prompt and eight concurrent matcher workers. It writes per-query
predictions and traces as it progresses and resumes completed queries if the
same command is rerun after interruption. After all queries finish, it writes
`metrics.json`, `failure_cases.jsonl`, `failure_summary.json`, retrieval audits,
and manual-adjudication templates under the run directory.

```bash
.venv/bin/python matcher.py run \
  --config matcher.alessandro-sweep-2k.toml \
  --sample alessandro-seed-sweep-2k-v1 \
  --run-id alessandro-seed-sweep-2k-v1
```

Avoid running this sweep concurrently with GEPA if both share the same Gemma
server: each can use eight workers, and simultaneous load can increase latency
or timeouts. This balanced sample is for discovering failures. Assess any
optimized prompt on a fixed, study-disjoint representative set and report
existing-study and new-study accuracy separately.
