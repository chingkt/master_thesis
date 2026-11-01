# Manager-only GEPA with frozen pairwise C3: results

Analysed 21 October 2026. Run: `alessandro-manager-pairwise-c3-20261021T061426368173Z`.

## Main result

**The original manager seed remains selected. No proposed manager improved the selection-validation objective.** With the frozen C3 verifier, the seed scored **177/200 correct (88.5%)**, utility **0.830**. The selected manager is byte-identical to the seed, so this run produced no manager upgrade.

All task, analyst and reflection calls used **Gemma**. The earlier discussion of OpenAI pricing did not change the models in this run.

## Dataset and scope

800 training queries (400 existing-study / 400 new-study) and 200 selection-validation queries (100/100), preserving the source split from the 1,000-study comparison development dataset. It contains the 166 historically mined comparison failures plus 834 controls. Full matcher evaluations perform retrieval, candidate inspection, fixed verification and final assignment; these are not supplied-pair-only evaluations.

All 800 training queries were evaluated somewhere across the search. This is not a guarantee that each manager candidate saw all 800. Validation is reused development evidence, not an independent generalization test. The old 76/166 failure archives are not untouched holdouts for this configuration.

The previous full-matcher C3 sweep scored 174/200 on these same validation-source queries, whereas this fresh seed evaluation scored 177/200. The manager and comparison prompt texts are unchanged between those two seed configurations. That difference must not be called a GEPA improvement; separate executions/indexes and model variability can affect outcomes.

## Candidates reaching full validation

Candidate names below are **manager candidates local to this run**. In particular, manager C3 below is a losing proposal and is different from the **frozen comparison-subagent C3**, which remains unchanged in every evaluation.

| Manager candidate | Iteration | Reflection proposal | Correct | Utility | Fixes vs seed | Regressions vs seed |
|---|---:|---:|---:|---:|---:|---:|
| C0 (selected seed) | 0 | — | 177/200 (88.5%) | 0.830 | 0 | 0 |
| C1 | 11 | 10 | 173/200 (86.5%) | 0.800 | 2 | 6 |
| C2 | 18 | 16 | 176/200 (88.0%) | 0.815 | 2 | 3 |
| C3 | 34 | 32 | 172/200 (86.0%) | 0.785 | 3 | 8 |

| Outcome | Seed | Manager C1 | Manager C2 | Manager C3 |
|---|---:|---:|---:|---:|
| Correct | 177 | 173 | 176 | 172 |
| Missed existing study | 12 | 14 | 11 | 13 |
| False match | 10 | 11 | 10 | 11 |
| Wrong existing assignment | 1 | 2 | 2 | 2 |
| Execution failure | 0 | 0 | 1 | 2 |

The seed's existing-study accuracy is **87%**, new-study accuracy **90%**. Utility is (177−10−1)/200 = 0.830; missed existing studies score zero.

### What each challenger tried

- **C1, proposal 10 / iteration 11:** make a verifier conflict on a core clinical pillar a definitive mismatch. Intended to stop the manager explaining away genuine contradictions. It fixed two seed errors but lost six successes; utility fell to 0.800.
- **C2, proposal 16 / iteration 18:** distinguish clinical pillars from metadata, treating authors, diagnostic versions, sample sizes and publication years as potential report-scope differences rather than proof of distinct studies. It fixed two and lost three; utility 0.815.
- **C3, proposal 32 / iteration 34:** strengthen that rule into a mandatory override: ignore a mismatch classification and treat a candidate as a match if conflicts are only metadata and clinical pillars match. It fixed three and lost eight; utility 0.785. This can force identity from an unproven subset/reporting explanation.

These represent differing levels of strictness about the fixed verifier's results. None established a better policy on selection validation. The reflector was explicitly instructed not to turn unexplained discrepancies into positive evidence, but still proposed permissive override rules. More elaborate instructions or more proposals do not guarantee better evidence reasoning.

C2 descended from the seed; C3 descended from C2. C1 also descended from the seed. None displaced the seed as best. Passing a training minibatch/replay gate means a candidate merits full validation, not that it is promoted to the winner.

### Paired statistical analysis

For C1 versus seed, accuracy difference −2.0 pp; 95% paired bootstrap interval **−5.0 to +0.5 pp**, exact McNemar p = 0.2891. C2: −0.5 pp, interval **−2.5 to +1.5 pp**, p = 1.0. C3: −2.5 pp, interval **−6.0 to +0.5 pp**, p = 0.2266.

These are exploratory post-selection development comparisons, with 20,000 paired query resamples and random seed 20261021. The seed selected against itself has no meaningful improvement test; identical output records cannot demonstrate generalization. No challenger improved the observed utility, regardless of the uncertainty of its accuracy difference.

## Search process and timeout limitations

The engine reached iteration **50**, using **4,160 logical metric calls** out of the 10,000 budget. There were **3,937 actual evaluator records**:

- 2,497 ordinary training evaluations.
- 640 regression-replay evaluations.
- 800 validation evaluations: seed and three challengers, 200 each.

Of 50 iterations:

- **35** produced saved/evaluated reflection proposals.
- **13** ended with `Per-task reflection failed: Request timed out.` and no candidate.
- **2** skipped revision because the parent's sampled cases were all perfect.

For the 35 proposals: **25** failed strict minibatch improvement, **7** were rejected by replay regression checks, and **3** passed replay and received full validation.

There are **62 analyst reports**, all marked complete, spanning **301 analyst calls**. Proposal-attempt numbering therefore reaches 62, even though there are 35 saved proposed prompts and 50 engine iterations. Attempts/retries do not correspond one-to-one to iterations or completed proposals. Repeated analysis around failed reflection attempts consumes time and tokens.

All analyst reports have automatic visible-evidence coverage recorded. This establishes procedural completion, not correctness of their causal explanations or clinical judgments. They produced 108 findings; 77 mention metadata or clinical pillars by a simple string screen. That count describes report content, not the prevalence of root causes in the population. Inspection of the three retained prompt hypotheses shows a recurring focus on metadata/pillar interpretation rather than a broadly successful search-policy change.

Thus both factors matter: reflection timeouts reduced effective search, and the actual surviving prompt strategies failed validation. It would be wrong to conclude either that every possible manager improvement is exhausted or that removing timeouts guarantees improvement.

## Frozen-component audit

Verified the exact C3 comparison text in all **35 saved proposal bundles** and all **four retained candidates**, plus its component hash in all **3,937 evaluator records**.

Comparison C3 SHA-256: `b9851403d0c76424d968fb544cb9c6d8c117c4c0bcf73785c0019f65c106feba`.

Selected/seed manager SHA-256: `7306177870fdfde29c1e1379888be6da8b3ee1c82e71c34bd08c6d5000273f34`.

Selected/seed combined bundle SHA-256: `7f6e1d175e7255f3b90b9b742845fcb4af06788915dec18ba3c954b7149be9a2`.

## Recorded tokens

| Role | Input tokens | Output tokens incl. reasoning | Total |
|---|---:|---:|---:|
| Task evaluations | 368,168,811 | 5,814,454 | 373,983,265 |
| Analyst | 7,170,373 | 812,079 | 7,982,452 |
| Reflection | 4,312,435 | 166,425 | 4,478,860 |
| Total | 379,651,619 | 6,792,958 | **386,444,577** |

Analyst plus reflection recorded **12,461,312 tokens**. Reasoning tokens (analyst 669,532; reflection 145,546; task 55,786) are included in output totals and must not be added again. Task usage dominates; keep it separate when budgeting a paid optimizer-only switch. Timeout requests without returned usage can leave unknown server consumption, so recorded usage is not necessarily all work attempted by the server.

The saved cost estimate uses Gemma's configured zero rates. No paid OpenAI models were used. Embedding calls remained guarded against missing-cache paid requests.

## Recommended next step

Keep the current manager seed and frozen comparison C3 as the experimental configuration; there is no new winning manager to freeze. Do not promote any of these three challenger prompts.

Before another long run, address reflection transport timeouts/retry behavior and perform a small training-only analyst/reflection pilot. If switching to a paid model, measure both report quality and actual usage on fixed saved cases before committing to a full run. Model settings are unchanged by this analysis.

The clinical question to investigate is when metadata differences support a shared report relationship and when they distinguish separate similar trials. Review repaired failures and false-support regressions side by side, with source-label ambiguity preserved. A manager can inspect and resolve evidence but cannot manufacture missing identifiers or repair a consistently wrong verifier merely by changing wording. Any next optimization should preserve successful controls and evaluate final false matches, assignments and utility separately from recall.

## Artifacts

Run directory: `.cache/study_matcher/prompt_optimization/runs/alessandro-manager-pairwise-c3-20261021T061426368173Z`.

- `optimization_summary.json`: selection, class metrics, budget and usage.
- `gepa_result.json`: candidate prompts, parentage and selection scores.
- `proposal_decisions.jsonl`: paired minibatch/replay gates.
- `proposals/*.json`: hypotheses, exact reflection inputs/outputs and returned usage.
- `failure_analysis/*/{report,snapshot,transcript}.json`: analyst reports, available artifacts and read history.
- `metric_evaluations.jsonl` and `evaluation_traces/`: actual evaluation outcomes and task traces.
- `gepa/run_log.txt`: iteration and timeout evidence.

[Machine-readable analysis](manager_pairwise_c3_gepa_results_2026-10-21.json) includes candidate texts, paired changes, confidence intervals, process counts and usage. No live model requests were made for this analysis.
