# Binary comparison subagent: four-arm GEPA experiment

26 October 2026

**Question and design.** Does replacing Gemma with a paid model for failure analysis, prompt reflection, or both improve GEPA? Only the **binary comparison-subagent prompt** was optimized: one incoming publication and one candidate study produce a same-study decision, uncertainty, evidence and citations. The main agent and retrieval did not execute. **Gemma remained the task model** in every arm.

All arms shared the frozen seed, **200 training / 200 selection-validation pairs**, high optimizer reasoning, ten iterations, 32-case minibatches/replay and a 4,000 metric-call ceiling; full text was disabled. Training sampled the earlier 800-case development split; validation retained its 200 cases. Each contained **33 historical comparison failures (28 false negatives, five false positives) and 167 successful controls**. These are historical outcomes, not guaranteed fresh failures. Separate pilots used **GPT-6 Luna** and **GPT-6 Sol** in the paid roles.

**How to read the benchmarks.** The analyst explains errors; the reflector writes revised prompts. Their models are named separately below. **All scores measure the Gemma comparison subagent on the same 200 validation cases.** “Before GEPA” uses the original prompt; “after GEPA” uses the prompt selected by utility, which may remain the original. Accuracy requires a valid correct answer. Utility gives +1 for correct, 0 for a missed match and −1 for false support or invalid/execution outcomes.

**Experiment 1: GPT-6 Luna in the paid roles, before interface repairs**

| Arm | Analyst model | Reflector model | Accuracy before GEPA | Accuracy after GEPA | Utility after GEPA |
|---|---|---|---:|---:|---:|
| A | Gemma | Gemma | 86.5% | **89.0%** | **0.865** |
| B | GPT-6 Luna | Gemma | 85.0% | **85.0%** | **0.825** |
| C | Gemma | GPT-6 Luna | 84.5% | **88.0%** | **0.840** |
| D | GPT-6 Luna | GPT-6 Luna | 84.5% | **88.5%** | **0.840** |

**Experiment 2: GPT-6 Sol in the paid roles, after interface repairs**

| Arm | Analyst model | Reflector model | Accuracy before GEPA | Accuracy after GEPA | Utility after GEPA |
|---|---|---|---:|---:|---:|
| A | Gemma | Gemma | 86.0% | **87.0%** | **0.845** |
| B | GPT-6 Sol | Gemma | 86.0% | **86.0%**† | **0.830**† |
| C | Gemma | GPT-6 Sol | 85.0% | **86.0%** | **0.835** |
| D | GPT-6 Sol | GPT-6 Sol | 85.5% | **85.5%** | **0.830** |

† Sol B stopped after eight proposals at its budget guard; values are provisional, with the original prompt still best. Other Sol arms completed ten proposals. A is a separate Gemma-control run in each experiment. Identical seed text can score differently across separate executions.

After interface repairs, additional Luna C/D reruns achieved **87.5% accuracy / 0.835 utility** and **88.5% accuracy / 0.850 utility**. They lacked fresh A/B controls and are separate from both tables.

**Uncertainty and reliability.** Initial Luna accuracy-gain intervals included zero. In Sol, A fixed five cases and lost three: **+1 pp [−1.5,+4.0]**. C fixed nine and lost seven: **+1 pp [−3,+5]**. Their utility-gain intervals also included zero. D retained the seed; its zero change reuses the seed evaluation and does not demonstrate equivalence. Early Luna C/D had 36/117 retry-exhausted task records, largely from schema definitions copied into answers. Repairs reduced these to one each; **Sol had zero execution failures across all four arms**, yet still little progress. Accounted spend across pilots and interface checks was **$7.69**.

**Why was improvement limited?** Proposed prompts repeatedly adjusted tolerance of sample-size, outcome, author and date discrepancies. Such differences can occur between companion reports, but similar separate trials also exist: recovering missed matches risks false support. Saved outputs additionally showed one-sided identifiers treated as shared evidence and outcomes confused with interventions. A stronger analyst/reflector still depended on Gemma executing its instructions. Analysis remained selective and reflector evidence abbreviated; missing linkage and source-grouping ambiguity also remained. These are supported mechanisms and limitations, not a complete causal decomposition.

Replay cannot explain the entire result: **all ten Sol-D proposal decisions failed strict minibatch improvement before replay**. Evaluation variability also mattered: ten of 200 seed cases changed correctness across four Sol passes. One optimization replicate per arm, small samples, short searches, winner selection and reused validation limit statistical conclusions.

**Implication.** The experiment found **no demonstrated advantage from paid optimizer roles** under these conditions; it does not prove zero benefit. As in the original setup, local fixes were offset by regressions, but here search-tool choice cannot explain failures because evidence was supplied directly. **No selected four-arm prompt underwent a subsequent 2,000-query complete-matcher evaluation.** The result therefore concerns component optimization, not end-to-end matching or external generalization.

Sources: [Luna four arms](luna_four_arm_pilot_results_2026-10-23.md), [repaired C/D](luna_cd_repaired_rerun_2026-10-23.md), [Sol four arms](gpt6_sol_four_arm_results_2026-10-24.md), [saved-case and process audit](gepa_closeout_audit_2026-10-24.json).
