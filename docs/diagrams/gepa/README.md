# Study matcher and GEPA: visual debugging guide

Documentation snapshot: **26 October 2026**. This guide connects the current interfaces to the historical datasets and experiments. It describes the system; creating these diagrams does not run or modify an experiment.

**Start with [the offline visual gallery](index.html).** It shows six draw.io diagrams. You can zoom, pan by scrolling, and download the editable draw.io source. The format switcher was removed on 1 November 2026. No connection or diagram extension is needed to view the saved SVGs/PNGs.

All six draw.io diagrams use explicit box positions and orthogonal arrow routes. Long retrieval-corpus and evaluation-reuse connections run outside experiment boxes; runtime requests/responses, optimizer rejection loops and analyst read/repair loops use separate paths. The documentation checker tests the actual rendered geometry of every diagram for overlapping boxes, arrow crossings and label collisions.

## Which diagram answers my question?

| View | Use it to answer | Editable sources |
|---|---|---|
| **1. Original dataset lineage** | Where did the 275 failures, reserved 76, 1,000 cases and 800/200 splits come from? | [Mermaid](mermaid/01_original_dataset_lineage.mmd), [PlantUML](plantuml/01_original_dataset_lineage.puml), [draw.io](drawio/01_original_dataset_lineage.drawio) |
| **2. Binary dataset lineage** | Why 316 total failures but only 166 selected? How did the four arms get 200/200? | [Mermaid](mermaid/02_binary_dataset_lineage.mmd), [PlantUML](plantuml/02_binary_dataset_lineage.puml), [draw.io](drawio/02_binary_dataset_lineage.drawio) |
| **3. Matcher runtime** | What does the main agent see? What goes into and comes out of either comparison interface? | [Mermaid](mermaid/03_matcher_runtime.mmd), [PlantUML](plantuml/03_matcher_runtime.puml), [draw.io](drawio/03_matcher_runtime.drawio) |
| **4. GEPA loop** | What is an iteration, proposal, replay pass, accepted candidate or selected winner? | [Mermaid](mermaid/04_gepa_optimization_loop.mmd), [PlantUML](plantuml/04_gepa_optimization_loop.puml), [draw.io](drawio/04_gepa_optimization_loop.drawio) |
| **5. Analyst/reflector interfaces** | What fields and evidence cross each boundary? What gets filtered or shortened? | [Mermaid](mermaid/05_analyst_reflector_interfaces.mmd), [PlantUML](plantuml/05_analyst_reflector_interfaces.puml), [draw.io](drawio/05_analyst_reflector_interfaces.drawio) |
| **6. Debugging artifact map** | Which saved file explains case selection, the model input, a rejection or a score? | [Mermaid](mermaid/06_debug_artifact_map.mmd), [PlantUML](plantuml/06_debug_artifact_map.puml), [draw.io](drawio/06_debug_artifact_map.drawio) |

The [combined draw.io file](drawio/gepa_system_map.drawio) has six editable pages. The [Mermaid Markdown edition](mermaid_views.md) contains all six diagrams as fenced blocks for a Mermaid-capable preview.

### Results shown in the original-setup diagram

The three experiment boxes show seed → selected accuracy and utility, verified against the saved result reports:

| Experiment | Selected prompts | Accuracy | Mean utility |
|---|---|---:|---:|
| [Comparison-only GEPA, 200 selection cases](../../comparison_gepa_v4_results_2026-10-15.md) | Comparison C1 | 79% → 84% | .600 → .725 |
| [Main-agent GEPA, 200 selection cases](../../main_agent_gepa_frozen_c1_results_2026-10-19.md) | Main C4; comparison C1 held fixed | 82% → 86% | .800 → .830 |
| [Complete matcher, 2,000 queries](../../frozen_pair_historical_evaluation_2026-10-19.md) | Main C4 + comparison C1 versus original seed pair | 86.35% → 86.50% | .8165 → .8210 |

The first two rows reuse development-validation cases for prompt selection. The last row includes optimization queries and is not an independent test; its overall gain was not statistically conclusive. Utility scoring differs between the standalone comparison and complete matcher, so compare changes within each row.

## Keep these three execution modes separate

| Mode | Input | What executes | What a score measures |
|---|---|---|---|
| Complete matcher evaluation / main-agent GEPA | Query publication + full background retrieval corpus; reference outside the agent | Main agent, search, inspection, comparison, final assignment | Final assignment, not just verifier agreement |
| Standalone original comparison GEPA | Publication + prepared list of candidates | Multi-candidate comparison call only | Valid candidate ID/null choice and structured evidence |
| Standalone binary comparison GEPA / four arms | Publication + one prepared candidate | Binary comparison call only | Valid yes/no identity decision and citations |

The **four arms vary analyst and reflector models**, not the Gemma task model. They do not execute the main agent, search tools or embeddings. Model roles: A=Gemma/Gemma; B=paid/Gemma; C=Gemma/paid; D=paid/paid, in **analyst/reflector** order. Luna and Sol are separate pilots. Refer to each run's `paid_arm_plan.json` and `provenance_manifest.json` for the actual model: the older frozen experiment plan initially names a different paid model and is not sufficient provenance by itself.

## Dataset construction: the important boundaries

- The **initial 1,000 Alessandro GEPA sample** and the **later failure-enriched 1,000** are different. The 2,000-query sweep excluded the initial 1,000 and 100-case MVP.
- Original development dataset: all **275 failures + 725 successes**. Initial split: training **220/580** historical failures/successes; validation **55/145**. Later reserved-76 replacement produced a different 1,000-query cohort containing **199 historical failures + 801 successes**. Original comparison packets insert the reference for positive cases; they do not measure retrieval quality.
- Binary sweep: **316 final failures**, of which **166 comparison-primary**. Final v3 used those 166 actual failed calls plus **834 actual correct controls from successful queries**. The other **150 final failures were not selected as optimization queries**. They can still be background evidence and were evaluated in the 2,000-query matcher checks.
- Binary v3 train: **112 false no + 21 false yes + 667 controls = 800**. Validation: **28 + 5 + 167 = 200**. Each split balances positive/negative pair labels. Historical outcomes are mining metadata; a fresh model call can answer differently.
- Four-arm training: select **200 from the 800**, preserving historical strata within each binary class. It has **28 false no + 5 false yes + 167 controls**. Its validation is the **same 200-case file**, copied exactly; the case identities differ from training.
- The later binary main-agent experiment reused v3 **query identities**, not the fixed pair task. It inherited the narrow comparison-focused cohort. The discussed broader cohort of **316 failures + 684 controls has not been built or run**. The alternative post-C3 mining idea is also not an executed reconstruction.
- Query/source IDs are disjoint across train/validation. Background candidate evidence may overlap, source groups can contain aliases or disputed associations, and validation is selected development data. “Source-ID disjoint” does not prove independent clinical studies.

## Interface contracts: what data is passed?

### Reading the simplified binary dataset diagram

The version-history box and its archive-reuse arrow were removed on 1 November 2026. V1/V2/V3 remain useful in actual artifact filenames and manifests for reproducibility; they are not additional scientific stages in this diagram. Red now means **Upcoming**: the existing red items retain their historical failure counts and become future dataset-coverage work. The two new red boxes plan main-agent optimization with a selected four-arm comparison prompt, followed by full-matcher evaluation. No new experiments were run to create this plan.

The actual sequence was **Gemma-only comparison GEPA (20 October) → freeze comparison C3 → main-agent GEPA (21 October)**. The first stage used 800 training/200 selection pairs and improved comparison accuracy **85.5% → 89.0%**, utility **.825 → .850**; see [its result report](../../pairwise_gepa_all_failures_v3_results_2026-10-20.md). The main-agent stage reused the source query split to execute the full matcher with that frozen C3.

The **later four-arm pilot (23–24 October)** independently optimized the binary comparison prompt from the unoptimized seed, using 200 training pairs selected from the 800 and the same 200 validation pairs. It did not supply a winner to the earlier main-agent experiment, and no main-agent optimization was subsequently run with its winners. The completed main-agent stage is linked to the earlier C3 optimization. A separate red **Upcoming** branch now connects four-arm candidate prompts to future main-agent optimization and a later paired full-matcher evaluation; these are planned dependencies, not recorded results. The draw.io map uses explicit branch routing; its rendered box, arrow and label geometry is checked for overlaps by [the documentation checker](../../../scripts/check_gepa_diagrams.py).

The copied four-arm validation file is shown as a direct reuse arrow from the existing 200-case validation box, not as a second dataset box. Identical validation cases do not mean reusing old predictions: each evaluated prompt is scored on those cases. The main-agent branch reuses the query identities but executes the complete matcher rather than the fixed-pair task.

**Why only 200 training cases for the four arms?** This was a cost-controlled model-role pilot, not a repeat of the full 800-case optimization. A single balanced, stratified 200-case subset (100 expected yes / 100 expected no; 33 historical failures + 167 controls) was frozen and shared by **all four arms**. It was not four different 200-case chunks. Each arm could use 32-case minibatches drawn from that same pool. The [pilot construction](../../../src/study_matcher/four_arm_pilot.py) records identical dataset hashes and a shared spending guard.

The diagram includes both [four-arm result series](../../binary_comparison_four_arm_one_pager_2026-10-26.md), using the final recorded Luna C/D results alongside Luna A/B, plus the Sol pilot. Each arm explicitly shows **seed accuracy / seed utility → selected accuracy / selected utility**. All arms share the same unoptimized seed text, but execute fresh baselines; the resulting baseline scores differ. Use the matching within-run seed rather than a single shared numeric baseline or a full-matcher score. The full result reports retain run provenance. Arm B in Sol is explicitly incomplete at its budget stop. These selected development scores do not establish an advantage from paid optimizer roles, and four-arm winners were not subsequently tested in the 2,000-query full matcher. The [separate main-agent result](../../manager_pairwise_c3_gepa_results_2026-10-21.md) retained the original main prompt: **88.5% accuracy / .830 utility**, with comparison C3 frozen.

The input-integrity check is documented here rather than shown as a separate diagram stage: a program checks that each selected publication–candidate input matches an actual comparison-tool call saved in the 2,000-query sweep. It is a provenance/integrity check, not an LLM review or a clinical adjudication of the source label. Unlike the original multi-candidate reconstruction, this dataset preserves recorded candidate evidence rather than inserting the correct study. See [the construction code](../../../src/study_matcher/pairwise_failure_training.py).

**1,000 fixed pairs** means each case has one incoming publication and one candidate study, with evidence fixed before optimization. Prompt iterations reuse those inputs; they do not rerun search to build a different pair.

The **80/20 split within case groups** is stratification: split separately by expected yes/no and historical failure/control status, with rounding to whole cases:

| Case group from the sweep | Total | Training | Validation |
|---|---:|---:|---:|
| Expected yes; historical false no | 140 | 112 | 28 |
| Expected yes; correct control | 360 | 288 | 72 |
| Expected no; historical false yes | 26 | 21 | 5 |
| Expected no; correct control | 474 | 379 | 95 |
| **Total** | **1,000** | **800** | **200** |

This preserves both answer balance (400/400 in training, 100/100 in validation) and approximately the failure/control mix. A fixed seed and stable hash ordering make the selection reproducible. It does not make this failure-enriched development validation an independent test. The four-arm training subset preserves these same case groups when selecting 200 from the 800.

### Field contracts

| Boundary | Data passed | Important exclusions / interpretation | Source |
|---|---|---|---|
| Dataset row → task call | Only `input`: `identity_question`, `query_publication`, `candidate_study` (binary) or `candidate_studies` (original), `targeted_full_text_evidence` | `expected_same_study`, `expected_study_id`, split, mining outcome and provenance stay outside task input | [dataset loader](../../../src/study_matcher/pairwise_dataset.py), [runtime](../../../src/study_matcher/agent.py) |
| Main agent → search | `rationale`, `top_k`, `page` | No arbitrary query-string parameter. Rationale is audit text; route queries derive from incoming publication | [tool definitions](../../../src/study_matcher/agent.py) |
| Inspection → main agent | Study characteristics, normalized names/IDs, all available linked publication metadata; no incoming query in the list | Complete available metadata is not complete biomedical knowledge. Runtime compaction can shorten model context if enabled | [candidate_payload / get_candidate_study](../../../src/study_matcher/agent.py) |
| Main agent → original comparison | `study_ids` (up to five), `rationale`; runtime builds the publication/candidate evidence packet | Original rationale becomes `identity_question`; no free access to other studies or PDFs | [compare_candidate_studies](../../../src/study_matcher/agent.py) |
| Main agent → binary comparison | One `study_id`, `rationale`; runtime builds one-candidate packet | Binary rationale is audit-only; model receives a neutral identity question. Candidate's available publications are loaded automatically | [verify_candidate_study](../../../src/study_matcher/agent.py) |
| Binary task → evaluator | `same_study`, `insufficient_evidence`, `rationale`, `supporting_evidence`, `conflicting_evidence`, `evidence_publication_ids` | Yes needs positive evidence and cannot be marked insufficient. Explicit no needs conflicts; otherwise mark insufficient. Citation IDs must belong to query/candidate publications | [models](../../../src/study_matcher/models.py), [judge_pair](../../../src/study_matcher/pairwise_optimization.py) |
| Evaluator → GEPA | Numeric utility plus case feedback: split, outcome, output, errors, reference boolean/note; training also includes full prepared input and technical diagnostics | Numeric utility is not accuracy. Reference uncertainty has no gold label. Structural/citation validity does not prove evidence entailment | [ComparisonEvaluator.evaluate](../../../src/study_matcher/comparison_optimization.py) |
| Observed records → component analyst | Latest observed training case per exact parent prompt; counts/index; up to four failures and two successful controls initially | Not the whole repository, all candidates, every past run or validation/test data. Additional observed cases can be inspected within bounds | [TaskEvidenceAnalyst](../../../src/study_matcher/comparison_feedback.py) |
| Analyst → local evidence reader | `action=read`, `requests[1..4]`: `case`, `section`, `study_id` for candidate section, `offset`, optional `find` | `find` searches inside the selected section; it does not retrieve new studies. Use `next_offset` to read remaining pages | [serve_read_requests](../../../src/study_matcher/comparison_feedback.py) |
| Reader → analyst | Text pages, `read_id`, coverage, next offsets, errors and remaining allowance | Available sections: query, candidate, input, output, errors, diagnostics, execution, reference. Read receipt proves access, not comprehension | [read protocol](../../../src/study_matcher/comparison_feedback.py) |
| Analyst finishes | One assessment per selected case; observation, alternative explanation, uncertainty, candidate IDs; recommendation with cases/reason/change/test; successful-control comparison, or explicit no-change | Code adds receipts and technical facts, verifies coverage/scope and can withhold findings | [normalize_assessment_report](../../../src/study_matcher/comparison_feedback.py) |
| Analyst → reflector | Counts/status/limitations and only findings passing `prompt_actionable` checks; control/preservation context | Full raw `assessments` and `recommendation` are not forwarded directly. They remain in audit artifacts | [ComparisonReflection.reflect](../../../src/study_matcher/comparison_optimization.py) |
| Minibatch → reflector | Outcomes, reference labels, outputs/errors/diagnostics and bounded query/candidate/excerpt evidence | `bounded_feedback` flags truncation. Missing from an excerpt does not prove absent from the task packet | [bounded_feedback](../../../src/study_matcher/comparison_feedback.py) |
| Reflector → optimizer | JSON fields `failure_pattern`, `proposed_change`, `expected_effect`, `regression_risk`, `preserve`, `prompt` | `prompt` is complete replacement text; other fields are experiment hypotheses. Malformed, copied-ID, obsolete-schema, cosmetic or repeated proposals can be rejected | [reflection integration](../../../src/study_matcher/comparison_optimization.py), [proposal parsing](../../../src/study_matcher/optimization_candidate.py) |

The binary role settings used high reasoning and 16,384 output-token ceilings. Analyst checks used bounded calls/reads (typically ten calls, 150,000 read characters, 16,000-character pages). The saved run provenance is authoritative; configurable limits are not universal constants.

Machine-readable output schemas exported from the current models: [StudyVerification](schemas/StudyVerification.schema.json), [CandidateComparison](schemas/CandidateComparison.schema.json) and [MatchDecision](schemas/MatchDecision.schema.json). These describe structure; Python validators also enforce coherence and citation visibility, and do not establish clinical truth.

### The main-agent analyst uses a different interface

[ArtifactFailureAnalyst](../../../src/study_matcher/optimization_analysis.py) reads training execution artifacts, including query/reference metadata, retrieval audits, inspection/comparison results, the manager-visible evidence ledger and source corpus metadata. Its preferred requests use short **C#** case handles and sections; advanced requests name an `artifact`, with optional JSON pointer/pagination. Its finish report has `findings`, evidence read IDs, `evidence_basis`, visibility claims, preservation notes and uncertainty. Do not copy the component analyst's E#/recommendation schema into it.

Main-agent reflection is assembled by [RecordedReflection](../../../src/study_matcher/optimization_strategy.py). Sections are `CONTEXT`, `OTHER FIXED PROMPTS`, `CURRENT PROMPT`, `OBSERVED MINIBATCH BEHAVIOR`, optional `SEPARATE TRAINING ARTIFACT ANALYSIS`, and `TRAINING FEEDBACK`. Unlike the fixed-pair task, feedback includes route/depth, inspection and final-decision diagnostics. See [the existing feedback guide](../../gepa_feedback_flow.md).

## Follow a real saved input/output exchange

**For one connected example across the complete matcher and optimization loop, start with [publication 1125 → proposal 050](examples/end_to_end_1125/README.md), or its [interactive payload viewer](examples/end_to_end_1125/index.html).** It follows the same training case through search, inspection, original comparison, final decision, scoring, analyst reads and reflection. Exact payload files and source hashes make each boundary checkable. The proposed revision won overall but left this case incorrect; the walkthrough also identifies a mistaken analyst attribution.

### Additional standalone binary-component example

These files were extracted from **Sol arm C, proposal 008**, without new inference. They contain actual saved data, not invented examples. The standalone case illustrates an observed parent training error; it is not claimed to be one of the analyst's selected cases for that proposal.

1. [Actual training case](examples/actual_training_case.json): full task input, wrapper kept outside the task, output, score and evaluator feedback before bounding.
2. [Analyst first request](examples/analyst_first_request.txt) and [first response](examples/analyst_first_response.txt): exact request/response, including the read protocol.
3. [Full analyst report and read receipts](examples/analyst_report_full.json): what was assessed, supporting reads and case-to-source mapping.
4. [Analyst report actually forwarded](examples/analyst_report_forwarded_to_reflector.json): compare with the full report to see the filtering boundary.
5. [Exact reflector input](examples/reflector_input.txt): find `MINIBATCH COUNTS`, `OPTIONAL TRAINING ANALYSIS` and `TRAINING FEEDBACK`.
6. [Reflector output](examples/reflector_output.json): raw response, hypothesis, proposed prompt and eligibility result.

[Saved role settings](examples/role_settings.json) record the task model, analyst/reflector providers and models, reasoning/output limits, analysis allowances and GEPA version for this example. Request text is the saved content passed to the model adapter; credentials and complete HTTP wire envelopes are not part of these artifacts.

Original receipts: [proposal 008](../../../.cache/study_matcher/comparison_optimization/runs/binary-arm-c-sol-factorial-20261023T220221157900Z/proposals/008.json), [analysis 008](../../../.cache/study_matcher/comparison_optimization/runs/binary-arm-c-sol-factorial-20261023T220221157900Z/analysis/008.json).

## Glossary for debugging

| Term | Meaning |
|---|---|
| Study | Underlying trial/cohort grouping in the source dataset; may have several publications |
| Query | Incoming publication with its study membership masked from the task model |
| Component case / pair | One prepared publication–candidate input and an external expected yes/no label |
| S# / P# | Neutral packet-local study/publication aliases, not ranks or quality scores |
| E# | Rotating component-analyst case handle; maps to a source example in `case_sources` |
| Iteration | One engine step; may skip reflection, fail, or produce a proposal |
| Proposal | A generated prompt revision, with an explicit hypothesis |
| Accepted candidate | Passed minibatch/replay gates and received selection validation; may still lose to seed |
| Best / selected | Highest selected validation utility under that run's search; can remain the seed |
| Evaluation record | Saved task execution; retries/GEPA cache accounting mean record counts differ from logical metric calls |
| Model attempt | One task-model request; schema repair can cause several attempts per evaluation |
| Evidence excerpt | A bounded piece of prepared evidence; never assume omitted text is absent |
| Historical failure | A mining label from an earlier run; not guaranteed to fail in a fresh evaluation |

## A repeatable debugging route

1. **Identify the mode and exact run.** Component or full matcher? Which prompt hashes, models, runtime source hashes and data hashes? The same seed scored differently across executions; do not infer learning from a new seed score.
2. **Check selection.** In the manifest/mining record, was the case a query, background candidate, historical failure or control? Four-arm data intentionally omitted other failure-category queries.
3. **Read actual task input/output.** Confirm whether the target was supplied/reached and whether the decisive fact was present, one-sided, contradictory or missing. Metadata paths do not grant the model PDF contents.
4. **Separate validity from identity.** Was it a schema/citation failure, a wrong yes/no, unavailable service, or uncertain source association? A valid citation ID does not prove that the cited text supports the claim.
5. **Inspect analysis coverage and forwarding.** Did the analyst read complete relevant sections? Was its finding withheld? Did the reflector see full evidence or truncated excerpts? Procedural completion is not a correctness certificate.
6. **Inspect the gate.** No minibatch improvement, replay regression, unchanged prompt, proposal format failure or budget stop? Rejected candidates do not have an observed full-validation counterfactual.
7. **Check final system behavior separately.** Component improvement is not a retrieval improvement. Examine paired fixes/regressions and utility on a matching baseline/challenger, and disclose prior development exposure.

## Formats and maintenance

| Format | Useful for | How to open/edit |
|---|---|---|
| Mermaid | Text diffs, repository documentation, quick flow edits | Edit `.mmd`; view the local SVG or use a Mermaid-capable Markdown preview |
| PlantUML | Reusable text-based architecture documentation and automatic layout | Edit `.puml`; native PlantUML SVG previews are included |
| draw.io | Dragging boxes, adjusting routes, annotating a discussion | Open `gepa_system_map.drawio` in diagrams.net/draw.io; each view is a page with native editable boxes and edges |

Views 1–2 use only **blue=datasets, green=processes/evaluations, red=Upcoming (planned; not run)**. Dataset subsets and retrieval corpora are blue; optimization experiments and their outcome boxes are green. Dates are omitted from the boxes in view 2; the chronology remains documented above. Views 3–6 retain their detailed palette: blue=data; green=processing/tool; purple=model; orange=gate; amber=reference/selection; grey=note. Dashed edges indicate an optional/diagnostic/historical connection or separate follow-up, not an unrecorded completed experiment.

[Source snapshot](source_snapshot.json) records current Python source hashes. [Diagram specification](diagram_spec.json) and [renderer receipts](render_receipt.json) record the exported content and local validation. Historical run provenance takes precedence over current code when interpreting a past result. The diagrams intentionally simplify detailed retry/error paths; use the source for those branches.

[Documentation checks](documentation_check.json) verify all six draw.io gallery views, source links, native draw.io shape/edge counts, selected manifest counts and the real training example's packet hash. The [check script](../../../scripts/check_gepa_diagrams.py) can be rerun locally. Preview rendering and gallery checks made zero model/embedding calls and changed no runtime code or experiment datasets.

Rebuild from the audited specification in the generator:

```sh
.venv/bin/python scripts/build_gepa_diagrams.py
.venv/bin/python scripts/render_gepa_diagrams.py
```

The renderer uses locally cached Mermaid, PlantUML/JRE and mxGraph dependencies; it blocks HTTP(S) in the rendering browser. Rebuilding overwrites generated diagram sources and layouts. Save manual native-file edits separately before rebuilding. No model, retrieval or embedding calls are made. Runtime code, experiment inputs and historical run outputs are unchanged.
