# One real publication through the matcher, GEPA, analyst and reflector

**Open the [interactive payload viewer](index.html).** Its complete chronological runtime sequence, followed by evaluation and optimization stages, lets you inspect the saved JSON/text at each boundary without running any model. Each tool call groups its request, response and metadata in one numbered step. Key calls have green headings and a “Key call” label; other steps are black. No recorded runtime events are skipped. All examples below come from **one connected execution and proposal**, rather than combining different runs. Short JSON blocks in this guide intentionally select fields; the linked files preserve the complete saved values.

Each call in the viewer now starts with separate **Request**, **Response**, and **Metadata** JSON files named `step_NN_<tool>_request.json`, `_response.json`, and `_metadata.json`. The banner identifies the response producer: search, inspection and coverage tools return **programmatic** responses; comparison, analyst and reflector responses come from **Gemma**. A main-agent-written rationale belongs only to the request; it does not make a tool response AI-generated.

Search response envelopes are reconstructed from saved result lists and diagnostics, with this provenance stated in metadata. Analyst responses exclude the subsequent programmatic artifact reads, which are stored in metadata. Reflector text is wrapped in a `content` field for JSON display. None of these files claims to be a full provider HTTP envelope. Input, final output, evaluation and GEPA acceptance are labeled as boundaries or stages rather than fabricated request/response calls. Older combined audit files remain available through existing guide links for provenance; they are not the viewer's default call payloads.

This example uses the **original multi-candidate comparison interface**, with one candidate supplied in this particular call. It is main-agent prompt optimization with comparison **C1 frozen**, full text disabled, and Gemma for task execution, analysis and reflection. It is not a binary-comparison/four-arm example.

Run: `alessandro-main-frozen-c1-both-high-20261018-210714`; proposal **050**; query **`query:bibliographic_report:1125`**. The revision became selected main-agent **C4**, but **this case remained incorrect**. That distinction is part of the example, not an omitted success story.

## The publication and its reference answer

| Item | Actual value |
|---|---|
| Incoming publication | `bibliographic_report:1125` |
| Title | Penfluridol in the maintenance treatment of schizophrenic patients newly discharged from a brief therapy unit |
| Year / authors | 1977; Annable L, Chouinard G, Kolivakis TN |
| Incoming abstract describes | 29 patients, newly discharged, maintenance treatment; penfluridol versus chlorpromazine |
| Reference study ID, hidden from task agents | `study:ba98fb279fa844bb50938790` |
| Candidate's available companion publication | `bibliographic_report:1124`, 1976; 33 newly admitted patients, acute treatment, same two drugs |
| Dataset's expected decision | `match_existing` with the reference study ID |
| Actual parent decision | `create_new` |

The expected answer comes from the source dataset's publication grouping. It does **not** independently establish that the 29 and 33 patients are the same cohort or explain the clinical discrepancy. The task agents have to decide using visible evidence; the evaluator scores against the source grouping.

```mermaid
sequenceDiagram
    participant E as Evaluator / GEPA
    participant M as Main agent
    participant T as Search / inspection tools
    participant S as Comparison subagent
    participant A as Analyst
    participant R as Reflector
    E->>M: Publication 1125 + main prompt + tool definitions (reference answer withheld)
    M->>T: Lexical search: rationale, top_k=5, page=1
    T-->>M: Five studies, reference study is rank 1
    M->>T: get_candidate_study(reference study ID)
    T-->>M: Characteristics + publication 1124, query 1125 excluded
    M->>S: Rationale + study_ids, expanded into query/candidate packet
    S-->>M: best_study_id=null, population/sample/design conflicts
    M->>T: Additional searches, inspection and coverage check
    M-->>E: create_new
    Note right of E: Join hidden reference<br/>Case utility = 0
    E->>A: Exact-parent training counts + artifact catalog + six initial cases
    A->>E: Read C4 comparison / query / partial trace
    E-->>A: Evidence text + READ receipts and pagination flags
    A-->>E: Findings, evidence receipts, suggested changes, limitations
    E->>R: Current/fixed prompts + objective/tools + analyst report + 32-case feedback
    R-->>E: Hypothesis + complete replacement main prompt (proposal 050)
    Note right of E: Minibatch utility 28 to 29<br/>Replay utility 24 to 27<br/>Revision admitted as C4
    Note right of E: This case still scores 0<br/>Selected validation: 86% accuracy<br/>Mean utility .83
```

Standalone diagram: [SVG](sequence.svg) or [PNG](sequence.png).

## 1. Evaluator → main agent: publication, prompt and tools

The [publication object](01_query_publication.json) is the case evidence supplied to the task. It has exactly these fields:

`abstract`, `authors`, `journal`, `mesh_terms`, `publication_id`, `publication_type`, `registration_ids`, `title`, `year`.

The **complete abstract**, all three authors and empty MeSH/registry arrays are preserved in that file. The task also receives the [parent main-agent prompt](01_main_agent_prompt.txt), callable tool definitions and structured-output contract. The source code constructs a user message containing the turn budget and incoming-publication JSON.

**Configuration is separate from case evidence.** The [runtime configuration snapshot](01_runtime_config_snapshot.json) records resolved settings from `MatcherConfig`, loaded from TOML/defaults/overrides:

| Trace field | Config setting | Effect |
|---|---|---|
| `comparison_enabled=true` | `agent.comparison_enabled` | Controls whether a comparison tool is registered; this is not an extra boolean in the publication input |
| `maximum_agent_steps=24` | `agent.max_steps` | Runtime enforces the turn limit, and the user message explicitly says `Maximum manager model turns: 24` |
| `maximum_comparison_model_attempts=3` | `agent.comparison_max_attempts` | Runtime caps comparison-model attempts; not an initial main-agent message field |
| `maximum_search_depth_per_route=50` | `agent.max_search_depth` | Runtime enforces search pagination depth; limits can also surface in tool responses/errors |

The [complete `input_received` audit event](01_input_received_audit_event.json) combines the publication and these settings for reproducibility. **That combined event is not itself passed to the LLM.** Its legacy filename, [01_main_agent_input.json](01_main_agent_input.json), is retained for existing links but was misleading; the viewer now starts with publication evidence and shows configuration separately. Neither file is a complete saved provider HTTP request. The model can see instructions derived from configuration without being given the configuration object itself.

The separate [reference wrapper](00_reference_wrapper.json) contains `expected_decision`, `expected_study_id`, `source_study_id`, `query_id`, year, category and grouping metadata. **That wrapper is not passed to either task agent.** Its presence in a saved trace is audit storage, not evidence of label leakage into task input.

Current implementation pointers: [`run_query`](../../../../../src/study_matcher/agent.py), [`MatcherEvaluator`](../../../../../src/study_matcher/prompt_optimization.py).

## 2. search_lexical_candidates

There are **two different call boundaries**. The JSON below records only the arguments generated by the LLM. The tool function is defined inside `run_query` and already has access to this case's `query_profile`; the LLM does not resend the publication. Internally, lexical retrieval receives `query_profile` plus its result limit and derives tokens from the profile.

For **semantic search**, the same implicit input works as follows (source-derived pseudocode, not a semantic call recorded at this step):

```python
# LLM-supplied arguments: rationale, top_k, page
# query_profile is already available inside the tool implementation.
vector_store.search(query_profile, top_k=fetch_limit)
# The default stored-vector path queries Qdrant with:
query = point_id(query_profile["publication_id"])
```

Qdrant uses the stored embedding of that publication to retrieve similar publications, excluding the incoming record from results. The vector itself need not appear in the LLM's tool-call JSON, and this stored-vector path does not request a new embedding. See [the semantic tool and its closure](../../../../../src/study_matcher/agent.py) and [the stored-vector implementation](../../../../../src/study_matcher/vector_store.py). **This particular saved step is lexical search**, not semantic search.

Exact [lexical search arguments](02_search_request.json):

```json
{
  "page": 1,
  "rationale": "Searching for studies with similar titles and keywords like 'Penfluridol', 'chlorpromazine', and 'schizophrenic patients' to find potential matches.",
  "top_k": 5
}
```

The implementation derives the query from the incoming publication; **the rationale does not alter the search query**. The [result](02_search_result.json) contains five study hits, each with `study_id`, rank, route, retrieval score and publication hits. The first hit is:

```json
{
  "study_id": "study:ba98fb279fa844bb50938790",
  "rank": 1,
  "retrieval_route": "lexical",
  "score": 237.85591173034658
}
```

Its publication hit includes report 1124's title and abstract. That score is a lexical retrieval score, **not a probability or GEPA utility**. [Diagnostics](02_search_diagnostics.json) record page 1, five results, `has_more=true`, and `next_page=2`. The trace stores these diagnostics separately from the result list.

## 3. get_candidate_study

`get_candidate_study` receives the disclosed study ID and a rationale asking whether the maintenance paper is another phase of the same study. The [complete call and return](03_inspection.json) show:

- Study name `Chouinard 1976a`; available trial-registration IDs and source-review lists are empty.
- Conditions, interventions, outcomes and other characteristic fields, including `participants=["33"]` and `sample_sizes=["33"]`.
- One available linked publication, report **1124**, with full available abstract, authors, journal, year and metadata.
- `publication_count_available=1`, no missing linked publication IDs, and an explicit note that the incoming publication is excluded.

Report **1125 is deliberately masked from candidate publications**. The main agent cannot “find the incoming publication already listed under the study.” Empty metadata fields mean unavailable information, not proven absence.

## 4. compare_candidate_studies

The main agent calls `compare_candidate_studies` with the [following arguments](04_comparison_request.json):

```json
{
  "rationale": "Comparing the incoming publication (maintenance treatment of 29 patients) with the candidate study (treatment of 33 newly admitted patients) to see if they are different phases of the same study or distinct studies.",
  "study_ids": ["study:ba98fb279fa844bb50938790"]
}
```

**The runtime builds the subagent input; the main agent does not manually paste all evidence.** The [complete comparison packet](04_comparison_input.json) has four top-level fields:

| Field | Actual content |
|---|---|
| `identity_question` | The main agent's rationale above |
| `query_publication` | Publication 1125's full visible metadata/abstract |
| `candidate_studies` | One study object with its characteristics and publication 1124's metadata/abstract |
| `targeted_full_text_evidence` | `{}` |

The subagent receives its [frozen comparison C1 prompt](04_comparison_prompt.txt), this packet and the `CandidateComparison` output contract. It has no search tools, source reference, full main-agent conversation or PDF access. The recorded `model_input_compaction` is null: **this packet was not compacted**.

The [structured return](04_comparison_output.json) contains:

```json
{
  "best_study_id": null,
  "compatible_study_ids": [],
  "contradictory_study_ids": ["study:ba98fb279fa844bb50938790"]
}
```

It also returns five dimension assessments: population **conflict**, intervention **support**, outcomes **support**, sample size **conflict**, design **conflict**, plus an explanation and citation IDs. Here it cites only incoming report 1125 even in assessments discussing candidate facts. These are actual recorded outputs; a valid citation ID does not establish that it supports every assertion.

The [model-attempt artifact](04_comparison_model_attempt.json) retains the observed structured tool call, finish reason, model identifiers and token usage. It does not expose hidden model reasoning. Current implementation: [`execute_comparison`](../../../../../src/study_matcher/agent.py), [`CandidateComparison`](../../../../../src/study_matcher/models.py).

## 5. Intervention search

Returns five studies, including three not previously disclosed. The [complete saved call](04_runtime_event_06.json) contains its request arguments, response and available metadata.

## 6. Second candidate inspection

Fetches study:63f483dbfaf0d46252d047a8; two distinct studies have now been inspected. The [complete saved call](04_runtime_event_07.json) contains its request arguments, response and available metadata.

## 7. Repeated lexical search

The repeated page is rejected and returns no candidates. The [complete saved call](04_runtime_event_08.json) contains its request arguments, response and available metadata.

## 8. Participant search

Returns five studies already disclosed. The [complete saved call](04_runtime_event_09.json) contains its request arguments, response and available metadata.

## 9. Evidence coverage check

Records coverage at this point, before the final outcome search. The [complete saved call](04_runtime_event_10.json) contains its request arguments, response and available metadata.

## 10. Outcome search

Returns five studies already disclosed. The [complete saved call](04_runtime_event_11.json) contains its request arguments, response and available metadata.

## 11. final_decision

The comparison request, expanded input, prompt, model attempt and response are all grouped within **step 4**, as one tool call. The [13-event runtime record](02_all_runtime_events.json) preserves every underlying event in order; three of those events belong to the same comparison call. The final coverage snapshot below is distinct from the coverage tool response in step 9.

Its exact [final decision](05_final_decision_and_coverage.json) is:

```json
{
  "decision": "create_new",
  "evidence_publication_ids": ["bibliographic_report:1125"],
  "reason_codes": ["different_population", "different_study_phase", "different_sample_size"]
}
```

The final coverage audit records eight disclosed studies, two inspected and one compared; requested search depth reached five. `sufficient_for_create_new=false` is **audit feedback**, not a hard block on this output. Missing routes are not evidence of the cause of this failure: **the reference was already retrieved first, inspected and compared**.

## 12. Evaluator → GEPA: numeric score and case feedback

The evaluator joins the decision with the hidden reference and returns **two objects**, not just a failure count:

1. Numeric score **0.0**: an incorrect `create_new` is a missed existing study. The objective is +1 correct, 0 missed existing, −1 other errors.
2. [Structured reflection feedback](06_gepa_case_feedback.json), including expected decision type, outcome, automatic failure diagnosis, reachability/inspection flags, tool counts, latency, tokens and bounded evidence.

Selected actual feedback fields:

```json
{
  "split": "train",
  "expected_decision_type": "match_existing",
  "outcome": "missed_existing_study",
  "failure_cause": "comparison_failure",
  "failure_subtype": "target_marked_contradictory",
  "target_retrieval_rank": 1,
  "target_disclosed": true,
  "target_inspected": true,
  "target_compared": true,
  "search_calls": 5,
  "comparison_calls": 1
}
```

The [full metric record](06_metric_record.json) adds query/example IDs, parent/component prompt hashes, score, phase and trace path. **Not every audit-record field is automatically forwarded to reflection**; `reflection_feedback` is the actual side-information object. Its `evidence_excerpt` is a **JSON-encoded string**, parsed for convenience [in this separate file](06_gepa_evidence_excerpt_parsed.json).

Inside that excerpt, identifiers become local aliases: **`CASE_ID_1` = incoming report 1125; `CASE_ID_2` = reference study; `CASE_ID_3` = companion report 1124**. It includes expected/actual decisions, query/reference-companion evidence, tool behavior and bounded inspection/comparison/search sections. In this actual case, `comparison_inputs`, `inspected_candidates` and `search_attempts` have **`truncated=true`**. The full runtime packet and the reflector's evidence excerpt are therefore different objects.

Current pointers: scoring/side-info in [`prompt_optimization.py`](../../../../../src/study_matcher/prompt_optimization.py), evidence compaction/aliasing in [`optimization_feedback.py`](../../../../../src/study_matcher/optimization_feedback.py).

## 13. Analyst call 1: request evidence

The analyst is an additional LLM, not GEPA's numerical evaluator. Its initial request includes parent prompts, the tool contract, code-computed counts, a read-only artifact catalog and six selected cases with initial overviews/evidence. It can request more evidence through a local JSON read protocol.

The [snapshot](07_analyst_snapshot.json) counts **470 observed unique training queries / 505 evaluation records** for this exact parent prompt, including repeated/replay evaluations. There are 800 eligible training cases; not all had yet been observed. Counts report **403 correct / 67 incorrect** latest observations. These are adaptive training observations, not a representative test sample or the 32-case minibatch alone.

Our case is shortlisted as **`C4`**, backed by stable hash-based identifier **`CASE_ID_11837285372599973644`**. The initial overview is `READ_4`; initial visible evidence is `READ_10`.

This proposal uses **three analyst calls**. The saved complete message histories are [call 1](07_analyst_call_1_messages.json), [call 2](07_analyst_call_2_messages.json) and [call 3](07_analyst_call_3_messages.json). Each subsequent request contains the preceding read requests, returned evidence and conversation history. The [transcript](07_analyst_transcript.json) preserves all responses and read results.

The [first saved response and resulting reads](07_analyst_call_1_response_and_reads.json) preserve this invocation together. The first response requests evidence for two cases, including:

```json
{"case":"C4","section":"full_trace"}
```

```json
{"case":"C4","section":"comparison"}
```

## 14. Analyst call 2: request more evidence

The [complete request history](07_analyst_call_2_messages.json) and [response with resulting reads](07_analyst_call_2_response_and_reads.json) belong to this second invocation.

The [case-specific read receipts](07_analyst_case_reads.json) make the actual information exposure checkable:

| Receipt | Section | Complete section? |
|---|---|---|
| `READ_4` | Overview, including reference and diagnosis | Yes |
| `READ_10` | Automatically prepared visible-evidence section | Yes; this means the prepared section, not an exhaustive raw trace |
| `READ_15` | First 16,000 characters of `/trace/result` | **No**; next offset 16,000 |
| `READ_16` | Comparison events, 13,313 characters | Yes |
| `READ_18` | Query publication | Yes |

Repeating the same full-trace read without advancing the offset produced a duplicate-read error. **The analyst did read the complete comparison section, but did not finish the complete raw trace.** Its report is procedurally `complete`; that does not imply exhaustive evidence reading or correct reasoning.

## 15. Analyst call 3: return report

The [complete request history](07_analyst_call_3_messages.json) and [saved response](07_analyst_call_3_response_and_reads.json) belong to this third invocation.

The [report](07_analyst_report.json) has two findings, one citing this case. It argues that an instruction conflict caused rejection and recommends relaxing conflicts in non-essential dimensions. **A concrete error in that explanation:** it attributes the `OUTPUT` / `best_study_id` conflict rule to the main-agent prompt. That rule is actually in the **comparison prompt**; the parent main-agent prompt already advises prioritizing core evidence over minor discrepancies. There is a cross-component tension, but the analyst misidentifies where the rule lives. Also, it has not established that population/design discrepancies are clinically minor.

For **this main-agent pipeline and proposal**, the [report forwarded to reflection](07_analyst_report_forwarded.json) equals the saved report in full. The reflector is instructed to use actionable findings as hypotheses. Do not substitute the different filtering behavior of the standalone binary-component analyst here. Current pointer: [`ArtifactFailureAnalyst`](../../../../../src/study_matcher/optimization_analysis.py).

## 16. GEPA → reflector → proposed main-agent prompt

The [exact reflector request](08_reflector_input.txt) is assembled from:

| Section | Actual content |
|---|---|
| Task/instructions | Improve the main prompt only; preserve behavior/schema, distinguish components and uncertain references |
| `CONTEXT` | Utility objective, tool semantics/arguments, comparison contract, limits, evidence requirements |
| `OTHER FIXED PROMPTS` | Frozen comparison C1 text |
| `CURRENT PROMPT` | Exact parent main-agent text |
| `OBSERVED MINIBATCH BEHAVIOR` | Code-computed counts for these 32 training evaluations |
| `SEPARATE TRAINING ARTIFACT ANALYSIS` | Analyst report, training-only scope and limitations |
| `TRAINING FEEDBACK` | **32 full side-information rows**; this case is row 2, zero-based index 1 |

The reflector receives the saved **assembled text**, rather than unrestricted file/repository access. Both role prompts and evidence are present, so its input is much larger than one case. The provider recorded **126,250 input / 6,875 output tokens** for this reflection call; analyst usage is separate. Token details and high reasoning settings are saved in the [proposal](08_reflector_proposal.json) and [role settings/tool contract](role_settings_and_tool_contract.json).

The [raw reflector response](08_reflector_output.txt) supplies `failure_pattern`, `proposed_change`, `expected_effect`, `regression_risk`, `preserve` and complete replacement `prompt`. The [parsed proposal](08_reflector_proposal.json) records normalization, quality checks and component hashes.

Its proposed behavioral changes are to override comparison nulls when core dimensions support a match, and continue candidate inspection after a mismatch. The [replacement prompt](08_replacement_main_agent_prompt.txt) contains this exact sentence:

> if core dimensions are supported, you must select a best_study_id even if the comparison tool returns 'null' due to non-essential conflicts.

That wording also imports a **comparison-schema field** into main-agent instructions. The main agent's terminal contract is still `match_existing/create_new`; its correct match field is `matched_study_id`. The generation quality check passed, but that is not proof that every instruction is appropriate. We preserve the actual artifact rather than silently correcting it in this walkthrough.

The proposal is influenced by **all 32 feedback rows plus the analyst's two findings**, not only publication 1125. Current assembly pointer: [`RecordedReflection`](../../../../../src/study_matcher/optimization_strategy.py).

## 17. GEPA evaluates the proposed revision

The [acceptance decision](09_acceptance_decision.json) and [selection summary](09_selection_summary.json) link the exact new prompt hash back to proposal 050:

| Check | Parent | Revision |
|---|---:|---:|
| Same 32-case minibatch: sum utility | 28 | 29 |
| Same minibatch: correct assignments | 28 | 29 |
| Fresh paired 32-case replay: sum utility | 24 | 27 |
| **Our publication 1125: utility** | **0** | **0** |

The minibatch gain came from **report 33024**, not this example. The candidate passed replay, entered the admitted candidate pool as **C4**, and was selected on the 200-case development-validation set: **172/200 correct = 86% accuracy; mean utility .83**. C1 comparison remained frozen. This example's [new evaluation](09_child_case_metric_record.json) again returns `create_new`; [its full events](09_child_case_runtime_events.json) show three comparison calls rather than one.

Three separate counters happen to be close here: **proposal 050**, **engine iteration 49**, and **selected candidate C4**. The analyst's **case handle C4** is an unrelated shortlist position. Likewise, a candidate *study* is different from a candidate *prompt*.

This trace demonstrates an important limit: **an observed failure can reach the analyst and reflector, motivate a plausible revision, and still remain unfixed—even when the revision wins overall.** It also shows why read completion, a clean JSON schema and a passed gate cannot replace checking actual evidence and outcomes.

## Reproduce or audit this documentation

Run from the repository root:

```bash
.venv/bin/python scripts/build_gepa_case_walkthrough.py
```

This only reads saved artifacts and regenerates extracted payloads/the viewer. It does not run the matcher, GEPA or any LLM. The [extraction receipt](extraction_receipt.json) records source and output hashes plus linkage checks. The [complete parent trace](parent_trace_audit_only.json) is retained for audit; its root reference wrapper is not an agent input. JSON whitespace is reformatted; saved text fields are unchanged. Current source links help navigation, but do not assert the current code is byte-identical to the historical run.

Back to the [architecture/data-flow guide](../../README.md).
