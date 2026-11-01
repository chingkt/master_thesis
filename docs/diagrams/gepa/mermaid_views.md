# Diagram sources and previews

Documentation snapshot: 26 October 2026. Each numbered view has equivalent Mermaid, PlantUML and draw.io sources.

See [the reading and debugging guide](README.md) for contracts, caveats and actual example payloads.

## Original setup: how the datasets were built

Historical datasets; the initial and later 1,000-query samples are different.

[Mermaid](mermaid/01_original_dataset_lineage.mmd) · [PlantUML](plantuml/01_original_dataset_lineage.puml) · [draw.io](drawio/01_original_dataset_lineage.drawio)

```mermaid
flowchart TB
  source["Normalized Alessandro snapshot<br/>20,290 studies; 28,055 publications<br/>Source membership provides reference labels"]:::data
  early["Early development samples<br/>100-case MVP + initial 1,000 GEPA queries<br/>Excluded from the later 2,000-query sweep"]:::data
  sweep["Original seed sweep: 2,000 queries<br/>1,000 existing-study + 1,000 new-study<br/>Hide incoming publication from candidate records"]:::process
  failures["275 final failures<br/>95 search; 76 comparison; 51 inspection<br/>25 final decision; 24 retrieval; 4 execution"]:::data
  success["1,725 successful queries<br/>Select 725 controls for the development dataset<br/>Historical success can change on rerun"]:::data
  hard["Development dataset: 1,000 queries<br/>All 275 failures + 725 successes<br/>Balanced 500 existing / 500 new"]:::data
  split["Training / validation split: 800 / 200<br/>Train: 220 failures + 580 successes<br/>Validation: 55 failures + 145 successes"]:::data
  withheld["Later reserved-76 replacement<br/>Exclude 76 comparison-failure sources and evidence<br/>Replace queries; keep 1,000 total: 199 failures + 801 controls"]:::process
  packets["Comparison-only GEPA: 800 train / 200 validation<br/>Five candidates; correct study supplied in matching cases<br/>Best: comparison C1 (200 selection cases)<br/>Accuracy: 79% → 84%; utility: .600 → .725"]:::process
  main["Main-agent GEPA: same 800 / 200 split<br/>Complete matcher; comparison C1 frozen<br/>Best: main-agent C4 (200 selection cases)<br/>Accuracy: 82% → 86%; utility: .800 → .830"]:::process
  corpus["Retrieval corpus is larger than query split<br/>2,000 source studies; 4,564 publications<br/>Each query masks its incoming publication"]:::data
  endtest["Complete matcher: 2,000-query regression check<br/>Original seeds vs main C4 + comparison C1<br/>Accuracy: 86.35% → 86.50%; utility: .8165 → .8210<br/>Includes optimization cases; not an independent test<br/>Gain not statistically conclusive"]:::process
  source --> early
  source --> sweep
  early -.->|"exclude these query sources"| sweep
  sweep -->|"automatic primary diagnoses"| failures
  sweep --> success
  failures -->|"all 275"| hard
  success -->|"sample 725"| hard
  hard -->|"early broad main-agent experiments"| split
  hard -->|"later component branch"| withheld
  withheld -->|"rebuild 800 / 200 packets"| packets
  packets -->|"Use the same training/validation datasets"| main
  sweep -.->|"background evidence"| corpus
  corpus -.->|"Serve as the retrieval corpus"| main
  main -->|"freeze prompts"| endtest
  sweep -.->|"reuse 2,000 query identities"| endtest
  classDef data fill:#eff6ff,stroke:#2563eb,color:#0f172a,stroke-width:1.5px
  classDef process fill:#f0fdf4,stroke:#15803d,color:#0f172a,stroke-width:1.5px
  classDef model fill:#faf5ff,stroke:#9333ea,color:#0f172a,stroke-width:1.5px
  classDef gate fill:#fff7ed,stroke:#c2410c,color:#0f172a,stroke-width:1.5px
  classDef reference fill:#fffbeb,stroke:#a16207,color:#0f172a,stroke-width:1.5px
  classDef note fill:#f8fafc,stroke:#64748b,color:#0f172a,stroke-width:1.5px
  classDef upcoming fill:#fff1f2,stroke:#be123c,color:#0f172a,stroke-width:1.5px
```

## Binary setup: datasets, results and upcoming experiments

Recorded dataset construction and completed experiments. Red boxes mark Upcoming work, not completed runs.

[Mermaid](mermaid/02_binary_dataset_lineage.mmd) · [PlantUML](plantuml/02_binary_dataset_lineage.puml) · [draw.io](drawio/02_binary_dataset_lineage.drawio)

```mermaid
flowchart TB
  sweep["Binary seed sweep: same 2,000 queries<br/>1,684 correct; 316 final failures<br/>Also save actual publication-candidate verifier calls"]:::process
  required["166 comparison-primary failures<br/>Select latest relevant failed call per query<br/>140 false no + 26 false yes; one packet per source"]:::data
  omitted["Upcoming: use the other 150 failures<br/>Not selected in the current optimization dataset<br/>69 search; 39 inspection; 22 retrieval<br/>10 final decision; 10 execution"]:::upcoming
  controls["834 controls from successful queries<br/>Actual correct yes on existing-study queries<br/>Actual correct no on successful new-study queries"]:::data
  cohort["Comparison dataset: 1,000 fixed pairs<br/>166 failures + 834 controls<br/>500 expected yes / 500 expected no<br/>One incoming publication + one candidate per case"]:::data
  train["Training: 800<br/>112 false no + 21 false yes + 667 controls<br/>400 positive / 400 negative pairs"]:::data
  val["Selection-validation: 200<br/>28 false no + 5 false yes + 167 controls<br/>100 positive / 100 negative pairs"]:::data
  pilottrain["Four-arm training: same 200 cases in EVERY arm<br/>Cost-controlled subset of the 800; preserve case-group mix<br/>28 false no + 5 false yes + 167 controls"]:::data
  comparison_gepa["Comparison GEPA — Gemma only<br/>800 training / 200 selection-validation pairs<br/>Best: comparison C3<br/>Accuracy: 85.5% → 89.0%; utility: .825 → .850"]:::process
  fourarms["Later four-arm comparison pilot<br/>Same unoptimized seed prompt in every arm<br/>Gemma task model fixed; same 200 train / 200 validation<br/>A: Gemma/Gemma; B: paid/Gemma<br/>C: Gemma/paid; D: paid/paid — analyst/reflector"]:::process
  main["Main-agent GEPA — comparison C3 fixed<br/>Full 800 / 200 query split; uses the earlier Gemma winner<br/>Seed retained: 88.5% accuracy; utility .830<br/>No main-agent run followed the later four-arm winners"]:::process
  luna_results["Four-arm outcomes: GPT-6 Luna in paid roles<br/>Each entry = accuracy / utility; SEED → SELECTED on 200 cases<br/>A: 86.5% / .840 → 89.0% / .865<br/>B: 85.0% / .825 → 85.0% / .825 (seed retained)<br/>C: 86.0% / .830 → 87.5% / .835<br/>D: 85.0% / .820 → 88.5% / .850<br/>Recorded results from separate runs<br/>Same seed text; baseline scores measured in each run<br/>Development-selection results, not an independent test"]:::process
  sol_results["Four-arm outcomes: GPT-6 Sol in paid roles<br/>Each entry = accuracy / utility; SEED → SELECTED on 200 cases<br/>A: 86.0% / .840 → 87.0% / .845<br/>B: 86.0% / .830 → 86.0% / .830 (seed best so far)<br/>C: 85.0% / .820 → 86.0% / .835<br/>D: 85.5% / .830 → 85.5% / .830 (seed retained)<br/>Same seed text; fresh executions yield different baseline scores<br/>B stopped early at its budget guard<br/>No demonstrated advantage from paid optimizer roles<br/>Development-selection results, not an independent test"]:::process
  warning["Upcoming: broaden development coverage<br/>Include the omitted failure categories in future datasets<br/>Current optimization used comparison-focused cases<br/>Not run yet"]:::upcoming
  upcoming_main["Upcoming: main-agent prompt optimization<br/>Select and freeze a comparison prompt from the four-arm results<br/>Optimize the main-agent prompt with that comparison fixed<br/>Planned; no results yet"]:::upcoming
  upcoming_evaluation["Upcoming: full-matcher evaluation<br/>Compare the baseline and newly optimized prompt pair<br/>2,000-query development regression check<br/>Report accuracy, utility, fixes/regressions and paired intervals<br/>Not run yet; not an independent test"]:::upcoming
  sweep --> required
  sweep --> omitted
  sweep -->|"mine successful call controls"| controls
  required --> cohort
  controls --> cohort
  cohort -->|"80% of each case group"| train
  cohort -->|"20% of each case group"| val
  train -->|"subsample within training only"| pilottrain
  pilottrain -->|"Use these 200 training cases"| fourarms
  val -->|"Same 200 validation cases"| fourarms
  train -->|"800 training pairs"| comparison_gepa
  val -->|"200 selection cases"| comparison_gepa
  comparison_gepa -->|"Freeze comparison C3"| main
  omitted -.->|"Broaden coverage"| warning
  fourarms -.->|"Future development"| warning
  fourarms -->|"Luna pilot"| luna_results
  fourarms -->|"Sol pilot"| sol_results
  luna_results -.->|"Candidate prompts"| upcoming_main
  sol_results -.->|"Candidate prompts"| upcoming_main
  upcoming_main -.->|"Freeze main + comparison prompts"| upcoming_evaluation
  classDef data fill:#eff6ff,stroke:#2563eb,color:#0f172a,stroke-width:1.5px
  classDef process fill:#f0fdf4,stroke:#15803d,color:#0f172a,stroke-width:1.5px
  classDef model fill:#faf5ff,stroke:#9333ea,color:#0f172a,stroke-width:1.5px
  classDef gate fill:#fff7ed,stroke:#c2410c,color:#0f172a,stroke-width:1.5px
  classDef reference fill:#fffbeb,stroke:#a16207,color:#0f172a,stroke-width:1.5px
  classDef note fill:#f8fafc,stroke:#64748b,color:#0f172a,stroke-width:1.5px
  classDef upcoming fill:#fff1f2,stroke:#be123c,color:#0f172a,stroke-width:1.5px
```

## Complete matcher: original and binary comparison interfaces

The main agent chooses searches and the final assignment. The comparison subagent has no search or filesystem tools.

[Mermaid](mermaid/03_matcher_runtime.mmd) · [PlantUML](plantuml/03_matcher_runtime.puml) · [draw.io](drawio/03_matcher_runtime.drawio)

```mermaid
flowchart TB
  input["Task-visible incoming publication<br/>Title, abstract, authors, dates, identifiers<br/>Reference membership hidden; incoming record masked"]:::data
  main["MAIN AGENT<br/>Prompt + query + tool descriptions + observed tool results<br/>Chooses routes, depth, candidates and final decision"]:::model
  search["Independent search tools<br/>Semantic, lexical, identifier and four aspect routes<br/>Args: rationale, top_k, page; rationale is audit-only"]:::process
  index["Stored profiles and retrieval indexes<br/>Stored vectors reused via embedding cache<br/>Routes derive queries from the incoming publication"]:::data
  inspect["get_candidate_study(study_id, rationale)<br/>Discovered IDs only; all available linked publications<br/>No incoming query publication in candidate list"]:::process
  original["ORIGINAL: compare_candidate_studies<br/>Args: study_ids[1..5], rationale<br/>Payload: identity_question + query_publication<br/>+ candidate_studies[] + collected excerpts"]:::process
  binary["BINARY: verify_candidate_study<br/>Args: one study_id, rationale (audit-only)<br/>Payload: neutral identity_question + query_publication<br/>+ candidate_study + collected excerpts"]:::process
  subagent["COMPARISON SUBAGENT<br/>Fixed model call: prompt + payload + output schema<br/>Cannot search, open PDFs or see reference labels"]:::model
  originalout["Original output: CandidateComparison<br/>best_study_id / compatible / contradictory IDs<br/>Evidence + dimension support/conflict/unknown"]:::data
  binaryout["Binary output: StudyVerification<br/>same_study, insufficient_evidence, rationale<br/>supporting/conflicting evidence + publication citations"]:::data
  final["Main-agent final decision<br/>match_existing + matched_study_id OR create_new<br/>reason_codes + evidence_publication_ids"]:::data
  pdf["Optional PDF tool; OFF in four-arm runs<br/>read_full_text_evidence(publication_id, question, ...)<br/>Main agent reads excerpts; reverify after new evidence"]:::note
  judge["Evaluator outside the agents<br/>Compare final decision with hidden source membership<br/>Save correctness, failure diagnosis and resource use"]:::reference
  input --> main
  main -->|"tool arguments"| search
  search -->|"stored-query retrieval"| index
  index -->|"ranked publication hits grouped by study"| search
  search -->|"IDs, scores, titles, abstracts"| main
  main -->|"inspect plausible candidates"| inspect
  inspect -->|"full available candidate metadata"| main
  main -->|"original mode"| original
  main -->|"binary mode; one study each call"| binary
  original --> subagent
  binary --> subagent
  subagent -->|"original schema"| originalout
  subagent -->|"binary schema"| binaryout
  originalout -->|"may trigger further search"| main
  binaryout -->|"no + insufficient = uncertainty"| main
  main -.->|"optional evidence request"| pdf
  pdf -.->|"only excerpts already collected"| original
  pdf -.->|"only relevant collected excerpts"| binary
  main -->|"when ready"| final
  final -->|"reference never enters task payload"| judge
  classDef data fill:#eff6ff,stroke:#2563eb,color:#0f172a,stroke-width:1.5px
  classDef process fill:#f0fdf4,stroke:#15803d,color:#0f172a,stroke-width:1.5px
  classDef model fill:#faf5ff,stroke:#9333ea,color:#0f172a,stroke-width:1.5px
  classDef gate fill:#fff7ed,stroke:#c2410c,color:#0f172a,stroke-width:1.5px
  classDef reference fill:#fffbeb,stroke:#a16207,color:#0f172a,stroke-width:1.5px
  classDef note fill:#f8fafc,stroke:#64748b,color:#0f172a,stroke-width:1.5px
  classDef upcoming fill:#fff1f2,stroke:#be123c,color:#0f172a,stroke-width:1.5px
```

## GEPA: generation, evaluation, replay and selection

Shared logical loop. Component mode executes fixed packets; main-agent mode executes the entire matcher.

[Mermaid](mermaid/04_gepa_optimization_loop.mmd) · [PlantUML](plantuml/04_gepa_optimization_loop.puml) · [draw.io](drawio/04_gepa_optimization_loop.drawio)

```mermaid
flowchart TB
  datasets["Frozen inputs and provenance<br/>train / validation files; seed prompt; config<br/>Stable split-prefixed IDs + source/packet hashes"]:::data
  initial["Evaluate seed on all validation cases<br/>Initial selection score; 200 cases<br/>Validation case feedback is not sent to optimizer LLMs"]:::reference
  state["GEPA candidate state<br/>Select a parent branch, not always the last proposal<br/>Maintain scores; check iteration/metric/budget limits"]:::process
  parent["Evaluate parent on training minibatch<br/>Usually 32 cases; eligible cached results may be reused<br/>Perfect minibatch may skip revision"]:::process
  analyst["Optional failure ANALYST<br/>Observed training cases for exact parent only<br/>Investigate evidence and controls; supply supported findings"]:::model
  reflector["REFLECTOR proposes replacement prompt<br/>Parent + objective/schema + minibatch feedback<br/>+ optional filtered analyst findings; one coherent change"]:::model
  quality{"Proposal format and quality gate<br/>Parse JSON; reject wrong schema, copied case IDs<br/>unchanged/cosmetic/repeated or undeployable instructions"}:::gate
  child["Evaluate child on SAME training minibatch<br/>Task call uses only prompt + actual task input<br/>Score valid answers, errors and citations"]:::process
  mini{"Strict minibatch improvement?<br/>Sum(child utility) &gt; sum(parent utility)<br/>This is an optimization gate, not a significance test"}:::gate
  replay["Fresh parent/child training replay<br/>Usually 32 other training cases<br/>Prioritize previous fixes/successes and balance classes"]:::process
  replaygate{"Replay acceptance<br/>Child utility &gt;= parent AND zero newly incorrect cases<br/>Reject if replay/validation budget cannot fit"}:::gate
  validation["Full validation for admitted candidate<br/>Evaluate all 200 selection cases<br/>Can still score worse than seed or other candidates"]:::reference
  next["Next iteration / branch selection<br/>Replay rejection is saved; not a complete cumulative<br/>rejection-history dossier supplied to next reflector"]:::process
  winner["Selected prompt artifact<br/>best_prompt.txt + optimization_summary.json<br/>A seed may remain selected; acceptance is not promotion"]:::data
  external["Separate complete-matcher evaluation<br/>Explicit later script; matching fresh baseline + challenger<br/>Four-arm selected prompts did NOT receive this test"]:::note
  datasets --> initial
  initial --> state
  datasets -.->|"training examples"| parent
  state --> parent
  parent -.->|"all perfect: skip"| next
  parent --> analyst
  parent -->|"minibatch feedback"| reflector
  analyst -->|"filtered findings"| reflector
  reflector --> quality
  quality -->|"invalid / unchanged"| next
  quality -->|"eligible"| child
  child --> mini
  mini -->|"no"| next
  mini -->|"yes"| replay
  replay --> replaygate
  replaygate -->|"reject"| next
  replaygate -->|"pass"| validation
  validation -->|"selection score updates state"| state
  next -->|"continue"| state
  state -->|"search completed"| winner
  winner -.->|"manual experimental follow-up"| external
  classDef data fill:#eff6ff,stroke:#2563eb,color:#0f172a,stroke-width:1.5px
  classDef process fill:#f0fdf4,stroke:#15803d,color:#0f172a,stroke-width:1.5px
  classDef model fill:#faf5ff,stroke:#9333ea,color:#0f172a,stroke-width:1.5px
  classDef gate fill:#fff7ed,stroke:#c2410c,color:#0f172a,stroke-width:1.5px
  classDef reference fill:#fffbeb,stroke:#a16207,color:#0f172a,stroke-width:1.5px
  classDef note fill:#f8fafc,stroke:#64748b,color:#0f172a,stroke-width:1.5px
  classDef upcoming fill:#fff1f2,stroke:#be123c,color:#0f172a,stroke-width:1.5px
```

## Binary optimization: exactly what crosses each interface

Gold labels exist outside task input. Complete prepared evidence can be read by the analyst; reflector feedback is bounded.

[Mermaid](mermaid/05_analyst_reflector_interfaces.mmd) · [PlantUML](plantuml/05_analyst_reflector_interfaces.puml) · [draw.io](drawio/05_analyst_reflector_interfaces.drawio)

```mermaid
flowchart TB
  row["Dataset row: wrapper + task input<br/>Wrapper: example_id, split, source/query IDs, expected label<br/>input: identity_question, query_publication, candidate_study, excerpts"]:::data
  task["Gemma task call<br/>ONLY input + current comparison prompt + StudyVerification schema<br/>No expected label, mining outcome, analyst or diagnostics"]:::model
  score["PairwiseEvaluator / judge_pair<br/>Output versus expected_same_study + citation ownership<br/>Return numeric utility AND structured feedback"]:::process
  observed["Observed records: exact parent + train only<br/>Latest recorded observation per example<br/>May include earlier minibatches and replay; not all prior runs"]:::data
  analysis["Analyst initial request<br/>Objective, current prompt, schema, exact errors/diagnostics<br/>Observed counts + case index; select up to 4 failures + 2 successes"]:::model
  read["Analyst read request JSON<br/>action=read; 1..4 requests<br/>case=E#, section, study_id if candidate, offset / optional find"]:::data
  readserver["Local evidence reader<br/>query / candidate / input / output / errors<br/>diagnostics / execution / reference; paginated with read receipts"]:::process
  finish["Analyst finish JSON<br/>Assessments: observation, alternative_explanation, uncertainty<br/>recommendation: cases, reason, change, test; control_comparison<br/>Or recommendation=null + no_change_reason"]:::data
  filter{"Evidence coverage and scope checks<br/>Attach technical facts + receipts; enforce complete relevant reads<br/>Only findings with prompt_actionable=true are forwarded"}:::gate
  feedback["Minibatch feedback: bounded excerpts<br/>Outcomes + output + exact errors + technical diagnostics<br/>Reference boolean; query/candidate snippets; explicit truncation flags"]:::data
  writer["Reflector request sections<br/>OBJECTIVE; OUTPUT SCHEMA; ERROR DEFINITIONS<br/>CURRENT PROMPT; MINIBATCH COUNTS<br/>OPTIONAL TRAINING ANALYSIS; TRAINING FEEDBACK"]:::model
  proposal["Reflector output JSON<br/>failure_pattern; proposed_change; expected_effect<br/>regression_risk; preserve; prompt = full replacement text"]:::data
  quality{"Parse and validate proposal<br/>Hypothesis saved for audit; only replacement prompt<br/>becomes candidate task instructions after checks"}:::gate
  boundary["Evidence-access boundary<br/>Labels help scoring and training diagnosis, not deployment evidence<br/>E# = analyst case handle; S# / P# = packet-local study/publication IDs"]:::reference
  row -->|"row.input only"| task
  row -.->|"expected label outside task"| score
  task -->|"output + trace + usage"| score
  score -->|"save records"| observed
  score -->|"current training minibatch"| feedback
  observed --> analysis
  analysis --> read
  read --> readserver
  readserver -->|"reads + errors + next_offset + coverage"| analysis
  analysis -->|"finish when ready"| finish
  finish --> filter
  filter -.->|"one repair opportunity if calls remain"| analysis
  filter -->|"eligible findings; raw assessments withheld"| writer
  feedback --> writer
  writer --> proposal
  proposal --> quality
  quality -.->|"eligible replacement used for new evaluations"| task
  row -.->|"supervised training boundary"| boundary
  classDef data fill:#eff6ff,stroke:#2563eb,color:#0f172a,stroke-width:1.5px
  classDef process fill:#f0fdf4,stroke:#15803d,color:#0f172a,stroke-width:1.5px
  classDef model fill:#faf5ff,stroke:#9333ea,color:#0f172a,stroke-width:1.5px
  classDef gate fill:#fff7ed,stroke:#c2410c,color:#0f172a,stroke-width:1.5px
  classDef reference fill:#fffbeb,stroke:#a16207,color:#0f172a,stroke-width:1.5px
  classDef note fill:#f8fafc,stroke:#64748b,color:#0f172a,stroke-width:1.5px
  classDef upcoming fill:#fff1f2,stroke:#be123c,color:#0f172a,stroke-width:1.5px
```

## Debugging map: question to artifact to code

Read immutable run artifacts first; compare hashes before attributing score differences to a prompt.

[Mermaid](mermaid/06_debug_artifact_map.mmd) · [PlantUML](plantuml/06_debug_artifact_map.puml) · [draw.io](drawio/06_debug_artifact_map.drawio)

```mermaid
flowchart LR
  dataset["Why was this case selected?<br/>Dataset manifest.json + selection.json / mining_records.jsonl<br/>train.jsonl / validation.jsonl include wrapper + exact input"]:::data
  provenance["What configuration actually ran?<br/>Run provenance_manifest.json + paid_arm_plan.json<br/>Prompt/model/config/source/input hashes; usage and budget ledger"]:::data
  evaluation["What happened on this case?<br/>metric_evaluations.jsonl: split, prompt hash, packet hash<br/>output, outcome, errors, utility, trace events and tokens"]:::data
  analysis["What did the component analyst read?<br/>analysis/NNN.json: history, reads, case_sources<br/>result.analysis, investigation_complete, withheld findings"]:::data
  mainanalysis["What did the main-agent analyst read?<br/>failure_analysis/NNN/report.json + snapshot.json<br/>transcript.json and read/visibility evidence"]:::data
  proposal["What exactly reached the reflector?<br/>proposals/NNN.json: reflection_input + raw_response<br/>proposed_prompt + hypothesis + quality/error + role usage"]:::data
  gate["Why was a proposal rejected?<br/>proposal_decisions.jsonl: parent/candidate scores<br/>minibatch IDs; replay cases; regressions; reason"]:::data
  summary["What does the selected score mean?<br/>optimization_summary.json + best_prompt.txt<br/>Selection validation, not independent/end-to-end performance"]:::data
  whole["Did the complete matcher improve?<br/>runs/ID: predictions + traces + diagnostic_cases<br/>comparisons/ID: report.md + summary.json + paired cases"]:::data
  logic["Locate the mechanism in source<br/>Dataset builders -&gt; agent.py / models.py -&gt; evaluator<br/>comparison_feedback.py -&gt; comparison_optimization.py<br/>Main-agent path uses optimization_analysis / optimization_strategy"]:::process
  dataset -->|"input and reference"| evaluation
  provenance -->|"same hashes?"| evaluation
  evaluation -->|"component path: train + exact parent"| analysis
  evaluation -->|"full-matcher optimization path"| mainanalysis
  analysis -->|"filtered findings"| proposal
  mainanalysis -->|"main-agent findings"| proposal
  proposal -->|"actual proposed prompt"| gate
  gate -->|"admitted candidates"| summary
  summary -.->|"separate end-to-end evaluation if executed"| whole
  whole -->|"outcome / diagnosis / behavior"| logic
  gate -.->|"acceptance rules"| logic
  classDef data fill:#eff6ff,stroke:#2563eb,color:#0f172a,stroke-width:1.5px
  classDef process fill:#f0fdf4,stroke:#15803d,color:#0f172a,stroke-width:1.5px
  classDef model fill:#faf5ff,stroke:#9333ea,color:#0f172a,stroke-width:1.5px
  classDef gate fill:#fff7ed,stroke:#c2410c,color:#0f172a,stroke-width:1.5px
  classDef reference fill:#fffbeb,stroke:#a16207,color:#0f172a,stroke-width:1.5px
  classDef note fill:#f8fafc,stroke:#64748b,color:#0f172a,stroke-width:1.5px
  classDef upcoming fill:#fff1f2,stroke:#be123c,color:#0f172a,stroke-width:1.5px
```
