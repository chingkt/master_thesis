#!/usr/bin/env python3
"""Extract one connected historical matcher/GEPA example; no inference or network."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / ".cache/study_matcher/prompt_optimization/runs/alessandro-main-frozen-c1-both-high-20261018-210714"
OUT = ROOT / "docs/diagrams/gepa/examples/end_to_end_1125"
QUERY = "query:bibliographic_report:1125"
CASE = "CASE_ID_11837285372599973644"


def load(path: Path):
    return json.loads(path.read_text())


def section(text: str, name: str):
    suffix = text.split(name + "\n", 1)[1]
    # The analysis section has explanatory prose before its JSON object.
    start = suffix.index("{") if name == "SEPARATE TRAINING ARTIFACT ANALYSIS" else 0
    return json.JSONDecoder().raw_decode(suffix[start:])[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = {}
    sources = {}

    def source(relative):
        path = RUN / relative
        sources[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        return load(path)

    def write(name, value):
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2) + "\n"
        (OUT / name).write_text(text)
        files[name] = text
        return name

    proposal = source("proposals/050.json")
    records = [json.loads(line) for line in (RUN / "metric_evaluations.jsonl").read_text().splitlines()]
    matches = lambda digest: [r for r in records if r["query_id"] == QUERY and r["candidate_sha256"] == digest and r["evaluation_phase"] == "optimization"]
    parent_rows, child_rows = matches(proposal["parent_sha256"]), matches(proposal["candidate_sha256"])
    assert len(parent_rows) == len(child_rows) == 1
    parent_record, child_record = parent_rows[0], child_rows[0]
    parent = source(parent_record["trace_path"])
    child = source(child_record["trace_path"])
    events = parent["result"]["provenance"]["events"]
    search = events[1]["details"]
    inspection = events[2]["details"]
    comparison_start = events[3]["details"]
    comparison = events[5]["details"]
    assert search["tool"] == "search_lexical_candidates"
    assert inspection["tool"] == "get_candidate_study"
    assert search["result"][0]["study_id"] == parent["query"]["expected_study_id"]
    assert search["result"][0]["rank"] == 1
    assert comparison["input"] == comparison_start["input"]
    assert comparison_start["model_input_compaction"] is None
    assert parent["query"]["query_publication_id"] not in [p["publication_id"] for p in inspection["result"]["publications"]]

    feedback = section(proposal["reflection_input"], "TRAINING FEEDBACK")
    assert len(feedback) == 32 and feedback[1] == parent_record["reflection_feedback"]
    analyst = source("failure_analysis/050/report.json")
    transcript = source("failure_analysis/050/transcript.json")
    snapshot = source("failure_analysis/050/snapshot.json")
    forwarded = section(proposal["reflection_input"], "SEPARATE TRAINING ARTIFACT ANALYSIS")
    assert forwarded == analyst  # Main-agent pipeline: full report in this historical proposal.
    assert snapshot["shortlist"][3]["case_id"] == CASE
    assert "CASE_ID_" + str(int(hashlib.sha256(QUERY.encode()).hexdigest()[:16], 16)) == CASE
    reads = transcript["initial_reads"] + transcript["initial_evidence"] + [r for c in transcript["calls"] for r in c.get("read_results", [])]
    case_reads = [r for r in reads if r.get("artifact", "").startswith(CASE)]
    assert any(r.get("read_id") == "READ_16" and r["complete_section"] for r in case_reads)
    decisions = [json.loads(line) for line in (RUN / "proposal_decisions.jsonl").read_text().splitlines()]
    decisions = [d for d in decisions if d["candidate_sha256"] == proposal["candidate_sha256"]]
    assert len(decisions) == 1
    gate = decisions[0]
    pair = next(r for r in gate["paired_scores"] if r["example_id"] == parent_record["example_id"])
    assert pair["parent"] == pair["candidate"] == parent_record["score"] == child_record["score"] == 0
    result = source("gepa_result.json")
    assert result["best_idx"] == 4
    assert result["candidates"][4]["manager"] == proposal["proposed_prompt"]
    assert result["candidates"][4]["comparison"] == parent["comparison_prompt"] == child["comparison_prompt"]
    provenance = source("provenance_manifest.json")
    context = source("reflection_context.json")

    write("00_reference_wrapper.json", parent["query"])
    write("01_query_publication.json", events[0]["details"]["publication"])
    write("01_runtime_config_snapshot.json", {k: v for k, v in events[0]["details"].items() if k != "publication"})
    write("01_input_received_audit_event.json", events[0]["details"])
    # Preserve the old link; this is an audit event, not a raw model request.
    write("01_main_agent_input.json", events[0]["details"])
    write("01_main_agent_prompt.txt", parent["manager_prompt"])
    write("02_search_request.json", search["arguments"])
    write("02_search_result.json", search["result"])
    write("02_search_diagnostics.json", search["diagnostics"])
    write("02_all_runtime_events.json", events)
    write("03_inspection.json", inspection)
    write("04_comparison_request.json", comparison_start["arguments"])
    write("04_comparison_input.json", comparison_start["input"])
    write("04_comparison_prompt.txt", parent["comparison_prompt"])
    write("04_comparison_model_attempt.json", events[4]["details"])
    write("04_comparison_output.json", comparison["result"])
    write("04_comparison_call.json", {"start_event": events[3], "model_attempts": [events[4]], "completion_event": events[5]})
    continuation = []
    descriptions = [
        "Intervention search returns five studies: two were already seen and three are new. Eight distinct studies have now been disclosed. The full arguments, results and diagnostics are below.",
        "The main agent inspects study:63f483dbfaf0d46252d047a8. This is the second distinct inspected study, after the reference inspected in step 3. The full arguments and returned evidence are below.",
        "The agent requests lexical page 1 again. The runtime rejects this repeated page and returns no candidates; changing the rationale does not change the lexical query. The error and diagnostics are preserved below.",
        "Participant search returns five studies, all already disclosed. The unique disclosed-study count remains eight. The full arguments, results and diagnostics are below.",
        "The agent checks evidence coverage before its last search. This is the actual tool response at this moment, not the later final coverage snapshot. Missing requirements are advisory audit feedback.",
        "Outcome search returns five studies, all already disclosed. The main agent then returns its final decision in step 11. The full arguments, results and diagnostics are below.",
    ]
    for i, (event, description) in enumerate(zip(events[6:12], descriptions), 5):
        assert event["event_type"] == "tool_execution"
        name = write(f"04_runtime_event_{i + 1:02d}.json", event)
        continuation.append((str(i), event["details"]["tool"], description, [name]))
    write("05_final_decision_and_coverage.json", events[-1]["details"])
    write("06_metric_record.json", parent_record)
    write("06_gepa_case_feedback.json", parent_record["reflection_feedback"])
    write("06_gepa_evidence_excerpt_parsed.json", json.loads(parent_record["reflection_feedback"]["evidence_excerpt"]))
    write("07_analyst_snapshot.json", snapshot)
    write("07_analyst_transcript.json", transcript)
    write("07_analyst_case_reads.json", case_reads)
    write("07_analyst_report.json", analyst)
    write("07_analyst_report_forwarded.json", forwarded)
    # Prefixes reproduce each saved request's complete message history; final assistant answer excluded.
    for i, call in enumerate(transcript["calls"], 1):
        write(f"07_analyst_call_{i}_messages.json", transcript["messages"][:2 * i])
        write(f"07_analyst_call_{i}_response_and_reads.json", call)
        assert transcript["messages"][2 * i]["content"] == call["raw_response"]
    write("08_reflector_input.txt", proposal["reflection_input"])
    write("08_reflector_output.txt", proposal["raw_response"])
    write("08_reflector_proposal.json", {k: v for k, v in proposal.items() if k != "reflection_input"})
    write("08_replacement_main_agent_prompt.txt", proposal["proposed_prompt"])
    write("08_reflector_minibatch_feedback.json", feedback)
    write("09_acceptance_decision.json", gate)
    write("09_child_case_metric_record.json", child_record)
    write("09_child_case_runtime_events.json", child["result"]["provenance"]["events"])
    summary = source("optimization_summary.json")
    write("09_selection_summary.json", {
        "proposal_number": 50, "engine_iteration": gate["iteration"],
        "accepted_candidate_index": 4, "best_idx": result["best_idx"],
        "parent_case_score": parent_record["score"], "child_case_score": child_record["score"],
        "parent_decision": parent["result"]["decision"], "child_decision": child["result"]["decision"],
        "minibatch_parent_sum_utility": gate["parent_score"], "minibatch_child_sum_utility": gate["candidate_score"],
        "minibatch_fixed_ids": gate["fixed_ids"], "minibatch_regressed_ids": gate["regressed_ids"],
        "replay_parent_sum_utility": sum(gate["replay"]["parent_scores"]),
        "replay_child_sum_utility": sum(gate["replay"]["candidate_scores"]),
        "all_candidate_validation_utilities": result["val_aggregate_scores"],
        "selected_validation_metrics": summary["best_validation_class_metrics"],
        "interpretation": "Proposal 050 was admitted and selected overall, but this specific training case remained wrong. Selection validation is development data, not independent test evidence.",
    })
    write("role_settings_and_tool_contract.json", {
        "role_settings": {k: provenance[k] for k in (
            "task_model", "reflection_model", "reflection_reasoning_effort", "reflection_max_output_tokens",
            "analyst_reasoning_effort", "analyst_max_output_tokens", "gepa_version")},
        "tool_contract": context,
    })
    # Actual task trace is retained separately: its root query includes the reference answer and is not an LLM input.
    write("parent_trace_audit_only.json", parent)

    stages = [
        ("1", "Model input versus configuration", "Start with the publication object shown below. The task also receives its prompt, tool definitions and structured-output contract. Configuration controls comparison-tool availability, retry caps and search depth; these flags are not sent as one input JSON object. The configured 24-turn limit is additionally stated in the user message. The config snapshot and input_received event are audit records, not raw model requests. The reference answer is not supplied to the task agents.", ["01_query_publication.json", "01_main_agent_prompt.txt", "01_runtime_config_snapshot.json", "01_input_received_audit_event.json", "00_reference_wrapper.json"]),
        ("2", "search_lexical_candidates", "This JSON shows only the LLM-supplied tool arguments. The tool already has this case's query_profile, supplied by run_query; the LLM does not resend the publication. This actual call uses lexical search, which tokenizes the profile. Semantic search instead passes the same profile to vector_store.search, then asks Qdrant to use the stored vector identified by point_id(publication_id). Page 1 returns five studies and the reference ranks first. Rationale is audit text; retrieval scores are not confidence or utility.", ["02_search_request.json", "02_search_result.json", "02_search_diagnostics.json"]),
        ("3", "get_candidate_study", "get_candidate_study returns characteristics and available linked publications. Report 1124 is visible; incoming report 1125 is deliberately absent from the candidate list.", ["03_inspection.json"]),
        ("4", "compare_candidate_studies", "One complete comparison tool call: request, expanded evidence input, fixed C1 prompt, model attempt metadata and response are grouped here. The subagent returns best_study_id=null and marks population, sample size and design as conflicts. It has no search tools, reference label or main-agent conversation; full-text evidence is empty.", ["04_comparison_call.json", "04_comparison_request.json", "04_comparison_input.json", "04_comparison_prompt.txt", "04_comparison_model_attempt.json", "04_comparison_output.json"]),
        *continuation,
        ("11", "final_decision", "The main agent returns create_new. final_decision is the recorded terminal event name, not a callable tool function. Coverage is an audit warning, not a terminal-output veto. All runtime events are also available below.", ["05_final_decision_and_coverage.json", "02_all_runtime_events.json"]),
        ("12", "Evaluator returns score + feedback", "After the main agent finishes, the evaluator compares its decision with the dataset’s reference answer. Incorrect create_new scores 0; correct=+1, other wrong outcomes=-1. Numeric score goes to GEPA's selection logic. Reflection feedback includes automatic diagnosis and bounded, locally aliased evidence; the excerpt is a JSON string in the real payload.", ["06_metric_record.json", "06_gepa_case_feedback.json", "06_gepa_evidence_excerpt_parsed.json"]),
        ("13", "Analyst call 1: request evidence", "First analyst invocation: complete saved input messages, its response and the resulting artifact reads are grouped here. The snapshot supplies exact-parent training counts and six initial cases; this case is handle C4 / CASE_ID_11837285372599973644.", ["07_analyst_call_1_messages.json", "07_analyst_call_1_response_and_reads.json", "07_analyst_snapshot.json"]),
        ("14", "Analyst call 2: request more evidence", "Second analyst invocation: its request includes the conversation history and earlier read results. Its response requests additional evidence. The saved response and returned reads are available together below.", ["07_analyst_call_2_messages.json", "07_analyst_call_2_response_and_reads.json", "07_analyst_case_reads.json"]),
        ("15", "Analyst call 3: return report", "Third analyst invocation: complete input history, response and final report are grouped here. READ_16 is the complete comparison section; full-trace reads remain partial. The stored finding misattributes the comparison prompt's OUTPUT rule to the main prompt; completion does not certify correctness.", ["07_analyst_call_3_messages.json", "07_analyst_call_3_response_and_reads.json", "07_analyst_report.json", "07_analyst_transcript.json"]),
        ("16", "Reflector proposes a new prompt", "Exact saved request: tool contract/objective, fixed C1 comparison prompt, current main prompt, minibatch counts, analyst report and 32-case training feedback. This case is the second row. The reflector proposes changing the main prompt only; it has no interactive file-reading loop here.", ["08_reflector_input.txt", "07_analyst_report_forwarded.json", "08_reflector_minibatch_feedback.json", "08_reflector_output.txt", "08_reflector_proposal.json", "08_replacement_main_agent_prompt.txt"]),
        ("17", "GEPA tests the proposal", "The revision improves minibatch sum utility from 28 to 29 with one other case fixed, passes replay and becomes selected candidate C4. This example still scores 0 under the new prompt. Proposal 050, iteration 49 and selected candidate C4 are separate counters; analyst case handle C4 is unrelated.", ["09_selection_summary.json", "09_acceptance_decision.json", "09_child_case_metric_record.json", "09_child_case_runtime_events.json"]),
    ]
    # Give each call separate request, response and audit metadata files.
    # Search response envelopes are recovered from result + diagnostics, not
    # presented as saved provider HTTP envelopes.
    tool_events = [event for event in events if event.get("event_type") == "tool_execution"]
    for stage_index, event in enumerate(tool_events, 1):
        number, title, description, _ = stages[stage_index]
        details = event["details"]
        prefix = f"step_{int(number):02d}_{details['tool']}"
        response = details["result"]
        recovery = "Extracted directly from the saved tool result."
        if "diagnostics" in details:
            response = {
                key: value for key, value in details["diagnostics"].items()
                if key not in {"returned_study_count", "candidates"}
            } | {"candidates": details["result"]}
            recovery = "Tool response envelope reconstructed from saved result and diagnostics; audit-only returned_study_count is excluded. Not a provider HTTP response."
        is_comparison = details["tool"] == "compare_candidate_studies"
        producer = "LLM: Gemma comparison subagent" if is_comparison else "Program code: no LLM generates this response"
        request_name = write(prefix + "_request.json", details["arguments"])
        response_name = write(prefix + "_response.json", response)
        metadata = {
            "tool": details["tool"], "sequence": event["sequence"],
            "request_producer": "Main-agent LLM supplies the tool arguments.",
            "response_producer": producer, "response_provenance": recovery,
            "implicit_input": "The tool implementation already has the current query publication and runtime configuration; these are not repeated in the model-generated arguments.",
        }
        if "diagnostics" in details:
            metadata["diagnostics"] = details["diagnostics"]
        if is_comparison:
            metadata["model_attempt"] = events[4]["details"]
            metadata["start_sequence"] = events[3]["sequence"]
        metadata_name = write(prefix + "_metadata.json", metadata)
        supporting = ["04_comparison_input.json", "04_comparison_prompt.txt"] if is_comparison else []
        stages[stage_index] = (number, title, description,
                               [request_name, response_name, metadata_name, *supporting], producer)
        assert load(OUT / request_name) == details["arguments"]
        if "diagnostics" not in details:
            assert load(OUT / response_name) == details["result"]
        else:
            assert load(OUT / response_name)["candidates"] == details["result"]

    for i, call in enumerate(transcript["calls"], 1):
        index = 11 + i
        number, title, description, supporting = stages[index]
        prefix = f"step_{int(number):02d}_analyst"
        request_name = write(prefix + "_request.json", transcript["messages"][:2 * i])
        try:
            response = json.loads(call["raw_response"])
            response_encoding = "Parsed saved raw_response JSON; content unchanged."
        except json.JSONDecodeError:
            response = {"content": call["raw_response"]}
            response_encoding = "Saved raw_response text wrapped in a content field for JSON display."
        response_name = write(prefix + "_response.json", response)
        metadata_name = write(prefix + "_metadata.json", {
            "response_producer": "LLM: Gemma analyst", "response_provenance": response_encoding,
            "call": call["call"], "programmatic_artifact_read_results": call.get("read_results", []),
            "note": "Artifact read results are returned by program code after the analyst response; they are not generated evidence from the LLM.",
        })
        extra = [name for name in supporting if "messages" not in name and "response_and_reads" not in name]
        stages[index] = (number, title, description, [request_name, response_name, metadata_name, *extra], "LLM: Gemma analyst")

    number, title, description, supporting = stages[15]
    request_name = write("step_16_reflector_request.json", {"content": proposal["reflection_input"]})
    response_name = write("step_16_reflector_response.json", {"content": proposal["raw_response"]})
    metadata_name = write("step_16_reflector_metadata.json", {
        "response_producer": "LLM: Gemma reflector",
        "encoding": "Saved input and output text wrapped in content fields for JSON display; not full HTTP envelopes.",
    })
    stages[15] = (number, title, description, [request_name, response_name, metadata_name, *supporting], "LLM: Gemma reflector")
    write("step_11_main_agent_response.json", events[-1]["details"]["decision"])
    write("step_11_coverage_metadata.json", events[-1]["details"]["evidence_coverage"])
    number, title, description, _ = stages[10]
    stages[10] = (number, title, description,
                  ["step_11_main_agent_response.json", "step_11_coverage_metadata.json", "02_all_runtime_events.json"],
                  "Final decision: main-agent LLM. Coverage metadata: program code. This is a terminal output, not another tool call.")
    for index, origin in {
        0: "Initial input and configuration, not a tool call; the main agent's terminal response appears in step 11.",
        11: "Programmatic evaluation and feedback assembly; this is not an LLM call.",
        16: "GEPA evaluates the new prompt through further task-model calls; scores and acceptance checks are computed by program code. This step summarizes an evaluation stage, not one request/response call.",
    }.items():
        stages[index] = (*stages[index], origin)

    # Nine main-agent tool calls; comparison start/attempt/end form one call.
    assert [int(stage[0]) for stage in stages] == list(range(1, 18))
    calls = [event for event in events if event.get("event_type") == "tool_execution"]
    assert len(calls) == 9 and len(continuation) == 6
    assert [load(OUT / stage[3][0]) for stage in continuation] == events[6:12]
    build_viewer(stages, files)
    receipt = {
        "run": str(RUN.relative_to(ROOT)), "query_id": QUERY, "proposal_number": 50,
        "parent_sha256": proposal["parent_sha256"], "child_sha256": proposal["candidate_sha256"],
        "analyst_case_id": CASE, "analyst_handle": "C4", "feedback_index_zero_based": 1,
        "source_sha256": sources,
        "generated_sha256": {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest() for name in [*files, "index.html"]},
        "checks": ["One parent and child ordinary-training observation for the query", "Same case in runtime, feedback row 1 and analyst shortlist C4", "Complete comparison read READ_16", "All three analyst request histories match saved response boundaries", "Forwarded main-agent analyst report equals saved report", "Gate links exact proposal hash and leaves case score 0", "Selected candidate 4 equals proposal 050; comparison prompt unchanged"],
        "scope": "Offline extraction from saved content. JSON whitespace reformatted; saved text fields unchanged. No new model calls. Credentials and full HTTP envelopes are not present. Source line numbers in the guide point to current code, not proof of historical source identity.",
    }
    (OUT / "extraction_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Extracted {len(files)} payload files and offline viewer to {OUT}")
    print("Verified:", "; ".join(receipt["checks"]))


def build_viewer(stages, files):
    data = json.dumps({"stages": stages, "files": files}, ensure_ascii=False).replace("<", "\\u003c")
    page = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>One real case through matcher and GEPA</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f7fb;color:#182c43;font:15px system-ui,sans-serif}header{background:#132c46;color:white;padding:22px 30px}h1{font-size:25px;margin:4px 0 8px}header p{font-size:13px;line-height:1.6;margin:0;color:#d5e3f2}a{color:#2465a9}header a{color:#b8dcff}main{display:grid;grid-template-columns:260px minmax(0,1fr);min-height:calc(100vh - 142px)}nav{background:white;padding:18px;border-right:1px solid #dce3ed}nav button{display:block;width:100%;padding:13px 10px;margin:3px 0;border:0;border-radius:7px;background:transparent;text-align:left;color:#304b66;font:inherit;font-size:13px;cursor:pointer}nav button.active{background:#e3efff;color:#164c93;font-weight:650}article{padding:25px;min-width:0}h2{margin:0 0 10px;font-size:22px}#description{line-height:1.6;font-size:14px;max-width:1050px;margin-bottom:22px}.legend{font-size:12px;color:#60738b;margin:20px 7px;line-height:1.7}.controls{display:flex;gap:9px;align-items:center;flex-wrap:wrap;margin:14px 0}select,input,button.download{border:1px solid #bccbdc;border-radius:5px;padding:9px;background:white;color:#18334d;font:inherit;font-size:12px}select{max-width:100%}button.download{cursor:pointer}#count{font-size:12px;color:#657b93}pre{padding:20px;margin:0;border:1px solid #d7e1ed;background:white;border-radius:8px;white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.6 ui-monospace,Menlo,monospace;max-height:65vh;overflow:auto}#filename{font-size:12px;color:#526b86}.notice{background:#fff6df;border-left:3px solid #c78b20;padding:10px 14px;font-size:12px;line-height:1.5;margin-top:18px}@media(max-width:750px){main{display:block}nav{display:flex;overflow:auto;padding:8px}nav button{min-width:145px}.legend{display:none}article{padding:16px}header{padding:18px}h1{font-size:21px}pre{max-height:60vh}}
nav button, h2{color:#111}nav button.active{background:#edf0f3;color:#111}nav button.important, h2.important{color:#17663b}nav button.important.active{background:#e5f3e9;color:#17663b}.call-key{display:block;font-size:10px;font-weight:650;margin-top:4px}.timeline-key{font-size:12px;line-height:1.6;margin:0 0 18px;color:#111}.timeline-key span{color:#17663b;font-weight:650}
</style></head><body>
<header><h1>One real case: publication 1125 → GEPA proposal 050</h1><p>1977 penfluridol paper · Original multi-candidate comparison · Training only · Saved Gemma execution, no new inference.<br><a href="README.md">Read the guided walkthrough</a> · <a href="../../index.html">Back to architecture diagrams</a></p></header>
<main><nav id="steps" aria-label="Data-flow stages"></nav><article><h2 id="heading"></h2><div id="description"></div><div class="controls"><label for="variant">Payload</label><select id="variant"></select><button class="download" id="download">Download exact file</button><span id="count"></span></div><p id="filename"></p><pre id="payload" tabindex="0"></pre><div class="notice">Recorded payload content and audit metadata are different. The reference label never goes to the task agents. Analyst/reflector may see training labels. A complete read or accepted proposal does not prove the explanation is correct.</div></article></main>
<script id="data" type="application/json">__DATA__</script><script>
const data=JSON.parse(document.getElementById('data').textContent);let stage=0;const select=document.getElementById('variant');const important=new Set(['2','3','4']);const producer=document.createElement('p');producer.id='producer';producer.style.cssText='padding:12px 14px;background:#eef3f8;border-left:3px solid #526b86;font-size:13px;font-weight:600;line-height:1.5';document.getElementById('description').before(producer);const key=document.createElement('p');key.className='timeline-key';key.innerHTML='<span>Green: key calls</span> · Black: other steps. Each call has its own numbered step with its request, response and metadata. Choose Request or Response for each call; metadata is separate. The response producer is labeled below. All recorded calls remain in order.';document.querySelector('main').prepend(key);key.style.gridColumn='1 / -1';key.style.padding='12px 18px';key.style.margin='0';
function showPayload(){const name=select.value,text=data.files[name];document.getElementById('payload').textContent=text;document.getElementById('payload').scrollTop=0;document.getElementById('filename').textContent=name;document.getElementById('count').textContent=text.length.toLocaleString()+' characters · no viewer truncation'}
function showStage(index){stage=index;const s=data.stages[index];document.getElementById('heading').textContent=s[0]+' · '+s[1];document.getElementById('heading').classList.toggle('important',important.has(s[0]));document.getElementById('description').textContent=s[2];producer.textContent=s[4];select.replaceChildren(...s[3].map(name=>{const o=document.createElement('option');o.value=name;const kind=name.endsWith('_request.json')?'Request':name.endsWith('_response.json')?'Response':name.endsWith('_metadata.json')?'Metadata (program code / audit)':'Supporting information';o.textContent=kind+' · '+name;return o}));document.querySelectorAll('nav button').forEach((b,i)=>b.classList.toggle('active',i===index));showPayload()}
data.stages.forEach((s,i)=>{const b=document.createElement('button');b.textContent=s[0]+'. '+s[1];if(important.has(s[0])){b.classList.add('important');const badge=document.createElement('span');badge.className='call-key';badge.textContent='Key call';b.appendChild(badge)}b.onclick=()=>showStage(i);document.getElementById('steps').appendChild(b)});select.onchange=showPayload;document.getElementById('download').onclick=()=>{const a=document.createElement('a');a.href=select.value;a.download=select.value;a.click()};showStage(0);
</script></body></html>'''.replace("__DATA__", data)
    (OUT / "index.html").write_text(page)


if __name__ == "__main__":
    main()
