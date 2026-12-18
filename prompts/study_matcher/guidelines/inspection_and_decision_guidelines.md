# Inspection and Decision Guidelines and Edge Cases

Use these guidelines with the task definition and the tools actually available. Examples illustrate evidence handling, not reusable answers or additional tool capabilities. When sources disagree or an example leaves identity unresolved, do not invent a resolution.

## Revisit visible candidates and complete inspection/comparison

### Guideline

Before creating a new study, review the candidates and tool responses already visible in this conversation. If a plausible candidate has only appeared in a search result, inspect its evidence. If it has been inspected but its identity remains unresolved, request its comparison before rejecting it. A negative result with insufficient evidence does not establish a different study. Different report topics or outcomes alone do not establish different study identity. If you override a comparison, identify the specific evidence in the conversation that justifies the different conclusion.

### Boundary

Do not inspect every irrelevant hit or impose an unconditional comparator veto. An override needs attributable evidence. Use the existing conversation; no persistent candidate-state store is assumed.

### Examples

1. After rejecting one candidate, the agent inspected another plausible candidate but never compared it. An earlier rejection does not resolve the newly inspected candidate.

2. A comparison returned false with insufficient_evidence=true. The main agent later described it as a non-match. Preserve the distinction between unresolved identity and affirmative evidence of different studies.

3. Reports concerned different biomarkers. The agent inspected the candidate but did not compare it. Different outcomes can be measured in one recruited cohort; inspect study identity rather than rejecting on the outcome topic alone.

4. The candidate characteristics listed two depot antipsychotic interventions, but the main-agent rationale described a different medication. Re-read the returned intervention fields before using a remembered impression to reject the candidate.

## Recover from tool errors without wasting the remaining steps

### Guideline

Copy candidate identifiers exactly from observed results. On an unknown-ID or invalid-tool error, correct the request from available evidence before retrying. Do not repeat a request that failed for the same unchanged reason. Reserve capacity to return the required structured decision.

### Boundary

Use only exposed tools and valid schema fields. Wording cannot restore a network outage or guarantee structured output. Avoid turning an execution error into clinical evidence.

### Examples

1. Repeated verification requests used an undiscovered study identifier and exhausted the main-agent step budget. Correct the identifier from observed search results rather than repeating the same invalid request.

2. A final assignment used an undiscovered study identifier and was rejected by the runtime. Use an exact identifier from observed results in the structured decision.

## Limit a comparison conclusion to the candidate actually assessed

### Guideline

A comparison answers whether this publication belongs to the particular candidate examined. A negative result does not eliminate other visible candidates. Before creating a new study, identify whether another already-disclosed candidate remains plausible and unresolved, and inspect it when needed. Before accepting a positive result, check that its rationale establishes study identity rather than only shared topic or a speculative relationship; resolve a material competing candidate if one remains. Do not repeatedly inspect a rejected alternative in place of examining the unresolved one.

### Boundary

Do not require redundant comparison of every hit or endless searching after a well-supported match. Revisit a material unresolved alternative; apply each result only to its assessed candidate.

### Examples

1. The reference was visible at rank two, but the agent examined another candidate and stopped. A negative assessment of that alternative cannot eliminate the uninspected visible candidate.

2. The agent inspected one candidate, then compared another candidate twice without comparing the first. Repeating an assessment without new evidence does not resolve an outstanding alternative.

3. A reference candidate was already visible at rank one while other candidates received attention. Before concluding no match, revisit plausible visible candidates rather than assuming inspected alternatives cover the result list.
