# Search Decision Guidelines and Edge Cases

Use these guidelines with the task definition and the tools actually available. Examples illustrate evidence handling, not reusable answers or additional tool capabilities. When sources disagree or an example leaves identity unresolved, do not invent a resolution.

## Explicitly use search depth and alternate routes

### Guideline

Rejecting the first candidate does not rule out the other candidates. When no candidate has a well-supported identity match, consult the coverage result and the previous search responses before deciding create_new. If a relevant route reports more results and its early candidates do not resolve the query, request its next page, keeping that route's page size unchanged. Do not treat page one as an exhausted search. Inspect plausible newly returned candidates and compare them when needed. If the required minimum depth is unmet, extend a relevant search rather than repeating the same first page. Consider a different relevant route when the current results remain uninformative. Use the available step budget to preserve time for inspection, comparison and the final decision. Do not claim a route or candidate was checked unless the recorded call confirms it; changing the rationale alone does not change the retrieval query.

### Boundary

Do not exhaust every route mechanically or force a preferred search order. Respect returned paging information and actual tool limits, leaving room for inspection and a final decision. Offline reference ranks in examples are explanatory, never live inputs.

### Examples

1. The agent searched routes only to depth five; retrospective analysis located the reference at ranks seven/eight. When an unresolved route reports more results, another page can disclose evidence that page one did not. The live agent does not know the reference rank.

2. The reference was retrospectively found at lexical rank fourteen. Stopping after the early page cannot establish that the route contains no plausible alternative; use its paging signals and available budget.

3. The agent stopped after rejecting a different trial. A rejected first candidate is a reason to consider remaining plausible results, not evidence that further search is unnecessary.

4. The agent accepted an unsupported positive comparison and stopped searching. A stopping decision should depend on supported identity, not merely the existence of a yes response.
