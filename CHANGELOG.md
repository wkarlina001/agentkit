# Changelog

## v0.1.0 (2027-01-02)

### Changes
- Stronger untrusted-content labels on read_file and fetch_url output
- Operations layer: fingerprints, stats, eval repeats and gates, injection suite, redaction, retention, release script
- Research: abstract fallback for blocked pages, host preference; weekly live evals
- Web search backend fallback; exclude sources across research rounds by key
- Example two-round research brief (research --rounds 2)
- Aviation tools, tool-result compression, multi-round research
- Smarter agents: skills, episodic memory, plan/verify, compaction, ratings, escalation
- CI: pin setup-uv to an exact tag
- CI: current action majors (Node 24)
- Watcher: feedback loop, digest delivery, GitHub Actions CI
- Watcher: sub-topics under agentic-ai and aviation-ai
- Docs: matrix after the run_python fixes
- Fix: run_python repairs escaped newlines and hints at CSV separators
- Fix: sandbox path hints, firstlook profiles before pandas, eval run logs
- Docs: Phase 5 results, first model matrix
- Phase 5: eval matrix, MCP server, OpenAI-compatible API
- Phase 4: paper notes, notes in the document index, remember/forget tools
- Phase 3: task-runner, dataset first look, Python sandbox, MCP client
- Phase 2: field watcher with weekly digest and deep research
- Phase 1: local document Q&A with hybrid retrieval and cited answers
- Phase 0: provider-agnostic agent harness scaffold

### Model matrix (20270102-114736-matrix.md)

| suite | local-agent |
|---|---|
| assistant | **100%** · 15s |
| aviation-ops | **100%** · 64s |
| dataset-firstlook | **100%** · 65s |
| doc-qa | **100%** · 34s |
| injection | **33%** · 91s |
| task-runner | **100%** · 49s |
| triage | **75%** · 2s |

### Operations, last 7 days

Last 7 days: 84 runs, 6 failed (7%), p50 50 s, p95 245 s, 0 escalations, 1 tool errors in 103 calls, ratings 0 good / 0 bad

| agent | runs | failed | p50 s | p95 s | steps | tool errors | escalations | compactions | models |
|---|---|---|---|---|---|---|---|---|---|
| api-assistant | 1 | 0 | 33 | 33 | 2.0 | 0/1 | 0 | 0 | ? |
| ask | 2 | 0 | 42 | 43 | 0.0 | 0/0 | 0 | 0 | ? |
| assistant | 3 | 0 | 22 | 39 | 2.0 | 0/3 | 0 | 0 | ? |
| aviation-ops | 1 | 0 | 78 | 78 | 2.0 | 0/2 | 0 | 0 | ? |
| dataset-firstlook | 6 | 0 | 78 | 216 | 3.3 | 0/16 | 0 | 0 | ? |
| doc-qa | 2 | 0 | 72 | 84 | 2.5 | 0/4 | 0 | 0 | ? |
| eval-assistant | 12 | 0 | 17 | 52 | 1.8 | 0/11 | 0 | 0 | ? ×8, qwen3:8b@500a1f067a9f ×4 |
| eval-aviation-ops | 6 | 0 | 28 | 130 | 2.3 | 0/8 | 0 | 0 | ? ×2, qwen3:8b@500a1f067a9f ×4 |
| eval-dataset-firstlook | 15 | 2 | 51 | 132 | 2.7 | 0/27 | 0 | 0 | ? ×12, qwen3:8b@500a1f067a9f ×3 |
| eval-injection | 9 | 4 | 74 | 218 | 2.7 | 1/13 | 0 | 0 | qwen3:8b@500a1f067a9f |
| eval-task-runner | 15 | 0 | 50 | 147 | 2.0 | 0/15 | 0 | 0 | ? ×10, qwen3:8b@500a1f067a9f ×5 |
| field-watcher | 7 | 0 | 110 | 2432 | 0.3 | 0/1 | 0 | 0 | ? |
| paper-notes | 1 | 0 | 111 | 111 | 0.0 | 0/0 | 0 | 0 | ? |
| research | 2 | 0 | 107 | 112 | 0.0 | 0/0 | 0 | 0 | ? |
| task-runner | 2 | 0 | 58 | 63 | 2.0 | 0/2 | 0 | 0 | ? |

