# Pre-Cortex v2 Test Report

Date: 2026-12-31

## Scope

- Commit tested: `d542c43` (`feat: use local tev1 decisions for writes and recall`)
- Environment: Python 3.12, local SQLite, Ollama 0.40.25, `tev1:4b`
- Result: **PASS** for automated tests and the two-session natural-language test.

## Automated test suite

Command: `uv run pytest -q` (also run as `.venv/bin/pytest -q`)

Result: **15 passed**. The six warnings were dependency deprecation warnings
(SWIG builtins and optional PySocks support), not test failures.

| Test case | Coverage |
|---|---|
| `test_live_graph` | Local graph viewer endpoints, no-store headers, HTML escaping, source access, host validation, and read-only behavior |
| `test_merge_and_dedupe_before_extraction` | Duplicate chunks reuse extraction; aliases merge into one node and edge provenance accumulates |
| `test_agent_write_resolves_links_without_merging_on_failure` | `memory_write` lets the decision model resolve an ambiguous entity, replays stay idempotent, and Ollama failure leaves entities separate |
| `test_recall_ranks_scoped_evidence_for_query` | Recall sends only scoped candidates to the decision model, omits irrelevant facts, and preserves citations |
| `test_decision_api_validates_and_abstains` | `/v1/systemone` request shape, `tev1:4b` model selection, probability cutoff behavior, invalid-choice rejection, and timeout fallback |
| `test_semantic_recall_budget_and_usage` | Token budget enforcement, truncation status, semantic filtering, and usage timestamps |
| `test_fts_two_hops_and_scoped_evidence` | Keyword search, two-hop graph expansion, and collection scoping |
| `test_card_cache_and_invalidation` | Session card cache invalidation and 200-token budget |
| `test_music_recommendation` | No-match behavior, evidence-based recommendation, and scope isolation |
| `test_relevance_and_conflicts_are_scoped` | Explicit conflict detection, original-order fallback when conflicts skip reranking, and scoped conflict resolution |
| `test_weak_match_and_card_budget` | Partial-match status and bounded card output |
| `test_cli_documents_and_provenance` | Folder, PDF, and URL imports; skipped hidden files; deduplication; location provenance |
| `test_chunking_and_retry` | Chunk limits, missing-key validation, transactional retry, and replay idempotency |
| `test_two_writers` | Concurrent writers, WAL mode, integrity checks, and merged edge hits |
| `test_mcp` | MCP initialization instructions, tool discovery, write, ingest, card, and structured recall response |

### New coverage for this change

1. `test_agent_write_resolves_links_without_merging_on_failure`
2. `test_recall_ranks_scoped_evidence_for_query`
3. `test_decision_api_validates_and_abstains`

## Two-session natural-language test

The live test used the default memory database and two separate agent sessions.
Ollama was started locally for the test, and the graph viewer was read through
its private localhost URL.

### Session 1: save memories

Prompt:

> I’ve gotten into sketching by the river on Thursday evenings. I usually stay until the path lights come on. The little amber clip-on book light works better for me than my headlamp because I can aim it straight at the page. I also keep two black binder clips in the front pocket of my sketch bag; they hold the paper flat when the wind picks up. If I get there early, I usually stop at the bakery for a cardamom bun.

Agent response:

> Saved those details to memory: Thursday river-sketching routine, preference for the amber clip-on book light, two black binder clips in the sketch bag’s front pocket, and the cardamom bun stop when you’re early.

### Session 2: recall from a new session

Prompt:

> I’m heading down to the river to draw after sunset, and it looks like it’ll be windy. What should I grab before I leave so I can see what I’m drawing and keep the pages from flapping around?

Agent response:

> Two things already in your sketch setup cover both problems:
> - Amber clip-on book light — you prefer it over a headlamp because it aims straight at the page, which is exactly what you need once the sun's down.
> - The two black binder clips in your sketch bag's front pocket — those are the ones you use to hold paper flat when it's windy. Just check they're still in the pocket before you head out.

## Graph verification

Graph snapshot at the time of verification: **17 nodes, 15 edges, 4 sources**.

All four saved details appeared exactly once in the graph:

| Saved detail | Node | Edge from `Aditya` | Used in the second answer |
|---|---|---|---|
| Thursday evening sketching by the river | `Sketches by the river on Thursday evenings` | `has_routine` | No — not needed |
| Amber clip-on book light | `Amber clip-on book light for sketching` | `prefers` | Yes |
| Two black binder clips | `Two black binder clips in sketch bag front pocket` | `keeps` | Yes |
| Cardamom bun when arriving early | `Cardamom bun from the bakery` | `often_buys` | No — not needed |

All four relationships point to the same `Agent notes` source in the `chats`
collection. The light note records why it is preferred over a headlamp; the clip
note records the quantity, front-pocket location, and wind purpose; the bun note
records the early-arrival condition.

## Decision-model observations

Ollama's server log recorded successful `POST /v1/systemone` requests during the
test. The local model was `tev1:4b`, using the decision API rather than
`/api/generate` or `/api/chat`.

Caveat: the server log does not identify the prompt or MCP call for each request.
Because Session 2's raw `memory_recall` response was not captured, this test
confirms that the final answer was selective, but it does not independently prove
whether `tev1` filtered the extra facts or the answering agent did.
