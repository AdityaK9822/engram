# Pre-Cortex — a persistent knowledge system for an AI agent

Plan drafted 2026-12-20. Initial implementation built 2026-12-27. See
[README.md](README.md) for setup, usage and current limits.
v2 (2026-12-20): expanded from "agent chat memory" to a **generic personal knowledge
system** (NotebookLM-like): two ingestion paths — chat/sessions AND uploaded files,
documents, web links — into one graph.
(Note: the old APRIL v1 master plan that previously occupied this path was moved
to `~/.opencode/plan-april-v1`, unchanged, to free the directory name.)

## 1. The Idea

### Problem
An AI agent forgets everything between sessions. Re-reading full chat history to restore
context burns thousands of tokens every session, and most of it is irrelevant to the current task.

### Goal
A personal knowledge system for any AI agent that:
- **Remembers everything** the user says — projects, preferences, decisions, people, facts
- **Holds arbitrary uploaded knowledge** — files, documents, web links (like NotebookLM):
  "my room", a database's prior documentation, anything the user feeds it
- **Persists across sessions** on disk, not in context
- **Burns ~zero tokens for recall**: the agent queries it like a private websearch —
  on demand, and only the relevant slice comes back
- **Retrieves only what's needed**: a bounded, relevant subgraph — not a log dump

### Two inputs, one pipeline, one graph
```
IN 1: chat/sessions            IN 2: uploads (files, docs, URLs)
  memory_write() / ingest()      pre-cortex add <file|url|folder>
  transcript chunks              fetch (URL) or parse (md/txt/pdf) → chunk
          │                            │
          └──────────┬─────────────────┘
                     ▼
      same extraction: (entity, relation, entity) triples
                     ▼
      ONE SQLite graph (nodes, edges, sources) with
      collection tags ("my-room", "chats", "db-docs")
                     ▼
      same retrieval: memory_recall(query, scope=...)
      — the agent's private "websearch" over its own knowledge
```
Cross-collection links are the payoff of one graph: a fact from "my room" notes can
connect to "my ESP32 project" facts when they share a concept node.

### Core principle: the token ledger
Spend tokens once at write time, spend ~zero at read time.

| Phase | Token cost | When |
|---|---|---|
| Ingest — extract facts/triples from what the user says | Small, one-time, cheap model | Mid-chat (agent-authored) + session end (batch) |
| Index — parse + chunk + extract an uploaded file/URL | Small, one-time, cheap model | Only when the user runs `pre-cortex add` |
| Identity card — who the user is, active projects, standing prefs, open threads | ~200 tokens, constant regardless of history size | Session start only |
| Recall — pull only facts relevant to the current query | ~300–1000 tokens, bounded | On demand |

Nothing ever re-reads raw history. The graph is the memory; text is only provenance attached to nodes.

### Design decisions (agreed with user)
- **Build custom** — not mem0/Letta (we want control over the token budget and merge logic)
- **Host**: any AI agent with a stdio MCP client, memory persists in a local file
- **Write-time cost approved**: cheap hosted model (Gemini flash / haiku class) for batch extraction
- **One unified graph + collection tags** (not separate NotebookLM-style notebooks) — cross-links
  between collections beat isolation; `recall` takes an optional scope filter (v2 decision)
- **v1 input formats: md/txt, PDF, web URLs** (v2 decision) — docx/html/OCR deferred

### What we deliberately skip
- No graph database server (Neo4j/FalkorDB) — SQLite is plenty at personal scale
- No clustering/Louvain/community analysis — retrieval needs vector seeds + hops, not communities
- No background summarizer/deletion jobs — merge-on-write + lazy decay via `last_used`
- No per-message auto-extraction hook — agent-authored writes mid-chat + one batch ingest at session end

---

## 2. The Implementation

### 2.1 Stack

| Layer | Choice | Rationale |
|---|---|---|
| Language | Python 3.12+, `uv` project | Single language, matches existing tooling |
| Runtime | stdio MCP server (`fastmcp`) | Any MCP-compatible agent can use it without a network service |
| Graph view | `uv run pre-cortex graph` | Optional read-only local browser viewer for nodes, relationships and source text |
| Storage | SQLite (stdlib), WAL mode, one file `~/.pre-cortex/memory.db` | Zero-dep, survives restarts, trivial at 10³–10⁴ nodes |
| Vector search | `sqlite-vec` extension in the same file | ANN in the DB we already own; ms-fast at this scale |
| Embeddings | `fastembed` (ONNX MiniLM-L6, local) | Free, offline, deterministic; ~90MB one-time download |
| Keyword fallback | SQLite FTS5 (built in) | Catches rare terms the embedding model misses |
| Upload parsing | `trafilatura` (URL→text) + `pymupdf` (PDF→text); md/txt read directly | The NotebookLM-style "add sources" path; both are import-only libs, no services |
| Extraction LLM | Cheap hosted model (Gemini flash / haiku class), env key | Called by `memory_ingest` AND the upload indexer; ~10-line provider adapter |
| Testing | `pytest`, one file, ~10 asserts | Golden paths: merge, dedupe, bounded recall |
| Integration | `[project.scripts]` entry point + `opencode.json` MCP registration + 3 lines in AGENTS.md | `uv run pre-cortex` is the whole install |

**Total dependencies: `fastmcp`, `sqlite-vec`, `fastembed`, `trafilatura`, `pymupdf`, + one extraction SDK. Six packages, no daemons.**

Consequences:
- Agent sessions can run separate server processes. SQLite WAL supports concurrent readers and serializes writes.
- `fastembed` model downloads once to `~/.cache`; after that the server is fully offline except extraction calls.

### 2.2 Data model

```sql
nodes(
  id TEXT PRIMARY KEY,        -- canonical slug, e.g. "person/aditya", "project/axiom"
  type TEXT,                  -- person | project | preference | fact | event | tool | concept
  label TEXT,                 -- display name
  summary TEXT,               -- one-line LLM-maintained description
  embedding BLOB,             -- fastembed vector of label+summary
  importance REAL,            -- manual + frequency-driven weight
  last_used REAL,             -- bumped on every recall hit → implicit decay signal
  created REAL
);

edges(
  src TEXT, rel TEXT, dst TEXT,
  confidence REAL,            -- grows with repetition (hits), capped
  hits INTEGER,
  last_used REAL,
  PRIMARY KEY (src, rel, dst)
);

sources(
  hash TEXT PRIMARY KEY,      -- content hash → re-ingesting the same text is a no-op
  origin TEXT,                -- chat | file | url
  title TEXT,                 -- human-readable label ("Room notes", "wiki.example.com")
  location TEXT,              -- file path or URL (empty for chat)
  collection TEXT,            -- tag: "chats", "my-room", "db-docs", ... (scope filter key)
  text TEXT, created REAL
);

node_sources(node_id TEXT, source_hash TEXT);   -- provenance: fact → where it was said

meta(key TEXT PRIMARY KEY, value TEXT);         -- identity card + dirty flag live here
```

Long documents are chunked before extraction (like graphify's chunks); each chunk is a
`sources` row with the same `location`+`collection`, so chunk provenance collapses to the
parent document at render time.

### 2.3 MCP tools (the agent's entire interface)

| Tool | Cost | Purpose |
|---|---|---|
| `memory_card()` | ≤200 tok | Session start: collection names, grouped examples of chat topics and selected personal facts |
| `memory_recall(query, budget=800, scope=None)` | bounded | Search scoped vectors and keywords, expand up to two hops and return `{status, facts, truncated}` with citations. |
| `memory_write(triples)` | ~0 extra | Agent emits notable facts mid-conversation itself — no separate API call |
| `memory_ingest(text)` | cheap LLM, batch | Session-end extraction via cheap model; hash-dedupe makes re-ingest free |
| *(CLI, not MCP)* `pre-cortex add <file\|url\|folder> [--collection X]` | cheap LLM, batch | The second input path: parse (trafilatura/pymupdf) → chunk → extract → merge into graph with the given collection tag |

### 2.4 Write path (shared by both inputs)
1. Hash incoming text (chat chunk or parsed document chunk) → skip if seen (dedupe)
2. Extract `(entity, relation, entity)` triples + importance + summary (agent-authored or cheap model)
3. Canonicalize entities: exact-id match first, then cosine similarity > 0.85 → **merge into existing node**, never duplicate
4. Upsert edge; repeated triple → `hits += 1`, confidence grows (repetition strengthens memory)
5. Attach source hash (with origin/title/collection) to touched nodes (provenance)

### 2.5 Read path
1. Embed query → vector top-k seeds (+ FTS5 keyword union); `scope` filter, if given, restricts seeds to that collection
2. BFS 1–2 hops from seeds. Skip expansion through an incidental person node so unrelated belongings stay out of the results.
3. Render `(label) -rel-> (label)` lines + node summaries + best source snippet **with citation** ("from Room notes", "from wiki.example.com")
4. Stop at token budget — irrelevant memories never leave the disk
5. Bump `last_used` on returned nodes/edges (this is the decay signal, free)
6. Report `strong`, `partial`, `no_match` or `conflict`. Relevance comes from the query match, independently of how often an edge was recorded. Flag truncated results separately.

### 2.6 Identity card
- Group chat topics by entity type, list collection names and reserve space for high-priority chat facts.
- Cache in `meta` and invalidate on new chat or collection links.
- MCP server instructions request `memory_card()` once per session and `memory_recall()` before personalized answers, including topics absent from the card. Clients control tool invocation.

### 2.7 Repository layout
```
pre-cortex/
  pyproject.toml
  src/pre_cortex/
    db.py         # schema, WAL, vec extension load, canonicalization/merge
    parse.py      # URL fetch (trafilatura), PDF (pymupdf), md/txt; chunking
    extract.py    # triple extraction adapter (agent JSON / cheap-model call)
    retrieve.py   # embed → seeds (+scope) → BFS → budgeted render with citations
    card.py       # identity card build/cache
    graph.py      # private local graph viewer with bundled HTML, CSS and JS
    server.py     # fastmcp tool definitions
    cli.py        # `pre-cortex add <file|url|folder> [--collection X]`
  tests/test_memory.py
```

### 2.8 Integration
1. Register in `opencode.json`: MCP server command `uv run pre-cortex` (serves the MCP tools)
2. Allow `pre-cortex_memory_write` in OpenCode's Plan agent permissions. Follow `AGENTS.md` for local writes in Plan and Build modes, recall, and user-approved hosted ingestion.
3. Upload path is direct CLI: `uv run pre-cortex add ~/notes/room.md --collection my-room`
4. Nothing else — the agent's own loop drives everything

### 2.9 Verification (test asserts)
- Ingest two overlapping chat chunks → merged, no duplicate nodes
- Re-ingest identical text → no-op (hash hit)
- `memory_recall` returns the correct node for a paraphrased query, within budget
- `memory_recall(scope="my-room")` returns only nodes sourced from that collection
- `pre-cortex add` on a small md file + a fake URL fixture → nodes created with origin/title/collection set; re-add → no-op
- Repeated triple → confidence/hits increase, no duplicate edge
- Concurrent-ish writes (two server instances) don't corrupt (WAL)

### 2.10 Build order
1. `db.py` + schema (incl. collections) + dedupe/merge core + tests
2. `retrieve.py` (embed + BFS + budget + scope) + tests
3. `server.py` with `memory_write` / `memory_recall` / `memory_card` (fully offline, no LLM yet)
4. `extract.py` cheap-model adapter + `memory_ingest`
5. `parse.py` + `cli.py` (`pre-cortex add` for md/txt → URL → PDF)
6. Wire into OpenCode + AGENTS.md, index a real corpus (room notes, a doc set), use for a week, tune merge threshold and budget

### Risks / known limits
- **Entity merge threshold (0.85 cosine)** is the make-or-break knob — too loose merges distinct concepts, too tight fragments the graph. Tune with real usage (step 6).
- **Extraction quality** depends on the cheap model; agent-authored `memory_write` is the safety net for anything it misses.
- **fastembed model download** (~90MB) happens once on first run; after that the server is fully offline except extraction/parse calls.
- **Large uploads** (hundreds of PDFs) are a batch extraction cost, not a runtime cost — indexing is offline and one-time; recall stays flat regardless of corpus size.
- **No deletion story in v1** — removing a wrong source means a `pre-cortex remove <hash>` that deletes its nodes-without-other-sources (deferred; name it now so the schema supports it: it already does, via `node_sources`).

### Extraction provider
The initial implementation uses Gemini 3.1 Flash-Lite via `GEMINI_API_KEY`.
