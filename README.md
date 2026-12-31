# Pre-Cortex

Pre-Cortex is a persistent local knowledge graph for any AI agent. Chat memories and
document imports share one SQLite database. See the [implementation plan](pre-cortex.md).

```sh
uv sync --frozen
uv run pre-cortex           # MCP over stdin/stdout
uv run pre-cortex graph     # interactive local memory viewer
uv run pytest -q            # temporary databases, simulated Gemini and URL fetch
```

Use Python 3.12 with SQLite extension loading and FTS5 enabled. The first embedding
or token count downloads MiniLM (~90 MB) to `~/.cache/pre-cortex`. Subsequent
writes, recall and card generation run locally. For a separate database set
`PRE_CORTEX_DB` to a file path before starting the server or CLI.

## Explore your memory

Run `uv run pre-cortex graph` to open the live viewer, or add `--no-open` to print
the private URL. Search for a memory, select a node to follow its relationships,
or open a source to read the original stored text. **Refresh** reads new writes
from SQLite. Drag the canvas to pan, scroll to zoom, and use **Fit** to reset.

The viewer only listens on `127.0.0.1`. Anyone with the URL on this machine
can read your memories while it runs. Keep the URL private and press Ctrl+C
in the terminal to stop the viewer. No graph export or hosted API is required.

## Connect an AI agent

Register `pre-cortex` as a stdio MCP server in your agent's settings. For clients
that use `mcpServers`, replace the example path with your checkout:

```json
{
  "mcpServers": {
    "pre-cortex": {
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/pre-cortex", "--frozen", "pre-cortex"]
    }
  }
}
```

### How agents discover memories

Pre-Cortex sends instructions during MCP initialization. They ask the agent to call
`memory_card()` once per session and search **before** making a personalized
recommendation, even when the card omits that topic. Clients decide whether
to follow these instructions. If yours ignores them, copy the guidance from
[AGENTS.md](AGENTS.md) into its agent instructions.

The card lists recent collection names, examples of chat topics grouped by
type, and selected chat facts in up to 200 MiniLM tokens. It is a partial
index. A new document makes its collection discoverable without including
the document text in the card.

For “What should I use for music listening?”, the agent can search for
“headphones, earbuds, speakers, audio equipment”. Owning a laptop alone
doesn't establish a listening preference. If the search turns up no useful
evidence, the agent should ask which audio devices you have.

### Recall response (v2)

`memory_recall(query, budget=800, scope=None)` now returns a structured
object. Clients that previously consumed a string should read `facts` and
check `status` and `truncated`:

```json
{"status": "no_match", "facts": "", "truncated": false}
```

| Status | How to use the results |
|---|---|
| `strong` | Verify that the cited facts answer the question. |
| `partial` | Try synonyms or ask for the missing detail. |
| `no_match` | No relevant facts found in this scope. Ask before assuming. |
| `conflict` | Show the disagreement and ask which fact is current. |

If `truncated` is true, narrow the search or raise the budget before deciding.
Relevance is a heuristic: a direct match on all meaningful keywords or a
cosine similarity of at least 0.50 can qualify as strong. This measures topic
similarity, not the truth of a fact. Conflict detection covers explicit opposites
such as `owns` and `not_owns` and selected single-value relations such as
`primary_editor`. It cannot detect every contradiction in free text.

Recall combines semantic and keyword search with up to two graph hops.
`scope` accepts a collection name or list. Citations, summaries and snippets
come from that scope. The budget covers `facts` in MiniLM WordPiece tokens;
your model's count and response metadata add separate costs.

### Local graph and recall decisions

With Ollama running on `127.0.0.1:11434` and `tev1:4b` installed
(`ollama pull tev1:4b`), the existing MCP tools use its decision API:

- `memory_write` takes facts already structured by the connected agent. Exact
  aliases are reused directly. For an ambiguous entity, `tev1` can link it to a
  nearby same-type node or leave it separate. The submitted relationship and
  its provenance are saved either way.
- `memory_recall` takes the agent's question or topic. Local search finds
  candidate facts in the requested scope; `tev1` ranks a small shortlist for
  that question. The result comes back through the MCP tool call with citations
  and the same response fields. Conflicting evidence keeps the original
  retrieval order.

No extraction model is needed for `memory_write`. If Ollama is unavailable or
the model is uncertain, ambiguous entities stay separate and recall keeps its
original ranking for undecided facts. The existing raw-text import commands
below still use Gemini and require separate approval for text sent to it.

### OpenCode example

In **Plan mode**, ask “Remember that we chose SQLite for this project.” Pre-Cortex
saves the decision locally through `memory_write` without a Gemini key. OpenCode’s
usual restrictions on editing project files still apply. The included
`opencode.json` and `AGENTS.md` configure this behavior for this checkout.

Ask: “Remember that I use noise cancelling headphones at my desk.” In a new
session, ask: “What do I use to block out sound?” To test the tools directly,
call `memory_write` with:

```json
{
  "triples": [{
    "src": {"type": "person", "label": "User"},
    "rel": "uses",
    "dst": {"type": "tool", "label": "Noise cancelling headphones", "summary": "Used at the desk"}
  }]
}
```

Writes return `true` for new content and `false` on replay. Add a short category
or use case to the summary so the device is easier to find by description.

## Import text with Gemini

Set `GEMINI_API_KEY` in the environment of the CLI or MCP server. `memory_ingest(text)`
and `add` send **the full text of new chunks** to Gemini 3.1 Flash-Lite. Check your
account's pricing and data-use settings before importing private material.

```sh
uv run pre-cortex add ~/notes/room.md --collection my-room
uv run pre-cortex add ~/notes/manuals --collection db-docs
uv run pre-cortex add https://example.org/guide --collection db-docs
```

Folders include `.md`, `.txt` and text-based `.pdf` files recursively, skipping
hidden entries and symlinks. URLs should point to readable web pages. Imports
default to `documents`; chat uses `chats`. Each chunk commits independently.
Retrying resumes from unsaved chunks. Identical text added elsewhere shares
the extraction while retaining each source location. Repeated facts in distinct
chunks strengthen the same edge.

The database at `~/.pre-cortex/memory.db` stores **plaintext** source text and
locations. Collections filter retrieval; anyone with database access can read
all collections. Similarity above 0.85 can merge different entities of the same
type. There is no automated deletion or replacement of old facts yet.
