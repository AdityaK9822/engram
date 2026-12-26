# Engram

Engram is a persistent local knowledge graph for any AI agent. Chat memories and
document imports share one SQLite database. See the [implementation plan](engram.md).

```sh
uv sync --frozen
uv run engram               # MCP over stdin/stdout
uv run engram graph         # interactive local memory viewer
uv run pytest -q            # temporary databases, simulated Gemini and URL fetch
```

Use Python 3.12 with SQLite extension loading and FTS5 enabled. The first embedding
or token count downloads MiniLM (~90 MB) to `~/.cache/engram`. Subsequent
writes, recall and card generation run locally. For a separate database set
`ENGRAM_DB` to a file path before starting the server or CLI.

## Explore your memory

Run `uv run engram graph` to open the live viewer, or add `--no-open` to print
the private URL. Search for a memory, select a node to follow its relationships,
or open a source to read the original stored text. **Refresh** reads new writes
from SQLite. Drag the canvas to pan, scroll to zoom, and use **Fit** to reset.

The viewer only listens on `127.0.0.1`. Anyone with the URL on this machine
can read your memories while it runs. Keep the URL private and press Ctrl+C
in the terminal to stop the viewer. No graph export or hosted API is required.

## Connect an AI agent

Register `engram` as a stdio MCP server in your agent's settings. For clients
that use `mcpServers`, replace the example path with your checkout:

```json
{
  "mcpServers": {
    "engram": {
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/engram", "--frozen", "engram"]
    }
  }
}
```

### OpenCode example

In **Plan mode**, ask “Remember that we chose SQLite for this project.” Engram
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

`memory_recall(query, budget=800, scope=None)` combines cosine similarity and FTS5
with up to two graph hops. Scope accepts a collection name or list. Citations,
summaries and snippets come from that scope. Budgets count MiniLM WordPiece
tokens; your chat model's count can differ. `memory_card()` caches up to 200
tokens of chat facts. Writes return `true` for new content and `false` on replay.

## Import text with Gemini

Set `GEMINI_API_KEY` in the environment of the CLI or MCP server. `memory_ingest(text)`
and `add` send **the full text of new chunks** to Gemini 3.1 Flash-Lite. Check your
account's pricing and data-use settings before importing private material.

```sh
uv run engram add ~/notes/room.md --collection my-room
uv run engram add ~/notes/manuals --collection db-docs
uv run engram add https://example.org/guide --collection db-docs
```

Folders include `.md`, `.txt` and text-based `.pdf` files recursively, skipping
hidden entries and symlinks. URLs should point to readable web pages. Imports
default to `documents`; chat uses `chats`. Each chunk commits independently.
Retrying resumes from unsaved chunks. Identical text added elsewhere shares
the extraction while retaining each source location. Repeated facts in distinct
chunks strengthen the same edge.

The database at `~/.engram/memory.db` stores **plaintext** source text and
locations. Collections filter retrieval; anyone with database access can read
all collections. Similarity above 0.85 can merge different entities of the same
type. There is no automated deletion or replacement of old facts yet.
