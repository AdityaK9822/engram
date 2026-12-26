import asyncio
import json
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier, Thread
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urljoin
from urllib.request import Request, urlopen

import pytest

from engram import cli, embeddings
from engram.card import card
from engram.db import connect, store, write
from engram.extract import TRIPLES, Triple
from engram.graph import viewer
from engram.parse import chunks
from engram.retrieve import recall


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("ENGRAM_DB", str(tmp_path / "memory.db"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with closing(connect()) as connection:
        yield connection


def fact(subject, obj, rel="uses", summary=""):
    return Triple(
        src={"type": "person", "label": subject},
        rel=rel,
        dst={"type": "tool", "label": obj, "summary": summary},
    )


def test_live_graph(db):
    with viewer() as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = server.url
            with urlopen(url + "data", timeout=5) as response:
                assert response.headers["Cache-Control"] == "no-store"
                assert json.load(response)["nodes"] == []
            text = "Private <script>example</script>"
            store(db, text, triples=[fact("A", "Compass")])
            store(db, text, origin="file", title="Notes", collection="field")
            with urlopen(url + "data", timeout=5) as response:
                data = json.load(response)
            assert len(data["nodes"]) == len(data["links"]) == 2
            assert len(data["edges"]) == 1
            assert {s["collection"] for s in data["sources"]} == {"field", "chats"}
            assert text not in str(data)
            with urlopen(
                url + "source/" + data["sources"][0]["hash"], timeout=5
            ) as response:
                assert json.load(response)["text"] == text
            assert not db.execute(
                "SELECT 1 FROM nodes WHERE last_used IS NOT NULL"
            ).fetchone()
            for request in (
                urljoin(url, "/data"),
                Request(url + "data", headers={"Host": "untrusted.invalid"}),
            ):
                with pytest.raises(HTTPError) as error:
                    urlopen(request, timeout=5)
                assert error.value.code == 404
        finally:
            server.shutdown()
            thread.join()


def test_merge_and_dedupe_before_extraction(db):
    with patch("engram.db.extract") as extract:
        extract.side_effect = [[fact("Rae", "Desk Lamp")], [fact("RAE", "Desk Lamps")]]
        assert store(db, "Rae uses a desk lamp.")
        assert not store(db, "Rae uses a desk lamp.")
        assert store(db, "Rae uses desk lamps.")
        assert extract.call_count == 2
    assert db.execute("SELECT count(*) FROM nodes").fetchone()[0] == 2
    (edge,) = db.execute("SELECT * FROM edges")
    assert edge["hits"] == 2 and 0.5 < edge["confidence"] <= 1
    assert db.execute("SELECT count(*) FROM edge_sources").fetchone()[0] == 2


def test_semantic_recall_budget_and_usage(db):
    write(db, [fact("Rae", "Noise cancelling headphones"), fact("Lee", "PostgreSQL")])
    query = "How can I block out sound?"
    assert recall(db, query, budget=1) == ""
    assert not db.execute("SELECT 1 FROM edges WHERE last_used IS NOT NULL").fetchone()
    result = recall(db, query, budget=40)
    assert "headphones" in result and "PostgreSQL" not in result
    assert embeddings.tokens(result) <= 40
    assert db.execute("SELECT count(last_used) FROM nodes").fetchone()[0] == 2
    assert db.execute("SELECT count(last_used) FROM edges").fetchone()[0] == 1
    assert embeddings.tokens("test " * 500) == 500


def test_fts_two_hops_and_scoped_evidence(db, monkeypatch):
    store(
        db,
        "Lamp in the lab",
        origin="file",
        title="Room notes",
        collection="room",
        triples=[fact("X9Q", "Lamp", summary="Warm light")],
    )
    store(
        db,
        "Hidden details",
        triples=[fact("X9Q", "Lamp", "repairs", "Private summary")],
    )
    write(db, [fact("Leslie", "Lamp"), fact("Leslie", "Drill")])
    # Force keyword-only seeding, so Leslie is two hops away and Drill is three.
    monkeypatch.setattr(embeddings, "embed", lambda _: [bytes(384 * 4)])
    scoped = recall(db, "X9Q", scope="room")
    assert (
        "Warm light" in scoped
        and "Lamp in the lab" in scoped
        and "Room notes" in scoped
    )
    assert all(s not in scoped for s in ("Private", "Hidden", "Leslie", "repairs"))
    assert not recall(db, "X9Q", scope=["missing"])
    both = recall(db, "X9Q", scope=["room", "chats"])
    assert "Leslie" in both and "repairs" in both and "Drill" not in both


def test_card_cache_and_invalidation(db):
    assert card(db) == ""
    store(
        db,
        "Web page",
        origin="url",
        collection="docs",
        triples=[fact("Rae", "Web tool")],
    )
    assert card(db) == ""
    write(db, [fact("Sam", "Notebook")])
    result = card(db)
    assert "Notebook" in result and "Web tool" not in result
    with patch("engram.card._line", side_effect=AssertionError):
        assert card(db) == result
    write(db, [fact("Sam", "Bicycle")])
    assert "Bicycle" in card(db)
    assert embeddings.tokens(card(db)) <= 200


def test_cli_documents_and_provenance(db, tmp_path, monkeypatch, capsys):
    import pymupdf

    folder = tmp_path / "notes"
    folder.mkdir()
    (folder / "room.md").write_text("Rae uses a desk lamp.")
    (folder / ".private.txt").write_text("Skip this.")
    (folder / "second.txt").write_text("More about Rae's desk lamp.")
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((50, 50), "Rae has a desk lamp.")
        pdf.save(folder / "light.pdf")
    page = "https://example.org/room"
    html = "<html><body><article><p>Rae works by the light of a desk lamp.</p></article></body></html>"
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    with (
        patch("trafilatura.fetch_url", return_value=html),
        patch("google.genai.Client") as client,
    ):
        generate = client.return_value.__enter__.return_value.models.generate_content
        generate.return_value.text = TRIPLES.dump_json(
            [fact("Rae", "Desk Lamp")]
        ).decode()
        for target in (str(folder), page, str(folder), page, str(folder / "room.md")):
            tag = "copies" if target.endswith(".md") else "my-room"
            monkeypatch.setattr(
                sys, "argv", ["engram", "add", target, "--collection", tag]
            )
            cli.main()
        assert generate.call_count == 4
    assert capsys.readouterr().out.count("1 skipped") == 4
    assert db.execute("SELECT count(*) FROM locations").fetchone()[0] == 5
    assert tuple(
        db.execute(
            "SELECT title,location,collection FROM locations WHERE origin='url'"
        ).fetchone()
    ) == ("example.org", page, "my-room")
    assert "room.md" in recall(db, "Lamp", scope="copies")


def test_chunking_and_retry(db):
    text = "hello\n" * 500 + "x" * 9000
    parts = list(chunks(text))
    assert all(0 < len(p) <= 6000 for p in parts)
    assert "".join(parts).replace("\n", "") == text.replace("\n", "")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        store(db, text)
    with (
        patch("engram.db._merge", side_effect=sqlite3.IntegrityError),
        pytest.raises(sqlite3.IntegrityError),
    ):
        store(db, text, triples=[fact("Sam", "Ski")])
    assert store(db, text, triples=[fact("Sam", "Ski")])


def test_two_writers(db):
    ready = Barrier(2)

    def save(i):
        with closing(connect()) as other:
            ready.wait(timeout=10)
            store(other, f"Chat {i}", triples=[fact("Rae", "Projector")])
            store(other, "Shared", triples=[fact("Rae", "Projector")])

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(save, range(2)))
    assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert not db.execute("PRAGMA foreign_key_check").fetchall()
    assert db.execute("SELECT hits FROM edges").fetchone()[0] == 3


def test_mcp(db):
    from fastmcp import Client

    from engram.server import mcp

    async def exercise():
        async with Client(mcp) as client:
            assert {t.name for t in await client.list_tools()} == {
                "memory_write",
                "memory_recall",
                "memory_card",
                "memory_ingest",
            }
            args = {"triples": [fact("Rae", "Compass").model_dump()]}
            assert (await client.call_tool("memory_write", args)).data
            with patch("engram.db.extract", return_value=[fact("Rae", "Map")]):
                assert (
                    await client.call_tool("memory_ingest", {"text": "Rae uses a map."})
                ).data == 1
            assert "Map" in (await client.call_tool("memory_card", {})).data
            assert (
                "Compass"
                in (await client.call_tool("memory_recall", {"query": "Compass"})).data
            )

    asyncio.run(exercise())
