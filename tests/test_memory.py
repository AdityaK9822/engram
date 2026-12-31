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

from pre_cortex import cli, decide, embeddings
from pre_cortex.card import card
from pre_cortex.db import connect, store, write
from pre_cortex.extract import TRIPLES, Triple
from pre_cortex.graph import viewer
from pre_cortex.parse import chunks
from pre_cortex.retrieve import recall


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("PRE_CORTEX_DB", str(tmp_path / "memory.db"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("pre_cortex.db.choose", lambda *_: None)
    monkeypatch.setattr("pre_cortex.retrieve.choose", lambda *_: None)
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
    with patch("pre_cortex.db.extract") as extract:
        extract.side_effect = [[fact("Rae", "Desk Lamp")], [fact("RAE", "Desk Lamps")]]
        assert store(db, "Rae uses a desk lamp.")
        assert not store(db, "Rae uses a desk lamp.")
        assert store(db, "Rae uses desk lamps.")
        assert extract.call_count == 2
    assert db.execute("SELECT count(*) FROM nodes").fetchone()[0] == 2
    (edge,) = db.execute("SELECT * FROM edges")
    assert edge["hits"] == 2 and 0.5 < edge["confidence"] <= 1
    assert db.execute("SELECT count(*) FROM edge_sources").fetchone()[0] == 2


def test_agent_write_resolves_links_without_merging_on_failure(db, monkeypatch):
    write(db, [fact("Rae", "Desk Lamp", "owns")])

    def choose(state, questions):
        (key,) = state
        assert key == "tool/desk-lamps"
        assert "tool/desk-lamp" in questions[key][1]
        return {key: "tool/desk-lamp"}

    monkeypatch.setattr("pre_cortex.db.choose", choose)
    assert write(db, [fact("Rae", "Desk Lamps", "uses")])
    assert not write(db, [fact("Rae", "Desk Lamps", "uses")])
    assert db.execute("SELECT count(*) FROM nodes").fetchone()[0] == 2
    assert db.execute("SELECT dst FROM edges WHERE rel='uses'").fetchone()[0] == (
        "tool/desk-lamp"
    )
    assert db.execute("SELECT count(*) FROM edge_sources").fetchone()[0] == 2

    monkeypatch.setattr("pre_cortex.db.choose", lambda *_: None)
    assert write(db, [fact("Rae", "Desk lamp light")])
    assert db.execute("SELECT count(*) FROM nodes").fetchone()[0] == 3


def test_recall_ranks_scoped_evidence_for_query(db, monkeypatch):
    store(db, "Rae uses a desk lamp.", triples=[fact("Rae", "Desk Lamp")])
    store(db, "Rae uses a map.", triples=[fact("Rae", "Map")])
    store(
        db,
        "Rae uses a private notebook.",
        collection="private",
        triples=[fact("Rae", "Notebook")],
    )

    def choose(state, questions):
        assert state["query"] == "Rae"
        assert "Notebook" not in str(state)
        return {
            key: "useful" if "Desk Lamp" in text else "irrelevant"
            for key, text in state["facts"].items()
        }

    monkeypatch.setattr("pre_cortex.retrieve.choose", choose)
    result = recall(db, "Rae", scope="chats")
    assert result.status == "strong"
    assert "Desk Lamp" in result.facts and "Map" not in result.facts
    assert "[from Chat, chats]" in result.facts
    assert db.execute("SELECT count(*) FROM edges").fetchone()[0] == 3


def test_decision_api_validates_and_abstains():
    state = {"query": "What lights my desk?"}
    questions = {"0": ("Useful?", {"yes": "Yes", "no": "No"})}
    with patch("pre_cortex.decide.HTTPConnection") as connection:
        client = connection.return_value
        response = client.getresponse.return_value
        response.status = 200
        for choice, probability, expected in (
            ("yes", 0.91, {"0": "yes"}),
            ("no", 0.63, {}),
            ("unknown", 1, None),
        ):
            response.read.return_value = json.dumps(
                {
                    "answers": {
                        "0": {
                            "type": "choice",
                            "choice": choice,
                            "probabilities": {choice: probability},
                        }
                    }
                }
            ).encode()
            assert decide.choose(state, questions) == expected
        method, path, body, _ = client.request.call_args.args
        assert (method, path) == ("POST", "/v1/systemone")
        assert json.loads(body)["model"] == "tev1:4b"
        client.getresponse.side_effect = TimeoutError
        assert decide.choose(state, questions) is None


def test_semantic_recall_budget_and_usage(db):
    write(db, [fact("Rae", "Noise cancelling headphones"), fact("Lee", "PostgreSQL")])
    query = "How can I block out sound?"
    short = recall(db, query, budget=1)
    assert short.status == "partial" and short.truncated and not short.facts
    assert not db.execute("SELECT 1 FROM edges WHERE last_used IS NOT NULL").fetchone()
    result = recall(db, query, budget=40)
    assert "headphones" in result.facts and "PostgreSQL" not in result.facts
    assert embeddings.tokens(result.facts) <= 40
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
    scoped = recall(db, "X9Q", scope="room").facts
    assert (
        "Warm light" in scoped
        and "Lamp in the lab" in scoped
        and "Room notes" in scoped
    )
    assert all(s not in scoped for s in ("Private", "Hidden", "Leslie", "repairs"))
    assert recall(db, "X9Q", scope=["missing"]).status == "no_match"
    both = recall(db, "X9Q", scope=["room", "chats"]).facts
    assert "Leslie" in both and "repairs" in both and "Drill" not in both


def test_card_cache_and_invalidation(db):
    db.execute("INSERT INTO meta VALUES('card','old cached card')")
    db.commit()
    assert card(db) == ""
    store(
        db,
        "Web page",
        origin="url",
        collection="docs",
        triples=[fact("Rae", "Web tool")],
    )
    assert "Collections: docs" in card(db) and "Web tool" not in card(db)
    write(db, [fact("Sam", "Notebook")])
    result = card(db)
    assert "Tools and devices: Notebook" in result and "Web tool" not in result
    assert "People: Sam" in result and "chats" in result
    with patch("pre_cortex.card._line", side_effect=AssertionError):
        assert card(db) == result
    write(db, [fact("Sam", "Bicycle")])
    assert "Bicycle" in card(db)
    assert embeddings.tokens(card(db)) <= 200


def test_music_recommendation(db):
    query = "What should I use for music listening?"
    assert recall(db, query).status == "no_match"
    write(db, [fact("Rae", "MacBook M4", "owns", "Laptop used for coding")])
    missing = recall(db, query)
    assert missing.status == "no_match" and not missing.facts
    write(
        db,
        [fact("Rae", "AirPods Pro", "owns", "Wireless earbuds for listening to music")],
    )
    assert "AirPods Pro" in card(db)
    found = recall(db, query)
    assert found.status == "strong"
    assert "AirPods Pro" in found.facts and "MacBook" not in found.facts
    assert recall(db, "AirPods Pro", scope="docs").status == "no_match"


def test_relevance_and_conflicts_are_scoped(db):
    write(db, [fact("Rae", "Compass", "owns"), fact("Rae", "Map", "owns")])
    assert recall(db, "Rae").status == "strong"
    store(
        db,
        "Rae no longer owns a compass.",
        origin="file",
        collection="updates",
        triples=[fact("Rae", "Compass", "not_owns")],
    )
    with patch("pre_cortex.retrieve.choose", side_effect=AssertionError):
        both = recall(db, "Compass")
    assert both.status == "conflict"
    assert "-owns->" in both.facts and "-not_owns->" in both.facts
    limited = recall(db, "Compass", budget=1)
    assert limited.status == "conflict" and limited.truncated and not limited.facts
    assert recall(db, "Compass", scope="chats").status == "strong"
    assert recall(db, "Compass", scope="updates").status == "strong"
    write(
        db,
        [fact("Lee", "Atlas", "primary_editor"), fact("Lee", "Vim", "primary_editor")],
    )
    assert recall(db, "Lee").status == "conflict"


def test_weak_match_and_card_budget(db):
    write(db, [fact("Rae", "AirPods Pro")])
    result = recall(db, "audio devices, headphones, speakers, music preferences")
    assert result.status == "partial" and "AirPods Pro" in result.facts
    write(db, [fact("Rae", f"Device {i}", summary="Long " * 80) for i in range(20)])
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
                sys, "argv", ["pre_cortex", "add", target, "--collection", tag]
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
    assert "room.md" in recall(db, "Lamp", scope="copies").facts


def test_chunking_and_retry(db):
    text = "hello\n" * 500 + "x" * 9000
    parts = list(chunks(text))
    assert all(0 < len(p) <= 6000 for p in parts)
    assert "".join(parts).replace("\n", "") == text.replace("\n", "")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        store(db, text)
    with (
        patch("pre_cortex.db._merge", side_effect=sqlite3.IntegrityError),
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

    from pre_cortex.server import mcp

    async def exercise():
        async with Client(mcp) as client:
            assert "memory_recall" in client.initialize_result.instructions
            assert {t.name for t in await client.list_tools()} == {
                "memory_write",
                "memory_recall",
                "memory_card",
                "memory_ingest",
            }
            args = {"triples": [fact("Rae", "Compass").model_dump()]}
            assert (await client.call_tool("memory_write", args)).data
            with patch("pre_cortex.db.extract", return_value=[fact("Rae", "Map")]):
                assert (
                    await client.call_tool("memory_ingest", {"text": "Rae uses a map."})
                ).data == 1
            assert "Map" in (await client.call_tool("memory_card", {})).data
            result = await client.call_tool("memory_recall", {"query": "Compass"})
            assert result.structured_content["status"] == "strong"
            assert "Compass" in result.structured_content["facts"]

    asyncio.run(exercise())
