import sqlite3

from . import embeddings
from .retrieve import FACTS, _line

TOPICS = {
    "person": "People",
    "project": "Projects",
    "preference": "Preferences",
    "tool": "Tools and devices",
    "event": "Events",
    "concept": "Concepts",
    "fact": "Facts",
}


def _index(db: sqlite3.Connection) -> list[str]:
    # Collection names make imports discoverable without sending document contents at startup.
    groups = {
        "Collections": [
            r[0]
            for r in db.execute(
                "SELECT collection FROM locations GROUP BY collection ORDER BY max(rowid) DESC LIMIT 12"
            )
        ]
    }
    rows = db.execute("""
        SELECT n.type, ns.label, max(s.created)
        FROM node_sources ns JOIN nodes n ON n.id=ns.node_id
        JOIN sources s ON ns.source_hash=s.hash JOIN locations l USING(source_hash)
        WHERE l.origin='chat' GROUP BY n.id
        ORDER BY avg(ns.importance) DESC, count(*) DESC, max(s.created) DESC, n.id
    """)
    for kind, label, _ in rows:
        groups.setdefault(TOPICS[kind], []).append(label)

    lines = []
    remaining = 110
    for title, labels in groups.items():
        line = ""
        for label in labels[:8]:
            candidate = (line + ", " if line else title + ": ") + " ".join(
                label.split()
            )
            if embeddings.tokens(candidate) <= min(24, remaining):
                line = candidate
        if line:
            lines.append(line)
            remaining -= embeddings.tokens(line)
    return lines


def card(db: sqlite3.Connection) -> str:
    cached = db.execute("SELECT value FROM meta WHERE key='card:v2'").fetchone()
    if cached:
        return cached[0]
    with db:
        # Serialize with imports and chat writes so invalidation cannot race the cache fill.
        db.execute("BEGIN IMMEDIATE")
        lines = _index(db)
        rows = db.execute(
            FACTS.format(edges="edges e")
            + """
            JOIN nodes n ON n.id=e.src JOIN nodes m ON m.id=e.dst
            WHERE l.origin='chat'
            GROUP BY e.src,e.rel,e.dst
            ORDER BY (n.type='person' OR m.type='person') DESC,
                     (n.type IN ('preference','project','event')
                       OR m.type IN ('preference','project','event')) DESC,
                     count(*) OVER (PARTITION BY e.src) DESC, weight DESC, max(s.created) DESC
            LIMIT 64"""
        )
        remaining = 200 - embeddings.tokens("\n".join(lines)) if lines else 200
        for row in rows:
            if line := _line(row, remaining, snippet=False):
                lines.append(line)
                remaining -= embeddings.tokens(line)
        result = "\n".join(lines)
        db.execute("INSERT OR REPLACE INTO meta VALUES('card:v2',?)", (result,))
    return result
