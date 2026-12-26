import sqlite3

from . import embeddings
from .retrieve import FACTS, _line


def card(db: sqlite3.Connection) -> str:
    cached = db.execute("SELECT value FROM meta WHERE key='card'").fetchone()
    if cached:
        return cached[0]
    with db:
        # Serialize with chat writes so an invalidation cannot race the cache fill.
        db.execute("BEGIN IMMEDIATE")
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
        lines = []
        remaining = 200
        for row in rows:
            if line := _line(row, remaining, snippet=False):
                lines.append(line)
                remaining -= embeddings.tokens(line)
        result = "\n".join(lines)
        db.execute("INSERT OR REPLACE INTO meta VALUES('card',?)", (result,))
    return result
