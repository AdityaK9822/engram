import json
import re
import sqlite3
import time

from . import embeddings

SCOPE = "(:scope IS NULL OR l.collection IN (SELECT value FROM json_each(:scope)))"

# Render labels and summaries from the same chunk as the edge, even for shared nodes.
FACTS = """
    SELECT e.src,e.rel,e.dst, a.label AS subject,b.label AS object,
           a.summary AS description,b.summary AS detail, l.title,l.collection,
           s.text, a.importance+b.importance AS weight, e.confidence,e.last_used
    FROM {edges} CROSS JOIN edge_sources es USING(src,rel,dst)
    JOIN locations l USING(source_hash) JOIN sources s ON s.hash=es.source_hash
    JOIN node_sources a ON a.node_id=e.src AND a.source_hash=s.hash
    JOIN node_sources b ON b.node_id=e.dst AND b.source_hash=s.hash
"""
# Keep the small frontier first so SQLite uses both incident-edge indexes.
NEIGHBORS = FACTS.format(
    edges="json_each(:ids) f CROSS JOIN edges e ON f.value=e.src OR f.value=e.dst"
)


def _seeds(db, query: str, scope: str | None) -> list[str]:
    params = {"scope": scope, "vector": embeddings.embed([query])[0]}
    vectors = db.execute(
        f"""SELECT n.node_id, min(vec_distance_cosine(n.embedding,:vector)) AS distance
            FROM node_sources n JOIN locations l USING(source_hash)
            WHERE {SCOPE} GROUP BY n.node_id HAVING distance <= 0.70
            ORDER BY distance LIMIT 8""",
        params,
    )
    seeds = [row[0] for row in vectors]
    words = re.findall(r"\w+", query)[:32]
    if words:
        params["terms"] = " OR ".join(f'"{word}"' for word in words)
        matches = db.execute(
            f"""SELECT n.node_id FROM keywords k JOIN node_sources n ON n.rowid=k.rowid
                JOIN locations l USING(source_hash)
                WHERE keywords MATCH :terms AND {SCOPE} ORDER BY rank LIMIT 8""",
            params,
        )
        seeds.extend(row[0] for row in matches)
    return list(dict.fromkeys(seeds))


def _line(row: sqlite3.Row, remaining: int, *, snippet: bool) -> str:
    fact = f"{row['subject']} -{row['rel']}-> {row['object']}"
    citation = f" [from {row['title']}, {row['collection']}]"
    details = [row["description"], row["detail"]]
    if snippet and row["title"] != "Agent notes":
        text = " ".join(row["text"].split())
        pos = max(0, text.casefold().find(row["object"].casefold()) - 50)
        details.append(f"“{text[pos : pos + 160]}”")
    line = fact + citation
    if embeddings.tokens(line) > remaining:
        return ""
    for item in filter(None, details):
        candidate = fact + " · " + " ".join(item.split())
        if embeddings.tokens(candidate + citation) <= remaining:
            fact = candidate
    return fact + citation


def recall(
    db: sqlite3.Connection,
    query: str,
    budget: int = 800,
    scope: str | list[str] | None = None,
) -> str:
    if (
        budget <= 0
        or not query.strip()
        or not db.execute("SELECT 1 FROM edges LIMIT 1").fetchone()
    ):
        return ""
    if isinstance(scope, str):
        scope = [scope]
    selected = json.dumps(scope) if scope is not None else None
    frontier = _seeds(db, query, selected)
    visited = set(frontier)
    hits = set()
    lines = []
    for _ in range(2):
        if not frontier or budget <= 0:
            break
        rows = db.execute(
            NEIGHBORS
            + f"""
              WHERE {SCOPE}
              GROUP BY f.key, e.src, e.rel, e.dst
              ORDER BY f.key, e.confidence DESC, weight DESC, e.last_used DESC, max(s.created) DESC
              LIMIT 128""",
            {"ids": json.dumps(frontier), "scope": selected},
        )
        frontier = []
        for row in rows:
            edge = (row["src"], row["rel"], row["dst"])
            if edge in hits:
                continue
            line = _line(row, budget, snippet=True)
            if not line:
                continue
            lines.append(line)
            budget -= embeddings.tokens(line)
            hits.add(edge)
            for node in (row["src"], row["dst"]):
                if node not in visited:
                    visited.add(node)
                    frontier.append(node)
    if hits:
        now = time.time()
        nodes = {node for src, _, dst in hits for node in (src, dst)}
        with db:
            db.executemany(
                "UPDATE nodes SET last_used=? WHERE id=?", [(now, n) for n in nodes]
            )
            db.executemany(
                "UPDATE edges SET last_used=? WHERE src=? AND rel=? AND dst=?",
                [(now, *edge) for edge in hits],
            )
    return "\n".join(lines)
