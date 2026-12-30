"""Read-only, loopback-only graph viewer."""

import json
import secrets
import sqlite3
import webbrowser
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .db import connect


def snapshot(db: sqlite3.Connection) -> dict:
    # One read transaction keeps links consistent if an agent writes during refresh.
    with db:
        db.execute("BEGIN")
        nodes = [
            dict(row)
            for row in db.execute(
                "SELECT id,type,label,summary FROM nodes ORDER BY label COLLATE NOCASE"
            )
        ]
        edges = [
            dict(row)
            for row in db.execute(
                "SELECT src,rel,dst,hits FROM edges ORDER BY hits DESC,src,rel,dst"
            )
        ]
        sources = [
            dict(row)
            for row in db.execute(
                """SELECT hash,title,origin,location,collection,created
               FROM sources JOIN locations ON source_hash=hash ORDER BY created DESC"""
            )
        ]
        links = [
            tuple(row)
            for row in db.execute("SELECT node_id,source_hash FROM node_sources")
        ]
    return {"nodes": nodes, "edges": edges, "sources": sources, "links": links}


def viewer() -> ThreadingHTTPServer:
    with closing(connect()) as db:
        path = Path(db.execute("PRAGMA database_list").fetchone()[2])
    prefix = f"/{secrets.token_urlsafe(24)}/"
    assets = {}
    for suffix, mime in (
        ("html", "text/html"),
        ("css", "text/css"),
        ("js", "text/javascript"),
        ("svg", "image/svg+xml"),
    ):
        name = f"graph.{suffix}"
        assets["" if suffix == "html" else name] = (
            Path(__file__).with_name(name).read_bytes(),
            mime,
        )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            # Request paths contain the private session token.
            pass

        def do_GET(self):
            if self.headers.get("Host") != host or not self.path.startswith(prefix):
                self.send_error(404)
                return
            route = self.path[len(prefix) :]
            if route in assets:
                self.respond(*assets[route])
                return
            try:
                with closing(
                    sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
                ) as db:
                    db.row_factory = sqlite3.Row
                    if route == "data":
                        data = snapshot(db)
                    elif route.startswith("source/"):
                        row = db.execute(
                            "SELECT text FROM sources WHERE hash=?", (route[7:],)
                        ).fetchone()
                        if not row:
                            self.send_error(404)
                            return
                        data = {"text": row["text"]}
                    else:
                        self.send_error(404)
                        return
                self.respond(json.dumps(data).encode(), "application/json")
            except sqlite3.Error:
                self.send_error(503, "Cannot read memory database")

        def respond(self, body, mime):
            self.send_response(200)
            self.send_header("Content-Type", f"{mime}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    host = f"127.0.0.1:{server.server_port}"
    server.url = f"http://{host}{prefix}"
    return server


def serve(*, open_browser: bool) -> None:
    with viewer() as server:
        print(f"Private Pre-Cortex viewer: {server.url}\nPress Ctrl+C to stop.", flush=True)
        if open_browser:
            webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
