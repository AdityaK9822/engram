import argparse
from contextlib import closing

from .db import connect, store
from .parse import chunks, documents


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Start the Graph Memory stdio MCP server."
    )
    commands = parser.add_subparsers(dest="command")
    add = commands.add_parser(
        "add", help="Send new text chunks to Gemini for extraction."
    )
    add.add_argument("target", help="Markdown, text file, PDF, folder, or HTTP(S) page")
    add.add_argument("--collection", default="documents")
    args = parser.parse_args()
    if args.command is None:
        from .server import mcp

        mcp.run(transport="stdio", show_banner=False)
        return

    try:
        with closing(connect()) as db:
            for origin, title, location, text in documents(args.target):
                added = skipped = 0
                for chunk in chunks(text):
                    if store(
                        db,
                        chunk,
                        origin=origin,
                        title=title,
                        location=location,
                        collection=args.collection,
                    ):
                        added += 1
                    else:
                        skipped += 1
                print(f"{title}: {added} chunks added, {skipped} skipped")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"graphmemory: {exc}\n")
