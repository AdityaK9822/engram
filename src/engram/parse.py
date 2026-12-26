from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit

EXTENSIONS = {".md", ".txt", ".pdf"}


def chunks(text: str, size: int = 6000) -> Iterator[str]:
    """Prefer paragraph or word boundaries, even for long single-line inputs."""
    start = 0
    while start < len(text):
        end = start + size
        if end < len(text):
            for sep in ("\n", " "):
                boundary = text.rfind(sep, start + size // 2, end)
                if boundary > start:
                    end = boundary + 1
                    break
        if chunk := text[start:end].strip():
            yield chunk
        start = end


def _file(path: Path) -> str:
    if path.suffix.lower() != ".pdf":
        return path.read_text(encoding="utf-8-sig")
    import pymupdf

    with pymupdf.open(path) as pdf:
        return "\n".join(page.get_text() for page in pdf)


def documents(target: str) -> Iterator[tuple[str, str, str, str]]:
    url = urlsplit(target)
    if url.scheme in {"https", "http"} and url.hostname:
        import trafilatura

        html = trafilatura.fetch_url(target)
        text = trafilatura.extract(html, include_comments=False) if html else None
        if not text:
            raise ValueError(f"Could not extract readable text from {url.hostname}.")
        yield "url", url.hostname, target, text
        return

    root = Path(target).expanduser().resolve(strict=True)
    files = sorted(root.rglob("*")) if root.is_dir() else [root]
    found = False
    for path in files:
        if path.is_symlink() or any(
            p.startswith(".") for p in path.relative_to(root).parts
        ):
            continue
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            found = True
            text = _file(path)
            if not text.strip():
                raise ValueError(f"No readable text in {path}. OCR is not supported.")
            yield "file", path.name, str(path), text
    if not found:
        raise ValueError("Expected a .md, .txt, .pdf, folder, or HTTP(S) web page.")
