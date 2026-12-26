from copy import deepcopy
from functools import cache
from pathlib import Path


@cache
def _model():
    from fastembed import TextEmbedding

    return TextEmbedding(
        "sentence-transformers/all-MiniLM-L6-v2",
        cache_dir=str(Path.home() / ".cache/graphmemory"),
    )


def embed(texts: list[str]) -> list[bytes]:
    if not texts:
        return []
    return [vector.astype("<f4").tobytes() for vector in _model().embed(texts)]


@cache
def _tokenizer():
    # The embedding tokenizer truncates at 256. Count the entire response instead.
    tokenizer = deepcopy(_model().model.tokenizer)
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def tokens(text: str) -> int:
    return len(_tokenizer().encode(text, add_special_tokens=False))
