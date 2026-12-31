"""Word-window chunking and chunk-to-document score pooling."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence


def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    """Split on whitespace into windows of `size` words that share `overlap` words.

    The last window is kept even if short; a text shorter than `size` is one chunk.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be in [0, size)")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    out = []
    for start in range(0, len(words), step):
        out.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return out


def chunk_corpus(
    corpus: Mapping[str, Mapping[str, str]], size: int | None, overlap: int
) -> tuple[list[str], list[str]]:
    """Return (chunk_texts, chunk_doc_ids). size=None keeps whole documents.

    The title is prepended to every chunk, matching how BEIR feeds title + text to retrievers,
    so a chunk taken from the middle of a document still carries its topic words.
    """
    texts: list[str] = []
    ids: list[str] = []
    for doc_id, doc in corpus.items():
        title = (doc.get("title") or "").strip()
        body = (doc.get("text") or "").strip()
        pieces = [body] if size is None else (chunk_words(body, size, overlap) or [""])
        for p in pieces:
            texts.append(f"{title} {p}".strip())
            ids.append(doc_id)
    return texts, ids


def max_pool(hits: Iterable[tuple[int, float]], chunk_doc_ids: Sequence[str], k: int) -> list[str]:
    """Map chunk hits to a ranked doc-id list, scoring each doc by its best chunk.

    `hits` must be sorted by score, descending; the first time a doc appears is its max.
    """
    seen: set[str] = set()
    ranked: list[str] = []
    for idx, _score in hits:
        d = chunk_doc_ids[idx]
        if d not in seen:
            seen.add(d)
            ranked.append(d)
            if len(ranked) == k:
                break
    return ranked
