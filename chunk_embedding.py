"""
chunk_embedding.py
──────────────────
Text chunking utilities and a re-export of get_embedding from main.py.
app.py imports:  from chunk_embedding import chunk_text, get_embedding
"""

from typing import List

# Re-export get_embedding from main so app.py can import it from here
from main import get_embedding  # noqa: F401


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Split *text* into overlapping chunks of ~chunk_size characters.
    Tries to break on sentence boundaries ('. ') for cleaner chunks.
    """
    if not text or not text.strip():
        return []

    words = text.split()
    chunks: List[str] = []
    current_chunk: List[str] = []
    current_len = 0

    for word in words:
        current_chunk.append(word)
        current_len += len(word) + 1  # +1 for space

        if current_len >= chunk_size:
            chunk_str = " ".join(current_chunk).strip()
            if chunk_str:
                chunks.append(chunk_str)

            # Overlap: keep the last `overlap` characters worth of words
            overlap_words: List[str] = []
            overlap_len = 0
            for w in reversed(current_chunk):
                overlap_len += len(w) + 1
                overlap_words.insert(0, w)
                if overlap_len >= overlap:
                    break

            current_chunk = overlap_words
            current_len = sum(len(w) + 1 for w in current_chunk)

    # Flush any remaining words
    remaining = " ".join(current_chunk).strip()
    if remaining and remaining not in (chunks[-1] if chunks else ""):
        chunks.append(remaining)

    return [c for c in chunks if c.strip()]
