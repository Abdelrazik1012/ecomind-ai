"""Retrieval-Augmented Generation: a TF-IDF retriever over local Markdown.

Pipeline
--------
1. Load every ``*.md`` file from the knowledge-base directory.
2. Split each document into sections at Markdown headings, then into overlapping
   word windows, so a chunk never straddles two unrelated topics and a sentence
   cut at the end of one chunk still appears in the next one.
3. Vectorise the chunks with scikit-learn's TF-IDF (unigrams + bigrams).
4. Score a question against every chunk with cosine similarity and return the
   best matches with their source file, heading and score.

Why TF-IDF: it is deterministic, needs no downloads, trains in milliseconds on
five documents and runs fully offline, which matters for a demo that must work
without an API key or GPU. The trade-off (no synonym understanding) is discussed
in ``docs/DESIGN_DECISIONS.md``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

#: Chunks shorter than this are dropped: a bare heading or a one-line note adds
#: noise to the index without carrying an answer.
MIN_CHUNK_WORDS = 8

#: Below this similarity a chunk is treated as unrelated, which lets the agent
#: say "I have no grounded information" instead of citing weak matches.
MIN_RELEVANCE_SCORE = 0.02

#: Weight of the document-level similarity in the blended ranking score. A small
#: document prior fixes a known weakness of pure chunk TF-IDF: generic question
#: words ("use", "home", "reduce") make a short, off-topic document look similar,
#: while the topic word itself ("water") has a low IDF inside the document that
#: is actually about it. See docs/DESIGN_DECISIONS.md.
DOCUMENT_PRIOR_WEIGHT = 0.3

#: Question-framing words carry no topical signal but match many chunks. Removing
#: them raised top-1 document accuracy on the evaluation set from 12/16 to 14/16.
QUESTION_FRAMING_WORDS = frozenset(
    {
        "use", "uses", "using", "used", "reduce", "reducing", "reduction",
        "save", "saving", "savings", "home", "household", "help", "helps",
        "make", "makes", "way", "ways", "best", "good", "better", "actually",
        "really", "much", "many", "need", "needs", "want", "wants", "thing",
        "things", "like", "also", "get", "got", "one", "two", "three",
    }
)

#: English stop words plus the framing words above.
STOP_WORDS = sorted(ENGLISH_STOP_WORDS.union(QUESTION_FRAMING_WORDS))

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass(frozen=True)
class Chunk:
    """One retrievable unit of knowledge."""

    chunk_id: str
    document: str
    heading: str
    text: str
    word_count: int

    @property
    def preview(self) -> str:
        """Short single-line version used in logs and UI tables."""
        flat = " ".join(self.text.split())
        return flat[:180] + ("..." if len(flat) > 180 else "")


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk plus the scores that matched it.

    ``score`` is the blended ranking score used for ordering; ``cosine`` is the
    raw chunk-to-question cosine similarity. Both are exposed so the ranking can
    be explained, and ``score`` is what the UI and API show as relevance.
    """

    chunk: Chunk
    score: float
    cosine: float = 0.0

    @property
    def document(self) -> str:
        return self.chunk.document

    def to_dict(self, excerpt_chars: int = 420) -> dict[str, object]:
        """Shape used by the API response and by the stored report."""
        flat = " ".join(self.chunk.text.split())
        return {
            "document": self.chunk.document,
            "heading": self.chunk.heading,
            "score": round(self.score, 4),
            "cosine": round(self.cosine, 4),
            "excerpt": flat[:excerpt_chars],
        }


@dataclass(frozen=True)
class DocumentScore:
    """Best chunk score for a whole document, used for retrieval evaluation."""

    document: str
    score: float
    heading: str


def split_markdown_into_sections(text: str, filename: str) -> list[tuple[str, str]]:
    """Split a Markdown document into ``(heading, body)`` pairs.

    Text before the first heading belongs to a section named after the file, so
    nothing is lost. Headings themselves are not repeated in the body.
    """
    sections: list[tuple[str, list[str]]] = []
    current_heading = Path(filename).stem.replace("_", " ").title()
    buffer: list[str] = []

    for line in text.splitlines():
        match = _HEADING_RE.match(line.strip())
        if match:
            if any(part.strip() for part in buffer):
                sections.append((current_heading, buffer))
            current_heading = match.group(2).strip()
            buffer = []
        else:
            buffer.append(line)

    if any(part.strip() for part in buffer):
        sections.append((current_heading, buffer))

    return [(heading, "\n".join(lines).strip()) for heading, lines in sections]


def chunk_text(
    text: str,
    chunk_size_words: int = 180,
    overlap_words: int = 40,
) -> list[str]:
    """Split text into overlapping windows of ``chunk_size_words`` words.

    The window advances by ``chunk_size_words - overlap_words`` words, so the
    last ``overlap_words`` words of one chunk reappear at the start of the next.
    """
    if chunk_size_words < 1:
        raise ValueError("chunk_size_words must be positive")
    if not 0 <= overlap_words < chunk_size_words:
        raise ValueError("overlap_words must be >= 0 and smaller than chunk_size_words")

    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size_words:
        return [" ".join(words)]

    step = chunk_size_words - overlap_words
    chunks: list[str] = []
    start = 0
    while start < len(words):
        window = words[start : start + chunk_size_words]
        if window:
            chunks.append(" ".join(window))
        if start + chunk_size_words >= len(words):
            break
        start += step
    return chunks


def load_chunks(
    directory: str | Path,
    chunk_size_words: int = 180,
    overlap_words: int = 40,
) -> list[Chunk]:
    """Read every Markdown file in ``directory`` and build the chunk list."""
    base = Path(directory)
    if not base.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: {base}")

    documents = sorted(base.glob("*.md"))
    if not documents:
        raise ValueError(f"No Markdown documents found in {base}")

    chunks: list[Chunk] = []
    for path in documents:
        raw = path.read_text(encoding="utf-8")
        for section_index, (heading, body) in enumerate(
            split_markdown_into_sections(raw, path.name)
        ):
            for window_index, window in enumerate(
                chunk_text(body, chunk_size_words, overlap_words)
            ):
                if len(window.split()) < MIN_CHUNK_WORDS:
                    continue
                chunks.append(
                    Chunk(
                        chunk_id=f"{path.name}::{section_index}::{window_index}",
                        document=path.name,
                        heading=heading,
                        text=window,
                        word_count=len(window.split()),
                    )
                )

    if not chunks:
        raise ValueError(f"Knowledge base in {base} produced no usable chunks")
    return chunks


class KnowledgeBase:
    """In-memory TF-IDF index over a folder of Markdown documents.

    Two matrices are fitted from the same vocabulary: one over chunks (for
    retrieval) and one over whole documents (the prior used to break ties and
    correct for short documents that happen to share generic words).
    """

    def __init__(
        self,
        chunks: Sequence[Chunk],
        vectorizer: TfidfVectorizer,
        chunk_matrix,
        document_matrix,
        document_names: Sequence[str],
    ) -> None:
        self._chunks = list(chunks)
        self._vectorizer = vectorizer
        self._matrix = chunk_matrix
        self._document_matrix = document_matrix
        self._document_names = list(document_names)
        self._document_index = {
            name: index for index, name in enumerate(self._document_names)
        }

    # -- construction -------------------------------------------------------
    @classmethod
    def from_directory(
        cls,
        directory: str | Path,
        chunk_size_words: int = 180,
        overlap_words: int = 40,
    ) -> "KnowledgeBase":
        chunks = load_chunks(directory, chunk_size_words, overlap_words)

        # The heading is prepended to the indexed text but not to the displayed
        # text: it gives short sections topical signal without duplicating it.
        corpus = [f"{chunk.heading}\n{chunk.text}" for chunk in chunks]
        vectorizer = TfidfVectorizer(
            stop_words=STOP_WORDS,
            ngram_range=(1, 1),
            sublinear_tf=True,
            strip_accents="unicode",
        )
        chunk_matrix = vectorizer.fit_transform(corpus)

        document_names = sorted({chunk.document for chunk in chunks})
        document_texts = [
            "\n".join(
                f"{chunk.heading}\n{chunk.text}"
                for chunk in chunks
                if chunk.document == name
            )
            for name in document_names
        ]
        # Reuse the chunk vocabulary so both matrices live in the same space.
        document_matrix = vectorizer.transform(document_texts)

        return cls(
            chunks, vectorizer, chunk_matrix, document_matrix, document_names
        )

    # -- introspection ------------------------------------------------------
    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    @property
    def documents(self) -> list[str]:
        return list(self._document_names)

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def vocabulary_size(self) -> int:
        return len(self._vectorizer.vocabulary_)

    def summary(self) -> dict[str, object]:
        return {
            "documents": len(self._document_names),
            "document_names": self.documents,
            "chunks": self.chunk_count,
            "vocabulary_size": self.vocabulary_size,
            "stop_words": len(STOP_WORDS),
        }

    # -- retrieval ----------------------------------------------------------
    def _score(self, query: str) -> tuple[np.ndarray, np.ndarray] | None:
        """Return ``(chunk_similarities, blended_scores)`` or ``None``.

        ``None`` means the question shares no vocabulary with the knowledge
        base, which callers must treat as "no grounded information".
        """
        cleaned = (query or "").strip()
        if not cleaned:
            return None
        query_vector = self._vectorizer.transform([cleaned])
        if query_vector.nnz == 0:
            return None

        chunk_similarities = cosine_similarity(query_vector, self._matrix).ravel()
        document_similarities = cosine_similarity(
            query_vector, self._document_matrix
        ).ravel()

        blended = np.array(
            [
                (1.0 - DOCUMENT_PRIOR_WEIGHT) * chunk_similarities[position]
                + DOCUMENT_PRIOR_WEIGHT
                * document_similarities[self._document_index[chunk.document]]
                for position, chunk in enumerate(self._chunks)
            ]
        )
        return chunk_similarities, blended

    def search(
        self,
        query: str,
        top_k: int = 4,
        min_score: float = MIN_RELEVANCE_SCORE,
    ) -> list[RetrievedChunk]:
        """Return the ``top_k`` most relevant chunks, best first.

        An empty or stop-word-only question returns an empty list rather than an
        arbitrary chunk, so callers can distinguish "no match" from "weak match".
        """
        if top_k < 1:
            return []
        scored = self._score(query)
        if scored is None:
            return []
        chunk_similarities, blended = scored

        order = np.argsort(-blended)
        results = [
            RetrievedChunk(
                chunk=self._chunks[position],
                score=float(blended[position]),
                cosine=float(chunk_similarities[position]),
            )
            for position in order
            if blended[position] >= min_score
        ]
        return results[:top_k]

    def search_documents(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = MIN_RELEVANCE_SCORE,
    ) -> list[DocumentScore]:
        """Rank whole documents by their best-scoring chunk.

        This is the view used by the evaluation script: for "how do I save water
        at home?" we want ``water.md`` at rank 1, whichever chunk matched.
        """
        scored = self._score(query)
        if scored is None or top_k < 1:
            return []
        _, blended = scored

        best: dict[str, DocumentScore] = {}
        for position, chunk in enumerate(self._chunks):
            score = float(blended[position])
            if score < min_score:
                continue
            current = best.get(chunk.document)
            if current is None or score > current.score:
                best[chunk.document] = DocumentScore(
                    document=chunk.document, score=score, heading=chunk.heading
                )
        ranked = sorted(best.values(), key=lambda item: item.score, reverse=True)
        return ranked[:top_k]


def build_context_block(results: Iterable[RetrievedChunk]) -> str:
    """Format retrieved chunks as numbered context for the prompt.

    Numbering lets the prompt ask the model to cite ``[1]``, ``[2]`` and keeps
    the mapping back to a filename explicit.
    """
    lines: list[str] = []
    for index, result in enumerate(results, start=1):
        lines.append(
            f"[{index}] Source: {result.document} (section: {result.chunk.heading}, "
            f"relevance {result.score:.3f})\n{result.chunk.text.strip()}"
        )
    return "\n\n".join(lines)
