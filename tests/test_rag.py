"""Tests for the TF-IDF retrieval pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.rag import (
    MIN_CHUNK_WORDS,
    KnowledgeBase,
    chunk_text,
    load_chunks,
    split_markdown_into_sections,
)

EXPECTED_DOCUMENTS = {"energy.md", "food.md", "transport.md", "waste.md", "water.md"}


# ---------------------------------------------------------------------------
# Loading and chunking
# ---------------------------------------------------------------------------
def test_all_five_documents_are_loaded(knowledge_base: KnowledgeBase):
    assert set(knowledge_base.documents) == EXPECTED_DOCUMENTS


def test_documents_are_not_empty(knowledge_dir: Path):
    for path in sorted(knowledge_dir.glob("*.md")):
        assert len(path.read_text(encoding="utf-8").split()) > 300, path.name


def test_every_document_produces_several_chunks(knowledge_base: KnowledgeBase):
    counts = {}
    for chunk in knowledge_base.chunks:
        counts[chunk.document] = counts.get(chunk.document, 0) + 1
    assert set(counts) == EXPECTED_DOCUMENTS
    assert all(count >= 2 for count in counts.values())


def test_chunk_ids_are_unique(knowledge_base: KnowledgeBase):
    ids = [chunk.chunk_id for chunk in knowledge_base.chunks]
    assert len(ids) == len(set(ids))


def test_chunks_carry_their_source_and_heading(knowledge_base: KnowledgeBase):
    for chunk in knowledge_base.chunks:
        assert chunk.document.endswith(".md")
        assert chunk.heading
        assert chunk.word_count >= MIN_CHUNK_WORDS


def test_chunk_text_respects_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = chunk_text(text, chunk_size_words=100, overlap_words=20)

    assert all(len(chunk.split()) <= 100 for chunk in chunks)
    # 400 words, step 80 -> windows at 0, 80, 160, 240, 320
    assert len(chunks) == 5
    # The overlap is real: the tail of one window starts the next.
    first_tail = chunks[0].split()[-20:]
    second_head = chunks[1].split()[:20]
    assert first_tail == second_head


def test_chunk_text_returns_single_chunk_for_short_text():
    assert chunk_text("one two three", 100, 10) == ["one two three"]


def test_chunk_text_handles_empty_text():
    assert chunk_text("", 100, 10) == []


@pytest.mark.parametrize(
    "size,overlap",
    [(100, 100), (100, 150), (0, 0)],
)
def test_chunk_text_rejects_invalid_settings(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("some words here", size, overlap)


def test_markdown_sections_split_on_headings():
    markdown = "# Title\nintro text\n\n## First\nbody one\n\n## Second\nbody two\n"
    sections = split_markdown_into_sections(markdown, "demo.md")
    headings = [heading for heading, _ in sections]
    assert headings == ["Title", "First", "Second"]
    assert sections[1][1] == "body one"


def test_missing_directory_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_chunks(tmp_path / "does-not-exist")


def test_empty_directory_raises(tmp_path: Path):
    with pytest.raises(ValueError, match="No Markdown documents"):
        load_chunks(tmp_path)


# ---------------------------------------------------------------------------
# Retrieval quality
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "question,expected_document",
    [
        ("How can I reduce my electricity use at home?", "energy.md"),
        ("How do I cut standby power consumption?", "energy.md"),
        ("What is the best way to insulate a water heater?", "energy.md"),
        ("How can I lower my air conditioning bill?", "energy.md"),
        ("How much CO2 does a flight produce?", "transport.md"),
        ("Should I buy an electric car?", "transport.md"),
        ("What is the most efficient way to drive and save fuel?", "transport.md"),
        ("How do I start composting food scraps?", "waste.md"),
        ("Is recycling plastic actually useful?", "waste.md"),
        ("What can I put in the recycling bin?", "waste.md"),
        ("How can I save water in the bathroom?", "water.md"),
        ("How do I fix a leaking toilet?", "water.md"),
        ("Which foods have the lowest carbon footprint?", "food.md"),
        ("Is a plant-based diet better for the environment?", "food.md"),
    ],
)
def test_expected_document_ranks_first(
    knowledge_base: KnowledgeBase, question: str, expected_document: str
):
    ranked = knowledge_base.search_documents(question, top_k=5)
    assert ranked, f"no document retrieved for {question!r}"
    assert ranked[0].document == expected_document, (
        f"{question!r} ranked {[item.document for item in ranked]}"
    )


def test_chunk_search_returns_relevant_chunks_with_sources(knowledge_base: KnowledgeBase):
    results = knowledge_base.search("how do I start composting kitchen scraps?", top_k=3)

    assert results
    assert results[0].document == "waste.md"
    for result in results:
        assert result.document.endswith(".md")
        assert 0 < result.score <= 1.0
        assert result.chunk.text.strip()


def test_chunk_search_is_sorted_by_score(knowledge_base: KnowledgeBase):
    results = knowledge_base.search("water saving tips", top_k=5)
    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)


def test_chunk_search_respects_top_k(knowledge_base: KnowledgeBase):
    assert len(knowledge_base.search("energy", top_k=2)) <= 2
    assert len(knowledge_base.search("energy", top_k=10)) <= 10


def test_chunk_search_returns_both_scores(knowledge_base: KnowledgeBase):
    result = knowledge_base.search("solar panels for a house", top_k=1)[0]
    assert result.score >= result.cosine * 0.7 - 1e-9  # blended keeps the cosine
    assert result.to_dict()["score"] == round(result.score, 4)


@pytest.mark.parametrize("question", ["", "   ", "the and of to"])
def test_empty_or_stopword_query_returns_nothing(
    knowledge_base: KnowledgeBase, question: str
):
    assert knowledge_base.search(question) == []
    assert knowledge_base.search_documents(question) == []


def test_unrelated_query_returns_nothing(knowledge_base: KnowledgeBase):
    # Words the knowledge base never uses: no grounded answer is possible.
    assert knowledge_base.search("quantum chromodynamics hamiltonian") == []


def test_search_documents_is_sorted_and_unique(knowledge_base: KnowledgeBase):
    ranked = knowledge_base.search_documents("reducing household emissions", top_k=5)
    assert len({item.document for item in ranked}) == len(ranked)
    assert [item.score for item in ranked] == sorted(
        [item.score for item in ranked], reverse=True
    )


def test_summary_reports_the_index_shape(knowledge_base: KnowledgeBase):
    summary = knowledge_base.summary()
    assert summary["documents"] == 5
    assert summary["chunks"] == knowledge_base.chunk_count
    assert summary["vocabulary_size"] > 100
