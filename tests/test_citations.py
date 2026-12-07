from src.generation.citations import extract_citations
from src.generation.pipeline import ask

CHUNKS = [
    {"title": "A", "page": 1, "year": 2020, "paper_id": "a", "chunk_id": "a_0", "text": "alpha"},
    {"title": "B", "page": 2, "year": 2021, "paper_id": "b", "chunk_id": "b_0", "text": "beta"},
]


def retrieve(question, k, **filters):
    return CHUNKS[:k]


def test_extracts_single_and_adjacent_markers():
    assert extract_citations("A [1] and B [2][3].", 3) == [1, 2, 3]


def test_extracts_comma_lists():
    assert extract_citations("see [1, 3]", 3) == [1, 3]


def test_ignores_out_of_range_and_text_brackets():
    assert extract_citations("[7] [Zhu et al. 2004] [0]", 3) == []


def test_no_citations():
    assert extract_citations("plain text", 3) == []


def test_cited_sources_are_flagged():
    result = ask("q?", retrieve=retrieve, llm=lambda m: "Answer [2].")
    assert result.cited == [2]
    assert [s["cited"] for s in result.sources] == [False, True]
    assert result.sources[1]["chunk_id"] == "b_0"