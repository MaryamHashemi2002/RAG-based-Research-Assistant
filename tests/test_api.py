import json

from fastapi.testclient import TestClient

import src.api.main as api
from src.generation.pipeline import Answer

client = TestClient(api.app)  # no "with": skips the model warm-up


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_ask_returns_answer_and_passes_filters(monkeypatch, tmp_path):
    seen = {}

    def fake_ask(question, **filters):
        seen.update(filters)
        return Answer(question, "An answer [1].", "ok", sources=[{"n": 1}], cited=[1])

    monkeypatch.setattr(api, "ask", fake_ask)
    monkeypatch.setattr(api, "LOG_FILE", tmp_path / "log.jsonl")
    response = client.post("/ask", json={"question": "What?", "year_min": 2020})
    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "ok" and body["cited"] == [1]
    assert seen == {"year_min": 2020}
    assert (tmp_path / "log.jsonl").exists()


def test_too_long_question_is_rejected():
    assert client.post("/ask", json={"question": "x" * 1001}).status_code == 422


def test_papers_are_sorted_by_year(monkeypatch, tmp_path):
    path = tmp_path / "metadata.json"
    path.write_text(
        json.dumps([{"id": "b", "title": "B", "year": 2021}, {"id": "a", "title": "A", "year": 2019}]),
        encoding="utf-8",
    )
    monkeypatch.setattr(api, "METADATA", path)
    assert [p["id"] for p in client.get("/papers").json()] == ["a", "b"]
    