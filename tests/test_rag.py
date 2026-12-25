from types import SimpleNamespace as NS

import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient

from fda_rag import answer
from fda_rag.app import app
from fda_rag.ingest import add_lactation, split_text


def test_split_keeps_every_word_and_respects_size():
    text = " ".join(f"Sentence number {i} has some words." for i in range(200))
    chunks = split_text(text, size=50, overlap=0)
    assert " ".join(chunks) == text
    assert max(len(c.split()) for c in chunks) <= 50


def test_lactation_is_recovered_from_parent_section():
    label = {"use_in_specific_populations": ["8.1 Pregnancy A. 8.2 Lactation Risk Summary B. 8.4 Pediatric Use C."]}
    assert add_lactation(label)["lactation"] == ["8.2 Lactation Risk Summary B. "]


def test_brand_names_resolve_and_limit_the_search():
    ix = answer.index()
    assert ix.find_drugs("Can I mix Coumadin and Advil?") == ["warfarin", "ibuprofen"]
    assert {c["drug"] for c in ix.search("Can I mix Coumadin and Advil?")} == {"warfarin", "ibuprofen"}
    assert {c["drug"] for c in ix.search("Zoloft side effects")} == {"sertraline"}


def test_extractive_quotes_are_verbatim():
    r = answer.ask("What is the boxed warning for warfarin?", llm=False)
    assert r["mode"] == "extractive" and r["segments"]
    for s in r["segments"]:
        for c in s["cites"]:
            assert c["quote"] in r["sources"][c["source"]]["text"]


def test_two_drug_question_quotes_the_interaction():
    r = answer.ask("How do Advil and Coumadin interact?", llm=False)
    first = r["segments"][0]
    drug = r["sources"][first["cites"][0]["source"]]["drug"]
    other = {"ibuprofen": "warfarin", "warfarin": "ibuprofen"}[drug]
    assert other in first["cites"][0]["quote"].lower()


def test_unknown_drug_is_flagged():
    r = answer.ask("Is zzyzxamab safe?", llm=False)
    assert "No indexed drug" in r["note"]
    for s in r["segments"]:  # each quote says which drug it is about
        assert s["text"].lower().startswith(r["sources"][s["cites"][0]["source"]]["drug"])


def fake_client(monkeypatch, result):
    def create(**kw):
        fake_client.sent = kw
        if isinstance(result, Exception):
            raise result
        return result
    monkeypatch.setattr(answer, "_client", lambda: NS(beta=NS(messages=NS(create=create))))


def test_claude_citations_are_mapped_to_sources(monkeypatch):
    cite = NS(document_index=2, cited_text="Avoid it.")
    fake_client(monkeypatch, NS(stop_reason="end_turn", content=[
        NS(type="thinking"), NS(type="text", text="Avoid it.", citations=[cite])]))
    r = answer.ask("Can I drink grapefruit juice with simvastatin?")
    assert r["mode"] == "claude"
    assert r["segments"] == [{"text": "Avoid it.", "cites": [{"source": 2, "quote": "Avoid it."}]}]
    docs = fake_client.sent["messages"][0]["content"][:-1]
    assert [d["source"]["data"] for d in docs] == [s["text"] for s in r["sources"]]


@pytest.mark.parametrize("result", [
    NS(stop_reason="refusal", content=[]),
    anthropic.APIConnectionError(request=httpx2.Request("POST", "https://example.com")),
])
def test_claude_failure_falls_back_to_label_text(monkeypatch, result):
    fake_client(monkeypatch, result)
    r = answer.ask("What is losartan used for?")
    assert r["mode"] == "extractive" and "word for word" in r["note"]


def test_api():
    with TestClient(app) as client:
        assert "FDA Label RAG" in client.get("/").text
        assert "metformin" in client.get("/api/drugs").json()
        assert client.post("/api/ask", json={"question": ""}).status_code == 422
