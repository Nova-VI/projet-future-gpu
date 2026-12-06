import json
import hashlib

from rag5g import llm


def test_local_backend_cache_works_without_loading_model(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "CACHE", tmp_path)
    backend = llm.TransformersLocal("test/model")
    calls = []

    def complete(system, user):
        calls.append((system, user))
        return llm.Completion("Grounded answer", "test/model", 10, 2)

    monkeypatch.setattr(backend, "_complete", complete)
    assert not backend.complete("system", "question").cached
    again = backend.complete("system", "question")
    assert again.cached and again.text == "Grounded answer"
    assert len(calls) == 1
    assert backend._model is None


def test_cache_identity_separates_generation_settings_and_revisions(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "DATA", tmp_path)
    folder = tmp_path / "models/test--model"
    folder.mkdir(parents=True)
    provenance = folder / "snapshot-provenance.json"
    provenance.write_text(json.dumps({"revision": "revision-a"}))
    monkeypatch.setenv("RAG5G_MAX_NEW_TOKENS", "768")
    a = llm.TransformersLocal("test/model")
    monkeypatch.setenv("RAG5G_MAX_NEW_TOKENS", "1024")
    b = llm.TransformersLocal("test/model")
    provenance.write_text(json.dumps({"revision": "revision-b"}))
    c = llm.TransformersLocal("test/model")
    assert len({a.spec, b.spec, c.spec}) == 3
    assert not a.metered


def test_interrupted_cache_is_preserved_and_regenerated(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "CACHE", tmp_path)
    backend = llm.TransformersLocal("test/model")
    key = hashlib.sha256(json.dumps([backend.spec, "system", "question"]).encode()).hexdigest()
    path = tmp_path / key[:2] / f"{key}.json"
    path.parent.mkdir()
    path.write_text('{"text":')
    monkeypatch.setattr(backend, "_complete", lambda *a: llm.Completion("Recovered", "test/model"))
    assert backend.complete("system", "question").text == "Recovered"
    assert path.with_suffix(".corrupt").read_text() == '{"text":'
    assert json.loads(path.read_text())["text"] == "Recovered"
    assert not list(tmp_path.rglob("*.tmp"))
