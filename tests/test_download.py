import hashlib
import http.client
import io
import json
import zipfile

import pytest

from rag5g import ingest
from rag5g.config import Document


def archive_bytes():
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("spec.docx", b"test document")
    return stream.getvalue()


@pytest.fixture
def setup_download(monkeypatch, tmp_path):
    monkeypatch.setattr(ingest, "RAW", tmp_path)
    monkeypatch.setattr(ingest, "registry", lambda: {"base_url": "https://example.invalid"})
    monkeypatch.setattr(ingest.time, "sleep", lambda _: None)
    return tmp_path, Document("test", "TS 23.501", "test", 18, "18.12.0", "23501.zip")


def test_interrupted_download_retries_without_publishing_partial(monkeypatch, setup_download):
    raw, doc = setup_download
    payload = archive_bytes()
    calls = []

    def fetch(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise http.client.IncompleteRead(b"partial", 10)
        return io.BytesIO(payload)

    monkeypatch.setattr(ingest.urllib.request, "urlopen", fetch)
    assert ingest.download(doc).read_bytes() == b"test document"
    assert len(calls) == 2
    assert not list(raw.glob("*.part"))
    assert json.loads((raw / "MANIFEST.json").read_text())["test"]["sha256"] == hashlib.sha256(payload).hexdigest()


def test_existing_partial_archive_is_recovered(monkeypatch, setup_download):
    raw, doc = setup_download
    (raw / "23501.zip").write_bytes(b"broken")
    monkeypatch.setattr(ingest.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(archive_bytes()))
    assert ingest.download(doc).read_bytes() == b"test document"
    assert zipfile.is_zipfile(raw / "23501.zip")


def test_failed_download_keeps_existing_manifest(monkeypatch, setup_download):
    raw, doc = setup_download
    manifest = raw / "MANIFEST.json"
    manifest.write_text('{"original": true}')
    monkeypatch.setattr(ingest.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"bad zip"))
    with pytest.raises(zipfile.BadZipFile):
        ingest.download(doc)
    assert manifest.read_text() == '{"original": true}'
    assert not (raw / "23501.zip").exists()
    assert not list(raw.glob("*.part"))
