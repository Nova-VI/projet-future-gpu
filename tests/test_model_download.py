from pathlib import Path
import importlib.util


spec = importlib.util.spec_from_file_location("gpu_download", Path(__file__).resolve().parents[1] / "scripts/download_gpu_models.py")
download = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download)


def test_resume_cleans_segments_left_before_interrupted_assembly(monkeypatch, tmp_path):
    partial = tmp_path / "weights.part"
    partial.write_bytes(b"0123456789")
    segments = tmp_path / "weights.part.segments"
    segments.mkdir()
    (segments / "0").write_bytes(b"0123456789")

    class Response:
        status_code = 206
        content = b"abcdefghij"

        def raise_for_status(self):
            pass

    def get(url, headers, timeout):
        assert headers["Range"] == "bytes=10-19"
        return Response()

    monkeypatch.setattr(download.requests, "get", get)
    download.download_ranges("https://example.invalid/weights", partial, 20)
    assert partial.read_bytes() == b"0123456789abcdefghij"
    assert not segments.exists()


def test_invalid_range_length_is_retried(monkeypatch, tmp_path):
    partial = tmp_path / "weights.part"
    calls = []

    class Response:
        status_code = 206

        def raise_for_status(self):
            pass

    def get(*args, **kwargs):
        calls.append(1)
        response = Response()
        response.content = b"bad" if len(calls) == 1 else b"0123456789"
        return response

    monkeypatch.setattr(download.requests, "get", get)
    monkeypatch.setattr(download.time, "sleep", lambda _: None)
    download.download_ranges("https://example.invalid/weights", partial, 10)
    assert partial.read_bytes() == b"0123456789"
    assert len(calls) == 2
