"""API web com um transcritor falso (não carrega modelo)."""

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from transcritor.audio import AudioError
from transcritor.engine import Options, TranscriptionResult
from transcritor.postprocess import Segment
from transcritor.web import JobManager, clean_filename, create_app


class FakeTranscriber:
    def __init__(self, fail: bool = False, delay: float = 0.0):
        self.opt = Options(hotwords="Base")
        self.model_name, self.device, self.compute_type = "falso", "cpu", "int8"
        self.fail, self.delay = fail, delay
        self.calls = []

    def load(self):
        pass

    def transcribe_file(self, path, progress=None):
        assert Path(path).exists()
        self.calls.append((Path(path), self.opt.language, self.opt.hotwords))
        time.sleep(self.delay)
        if progress:
            progress(0.5)
        if self.fail:
            raise AudioError(f"falha ao decodificar: '{path}'")
        segments = [Segment(0.0, 1.0, "Olá, mundo.", language="pt"), Segment(5.0, 6.0, "Tudo bem?", language="pt")]
        return TranscriptionResult(
            segments=segments, language="pt", language_probability=0.99, duration=6.0, speech_duration=2.0,
            model="falso", device="cpu", compute_type="int8", elapsed=0.2, language_seconds={"pt": 2.0},
        )


def make_client(tmp_path, transcriber=None, max_bytes=1024 * 1024, **kw):
    manager = JobManager(transcriber or FakeTranscriber(), tmp_path, **kw)
    return TestClient(create_app(manager, max_bytes)), manager


def wait_done(client, job_id, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        data = client.get(f"/api/transcricoes/{job_id}").json()
        if data["status"] in ("done", "error"):
            return data
        time.sleep(0.02)
    raise AssertionError("a transcrição não terminou a tempo")


def send(client, content=b"RIFF....audio", name="reuniao.m4a", **fields):
    return client.post("/api/transcricoes", files={"arquivo": (name, content)}, data=fields)


def test_page_and_status(tmp_path):
    client, _ = make_client(tmp_path)
    with client:
        page = client.get("/")
        assert page.status_code == 200 and "transcritor" in page.text
        assert page.headers["x-content-type-options"] == "nosniff"
        status = client.get("/api/status").json()
        assert status["max_bytes"] == 1024 * 1024


def test_full_flow(tmp_path):
    fake = FakeTranscriber()
    client, _ = make_client(tmp_path, fake)
    with client:
        res = send(client, idioma="pt", termos="Kubernetes")
        assert res.status_code == 202
        job = wait_done(client, res.json()["id"])

    assert job["status"] == "done" and job["filename"] == "reuniao.m4a"
    result = job["result"]
    assert [p["text"] for p in result["paragraphs"]] == ["Olá, mundo.", "Tudo bem?"]
    assert result["paragraphs"][1]["start"] == 5.0
    assert result["language"] == "pt" and result["duration"] == 6.0
    path, language, hotwords = fake.calls[0]
    assert language == "pt" and hotwords == "Base Kubernetes"
    assert path.suffix == ".m4a" and not path.exists()  # upload apagado depois de transcrever
    assert list(tmp_path.iterdir()) == []


def test_audio_error_is_friendly_and_cleans_up(tmp_path):
    client, _ = make_client(tmp_path, FakeTranscriber(fail=True))
    with client:
        job = wait_done(client, send(client).json()["id"])
    assert job["status"] == "error"
    assert job["error"] == "Não foi possível ler este arquivo. Verifique se é um áudio ou vídeo válido."
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({"content": b"x" * 2048}, 413),
        ({"content": b""}, 400),
        ({"idioma": "fr"}, 400),
    ],
)
def test_rejects_bad_uploads(tmp_path, kwargs, code):
    client, _ = make_client(tmp_path, max_bytes=1024)
    with client:
        res = send(client, **kwargs)
    assert res.status_code == code
    assert res.json()["detail"]
    assert list(tmp_path.iterdir()) == []  # nada fica no disco


def test_missing_file_field(tmp_path):
    client, _ = make_client(tmp_path)
    with client:
        assert client.post("/api/transcricoes", data={"idioma": "pt"}).status_code == 400


def test_queue_limit(tmp_path):
    client, _ = make_client(tmp_path, max_queue=0)
    with client:
        assert send(client).status_code == 503


def test_unknown_and_expired_jobs(tmp_path):
    client, manager = make_client(tmp_path, retention=0)
    with client:
        assert client.get("/api/transcricoes/nao-existe").status_code == 404
        job_id = send(client).json()["id"]
        end = time.time() + 5
        while manager.jobs.get(job_id) and manager.jobs[job_id].finished is None and time.time() < end:
            time.sleep(0.02)
        assert client.get(f"/api/transcricoes/{job_id}").status_code == 404


def test_queue_position(tmp_path):
    client, _ = make_client(tmp_path, FakeTranscriber(delay=0.3))
    with client:
        first = send(client).json()["id"]
        second = send(client).json()
        assert second["status"] == "queued" and second["ahead"] >= 1
        wait_done(client, first)
        assert wait_done(client, second["id"])["status"] == "done"


def test_clean_filename():
    assert clean_filename("C:\\Users\\x\\Áudio final.mp3") == "Áudio final.mp3"
    assert clean_filename("../../etc/passwd") == "passwd"
    assert clean_filename("\x00\x1f") == "arquivo"
