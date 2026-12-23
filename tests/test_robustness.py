"""Bad input, abandoned requests and the way back from the CPU fallback."""

from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace
from typing import Any
import wave
import weakref

import av
from fastapi.testclient import TestClient
import pytest

from asr_api import server
from asr_api.audio import AudioInfo


def _oom() -> RuntimeError:
    return RuntimeError("CUDA out of memory")


class Model:
    def __init__(self, name: str, device: str, compute_type: str) -> None:
        self.device = device


def test_a_non_ascii_token_is_unauthorised_and_not_an_error(monkeypatch):
    monkeypatch.setattr(server.settings, "api_token", "секрет")
    monkeypatch.setattr(server, "probe_audio", lambda _path: AudioInfo(duration=1.0, channels=1))
    monkeypatch.setattr(server, "_transcribe_file", lambda _job: {"text": "ok", "duration": 1.0, "segments": 0})
    files = {"file": ("a.wav", b"audio")}
    with TestClient(server.app) as client:
        wrong = client.post("/transcribe", headers={b"Authorization": "Bearer другой".encode()}, files=files)
        right = client.post("/transcribe", headers={b"Authorization": "Bearer секрет".encode()}, files=files)
    assert (wrong.status_code, right.status_code) == (401, 200)


@pytest.mark.parametrize("name", ["gigaam_batch_size", "transcribe_workers"])
@pytest.mark.parametrize("value", ["abc", "0", "-1"])
def test_a_bad_number_in_the_environment_becomes_the_default(monkeypatch, name, value):
    settings = type(server.settings)
    monkeypatch.setenv(name.upper(), value)
    assert getattr(settings(_env_file=None), name) == settings.model_fields[name].default


def test_a_file_that_is_not_audio_is_a_client_error(monkeypatch):
    class Decoding(Model):
        def transcribe(self, audio: str, **_options: Any):
            with av.open(audio):
                raise AssertionError("must not open")

    monkeypatch.setattr(server, "_build_model", Decoding)
    with TestClient(server.app) as client:
        response = client.post("/transcribe", files={"file": ("a.wav", b"this is not audio")})
    assert response.status_code == 400
    assert "a.wav" in response.json()["detail"]


def test_a_file_without_sound_is_a_client_error(tmp_path):
    path = tmp_path / "silent.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=25)
        stream.width = stream.height = 16
        stream.pix_fmt = "yuv420p"
        container.mux(stream.encode(av.VideoFrame(16, 16, "yuv420p")))
        container.mux(stream.encode(None))
    with TestClient(server.app) as client:
        response = client.post("/transcribe", files={"file": ("silent.mp4", path.read_bytes())})
    assert response.status_code == 400
    assert "no audio stream" in response.json()["detail"]


def test_a_request_that_timed_out_in_the_queue_is_not_transcribed(monkeypatch):
    started, release = threading.Event(), threading.Event()
    seen: list[str] = []

    def transcribe(job: server.TranscriptionJob) -> dict[str, Any]:
        seen.append(job.filename)
        started.set()
        assert release.wait(5)
        return {"text": "ok", "duration": 1.0, "segments": 0}

    monkeypatch.setattr(server, "probe_audio", lambda _path: AudioInfo(duration=1.0, channels=1))
    monkeypatch.setattr(server, "_transcribe_file", transcribe)

    def post(client: TestClient, name: str, timeout: float) -> int:
        params = {"timeout_seconds": timeout}
        return client.post("/transcribe", params=params, files={"file": (name, b"audio")}).status_code

    with TestClient(server.app) as client, ThreadPoolExecutor(1) as pool:
        first = pool.submit(post, client, "first", 5)
        assert started.wait(5)
        assert post(client, "abandoned", 0.1) == 504
        release.set()
        assert first.result() == 200
        assert post(client, "last", 5) == 200
    assert seen == ["first", "last"]


def test_the_gpu_model_is_gone_before_the_cpu_one_is_built(monkeypatch):
    gpu: list[weakref.ref[Model]] = []

    def build(name: str, device: str, compute_type: str) -> Model:
        if device == "cpu":
            assert gpu[0]() is None, "the failed GPU model still holds its memory"
        instance = Model(name, device, compute_type)
        gpu.append(weakref.ref(instance))
        return instance

    def run(instance: Model) -> str:
        if instance.device != "cpu":
            raise _oom()
        return "done"

    monkeypatch.setattr(server.settings, "device", "cuda")
    monkeypatch.setattr(server, "_build_model", build)
    assert server._run_with_cuda_fallback(run, what="test") == "done"


def test_workers_that_run_out_of_memory_together_share_one_cpu_model(monkeypatch):
    built: list[str] = []
    both = threading.Barrier(2, timeout=5)

    def build(name: str, device: str, compute_type: str) -> Model:
        built.append(device)
        return Model(name, device, compute_type)

    def run(instance: Model) -> str:
        if instance.device != "cpu":
            both.wait()
            raise _oom()
        return "done"

    monkeypatch.setattr(server.settings, "device", "cuda")
    monkeypatch.setattr(server, "_build_model", build)
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(server._run_with_cuda_fallback, run, what="test") for _ in range(2)]
        assert [job.result() for job in jobs] == ["done", "done"]
    assert built == ["cuda", "cpu"]


def test_a_resident_model_returns_to_the_gpu_when_memory_is_free(monkeypatch):
    full = True

    def build(name: str, device: str, compute_type: str) -> Model:
        if device == "cuda" and full:
            raise _oom()
        return Model(name, device, compute_type)

    monkeypatch.setattr(server.settings, "device", "cuda")
    monkeypatch.setattr(server, "_build_model", build)
    on_cpu = server._load_model_sync()
    assert server._return_to_gpu_sync() is False
    assert server.model is on_cpu and server.model_cpu_fallback

    full = False
    assert server._return_to_gpu_sync() is True
    assert server.model_device == "cuda" and not server.model_cpu_fallback
    assert server._return_to_gpu_sync() is False


def test_a_probe_keeps_the_idle_clock_of_a_recording_that_ended_meanwhile(monkeypatch):
    def probe() -> dict[str, Any]:
        server.transcriptions_done += 1
        server.model_last_used = 50.0
        return {}

    monkeypatch.setattr(server, "_run_probe", probe)
    with TestClient(server.app) as client:
        server._load_model_sync()
        server.model_last_used = 1.0
        client.get("/health")
        assert server.model_last_used == 50.0


def test_the_whole_path_still_reads_a_real_wav(monkeypatch, tmp_path):
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as sink:
        sink.setparams((1, 2, 16000, 0, "NONE", ""))
        sink.writeframes(bytes(32000))

    class Quiet(Model):
        def transcribe(self, _audio: str, **_options: Any):
            return iter([]), SimpleNamespace(duration=1.0, language="ru")

    monkeypatch.setattr(server, "_build_model", Quiet)
    with TestClient(server.app) as client:
        assert client.post("/transcribe", files={"file": ("a.wav", path.read_bytes())}).status_code == 200
