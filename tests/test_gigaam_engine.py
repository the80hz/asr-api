"""Tests for the GigaAM engine: chunk planning, phrases, batching and the server switch.

The model itself is not loaded: these parts are plain Python.
"""

from contextlib import nullcontext
import sys
import wave
from types import SimpleNamespace
from queue import SimpleQueue
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest

from asr_api import server
from asr_api.audio import AudioInfo
from asr_api.chunking import plan_chunks
from asr_api.gigaam_engine import (
    GigaAmModel,
    Info,
    _drop_flash_import_error,
    _short_pcm,
    _torch_threads,
    batches,
    levelled,
    phrases_of_chunk,
    unheard,
)

BUILD_MODEL = server._build_model


def test_speech_shorter_than_a_chunk_is_one_padded_chunk():
    assert plan_chunks([(1.0, 5.0)], duration=10.0) == [(0.7, 5.3)]


def test_padding_takes_at_most_half_of_the_gap_to_the_edge():
    assert plan_chunks([(0.1, 9.95)], duration=10.0) == [(0.05, 9.975)]


def test_long_speech_is_cut_at_the_longest_late_pause():
    speech = [(0.0, 8.0), (8.2, 14.0), (16.0, 20.0), (20.1, 30.0)]

    chunks = plan_chunks(speech, duration=30.0, max_chunk=24.0)

    # The 2 s pause after 14.0 wins over the later 0.1 s one.
    assert chunks == [(0.0, 14.3), (15.7, 30.0)]
    assert all(end - start <= 24.0 for start, end in chunks)


def test_speech_without_pauses_is_cut_into_equal_pieces():
    chunks = plan_chunks([(0.0, 60.0)], duration=60.0, max_chunk=24.0)

    assert len(chunks) == 3
    assert all(end - start <= 24.0 for start, end in chunks)


def test_a_chunk_becomes_phrases_at_pauses_and_times_move_to_the_recording():
    words = [("Алло.", 0.0, 0.4), ("Здравствуйте,", 0.7, 1.3), ("слушаю", 1.4, 1.8), ("Да", 2.6, 2.8)]

    segments = phrases_of_chunk(words, offset=10.0)

    # 0.3 s after a full stop ends the phrase; 0.8 s ends it anywhere.
    assert [s.text for s in segments] == [" Алло.", " Здравствуйте, слушаю", " Да"]
    assert (segments[1].start, segments[1].end) == (10.7, 11.8)
    assert segments[1].words[0].word == " Здравствуйте,"
    assert segments[1].words[0].probability is None


def test_a_dialogue_dash_is_not_a_word():
    segments = phrases_of_chunk([("—", 0.0, 0.1), ("Да.", 0.1, 0.4)], offset=0.0)

    assert [w.word for s in segments for w in s.words] == [" Да."]


def test_a_chunk_of_dashes_gives_no_segment():
    assert phrases_of_chunk([("—", 0.0, 0.1)], offset=0.0) == []


def test_batches_put_chunks_of_similar_length_together():
    chunks = [(0.0, 2.0), (3.0, 23.0), (24.0, 25.0), (26.0, 45.0)]

    assert batches(chunks, 2) == [[(3.0, 23.0), (26.0, 45.0)], [(0.0, 2.0), (24.0, 25.0)]]


def test_gigaam_engine_is_built_from_its_own_settings(monkeypatch):
    built: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    monkeypatch.setattr("asr_api.gigaam_engine.GigaAmModel", lambda *args, **kwargs: built.append((args, kwargs)))
    monkeypatch.setattr(server.settings, "engine", "gigaam")
    monkeypatch.setattr(server.settings, "gigaam_batch_size", 8)
    monkeypatch.setattr(server.settings, "gigaam_download_root", "/models")

    BUILD_MODEL("v3_e2e_rnnt", "cuda", "int8")

    assert built == [
        (
            ("v3_e2e_rnnt", "cuda"),
            {
                "download_root": "/models",
                "batch_size": 8,
                "quiet_speech": True,
                "short_wav": False,
                "short_wav_pack": False,
                "cpu_threads": 0,
            },
        )
    ]


@pytest.mark.parametrize(("name", "language"), [("v3_e2e_rnnt", "ru"), ("v4_rnnt", None)])
def test_gigaam_engine_serves_the_same_endpoint(monkeypatch, name, language):
    class FakeGigaAm:
        def transcribe(self, _audio: Any, **options: Any):
            assert options["hotwords"] == "Иванов"  # accepted, and ignored by the real engine
            segments = phrases_of_chunk([("Добрый", 0.0, 0.3), ("день.", 0.35, 0.6)], offset=1.0)
            return iter(segments), Info(duration=5.0, language=language)

    monkeypatch.setattr(server.settings, "engine", "gigaam")
    monkeypatch.setattr(server.settings, "gigaam_model", name)
    monkeypatch.setattr(server.settings, "model_unload_seconds", 0.0)
    monkeypatch.setattr(server, "_build_model", lambda *_: FakeGigaAm())
    monkeypatch.setattr(server, "_resolve_device", lambda: "cpu")
    monkeypatch.setattr(server, "probe_audio", lambda _path: AudioInfo(duration=5.0, channels=1))

    with TestClient(server.app) as client:
        body = client.post(
            "/v1/audio/transcriptions",
            data={"response_format": "verbose_json", "timestamp_granularities[]": "word", "hotwords": "Иванов"},
            files={"file": ("call.mp3", b"audio")},
        ).json()
        health = client.get("/health").json()

    assert body["text"] == " Добрый день."
    assert body["model"] == name
    assert body["language"] == language
    assert body["segments"][0]["words"] == [
        {"word": " Добрый", "start": 1.0, "end": 1.3, "probability": None},
        {"word": " день.", "start": 1.35, "end": 1.6, "probability": None},
    ]
    assert health["engine"] == "gigaam"
    assert health["model"] == name
    assert health["compute_type"] == "float32"


@pytest.mark.parametrize(("name", "language"), [("v3_e2e_rnnt", "ru"), ("v4_rnnt", None)])
def test_gigaam_batch_decodes_only_formatted_words_and_keeps_offsets(monkeypatch, tmp_path, name, language):
    class Model:
        def forward(self, wav, lengths):
            assert wav.dtype == np.float32
            assert wav.shape == (2, 25600)
            assert lengths == [25600, 17600]
            return "encoded", [40, 28]

        def _decode_head(self, head, decoding, encoded, encoded_lengths, lengths, *, word_timestamps):
            assert (head, decoding) == ("formatted", "tokenizer")
            assert (encoded, encoded_lengths) == ("encoded", [40, 28])
            assert lengths == [25600, 17600] and word_timestamps
            word = SimpleNamespace(text="Hello!", start=0.1, end=0.4)
            return [("Hello!", [word]), ("", [])]

    class Single(Model):
        head = "formatted"
        decoding = "tokenizer"

    class Dual(Model):
        heads = {"e2e": "formatted", "raw": "unused"}
        decodings = {"e2e": "tokenizer", "raw": "unused"}

    def load_model(model_name, *, device, download_root):
        assert model_name == name and device == "cpu" and download_root == str(tmp_path)
        return Dual() if name == "v4_rnnt" else Single()

    threads = [4]
    _torch_threads.cache_clear()
    torch = SimpleNamespace(
        get_num_threads=lambda: threads[-1],
        set_num_threads=threads.append,
        device=str,
        inference_mode=nullcontext,
        tensor=lambda x, device: x,
        from_numpy=lambda x: SimpleNamespace(to=lambda device: x),
    )
    silero = SimpleNamespace(
        load_silero_vad=object,
        get_speech_timestamps=lambda *_args, **_kwargs: [{"start": 1.0, "end": 1.5}, {"start": 26.0, "end": 27.0}],
    )
    package = SimpleNamespace(load_model=load_model, GigaAMASR=Single, GigaAMDualASR=Dual)
    monkeypatch.setitem(sys.modules, "gigaam", package)
    monkeypatch.setitem(sys.modules, "gigaam.encoder", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "silero_vad", silero)

    model = GigaAmModel(name, "cpu", download_root=str(tmp_path), quiet_speech=False)
    segments, info = model.transcribe(np.zeros(30 * 16000, dtype=np.float32), language="ru")
    [only] = segments
    assert info.language == language
    assert only.text == " Hello!"
    assert (only.start, only.end) == pytest.approx((25.8, 26.1))
    # The model gets the threads torch had at first, and the speech detector is back to one.
    assert threads == [4, 4, 1]
    _torch_threads.cache_clear()


@pytest.mark.parametrize(("device", "setting", "expected"), [("cpu", 0, 8), ("cpu", 3, 3), ("cuda", 3, 1)])
def test_only_the_model_on_cpu_gets_several_threads(monkeypatch, tmp_path, device, setting, expected):
    class Asr:
        head = decoding = None

    threads = [8]
    torch = SimpleNamespace(get_num_threads=lambda: threads[-1], set_num_threads=threads.append, device=str)
    package = SimpleNamespace(load_model=lambda *_, **__: Asr(), GigaAMASR=Asr, GigaAMDualASR=type("Dual", (), {}))
    monkeypatch.setitem(sys.modules, "gigaam", package)
    monkeypatch.setitem(sys.modules, "gigaam.encoder", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "silero_vad", SimpleNamespace(load_silero_vad=object))
    monkeypatch.setattr(GigaAmModel, "_warm_up", lambda _self: None)
    _torch_threads.cache_clear()
    try:
        GigaAmModel("v3_e2e_rnnt", device, download_root=str(tmp_path))
        threads.append(1)  # what importing silero_vad does; a reload must not take it for the default
        model = GigaAmModel("v3_e2e_rnnt", device, download_root=str(tmp_path), cpu_threads=setting)
    finally:
        _torch_threads.cache_clear()
    assert model._threads == expected
    with model._model_threads():
        assert threads[-1] == expected
    assert threads[-1] == 1


@pytest.mark.parametrize(
    ("device", "batch_size", "expected"), [("cuda", 16, [1, 2]), ("cuda", 1, [1]), ("cpu", 16, [])]
)
def test_a_model_on_the_gpu_is_warmed_up_while_it_loads(monkeypatch, tmp_path, device, batch_size, expected):
    class Asr:
        head = decoding = None

    seen: list[int] = []

    def recognise(_self: GigaAmModel, waveform: np.ndarray, batch: list[tuple[float, float]]):
        assert waveform.dtype == np.float32 and waveform.any()
        assert all(end * 16000 <= len(waveform) for _start, end in batch)
        seen.append(len(batch))
        return [[] for _ in batch]

    torch = SimpleNamespace(get_num_threads=lambda: 1, device=str)
    package = SimpleNamespace(load_model=lambda *_, **__: Asr(), GigaAMASR=Asr, GigaAMDualASR=type("Dual", (), {}))
    monkeypatch.setitem(sys.modules, "gigaam", package)
    monkeypatch.setitem(sys.modules, "gigaam.encoder", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "silero_vad", SimpleNamespace(load_silero_vad=object))
    monkeypatch.setattr(GigaAmModel, "_recognise", recognise)
    _torch_threads.cache_clear()
    try:
        GigaAmModel("v3_e2e_rnnt", device, download_root=str(tmp_path), batch_size=batch_size)
    finally:
        _torch_threads.cache_clear()
    assert seen == expected


def test_concurrent_calls_get_their_own_speech_detector_and_later_ones_reuse_it():
    engine = object.__new__(GigaAmModel)
    engine._vads = SimpleQueue()
    engine._silero = SimpleNamespace(load_silero_vad=object)
    with engine._vad() as first, engine._vad() as second:
        assert first is not second
    with engine._vad() as again:
        assert again in (first, second)


def test_v4_oom_keeps_the_same_model_on_cpu(monkeypatch):
    monkeypatch.setattr(server.settings, "engine", "gigaam")
    monkeypatch.setattr(server.settings, "gigaam_model", "v4_rnnt")
    monkeypatch.setattr(server.settings, "device", "cuda")
    builds = []

    def build(name, device, compute_type):
        builds.append((name, device, compute_type))
        if device == "cuda":
            raise RuntimeError("CUDA out of memory")
        return object()

    monkeypatch.setattr(server, "_build_model", build)
    server._load_model_sync()
    assert builds == [("v4_rnnt", "cuda", "float16"), ("v4_rnnt", "cpu", "float32")]
    assert server.model_cpu_fallback


def test_unknown_engine_falls_back_to_whisper():
    assert server.settings.__class__(engine="vosk").engine == "whisper"


def test_gigaam_without_its_packages_says_what_to_install(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_gigaam(name: str, *args: Any, **kwargs: Any):
        if name == "gigaam":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_gigaam)
    with pytest.raises(RuntimeError, match="--extra gigaam"):
        GigaAmModel("v3_e2e_rnnt", "cpu")


def test_the_flash_attn_import_error_does_not_pin_the_frames_that_imported_it(monkeypatch):
    import types

    try:
        raise ImportError("No module named 'flash_attn'")
    except ImportError as error:
        stored = error
    assert stored.__traceback__ is not None
    encoder = types.ModuleType("gigaam.encoder")
    encoder.IMPORT_FLASH_ERR = stored  # type: ignore[attr-defined]
    package = types.ModuleType("gigaam")
    package.encoder = encoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gigaam", package)
    monkeypatch.setitem(sys.modules, "gigaam.encoder", encoder)

    _drop_flash_import_error()

    assert stored.__traceback__ is None


def test_levelling_makes_a_quiet_voice_as_loud_as_a_loud_one():
    rate = 16_000
    time = np.arange(rate * 2) / rate
    loud = 0.5 * np.sin(2 * np.pi * 220 * time)
    quiet = 0.01 * np.sin(2 * np.pi * 220 * time)
    silence = np.zeros(rate * 2)
    wave = np.concatenate([loud, quiet, silence]).astype(np.float32)

    out = levelled(wave)

    def rms(part: np.ndarray) -> float:
        return float(np.sqrt((part**2).mean()))

    # Inside each stretch, away from the borders the smoothing blurs.
    loud_out, quiet_out = out[rate // 2 : rate * 3 // 2], out[rate * 5 // 2 : rate * 7 // 2]
    assert rms(quiet_out) == pytest.approx(rms(loud_out), rel=0.05)
    assert rms(quiet) < rms(loud) / 40
    # The gain is capped: silence stays silence.
    assert rms(out[rate * 9 // 2 : rate * 11 // 2]) < 1e-4
    assert out.dtype == np.float32
    assert len(out) == len(wave)


def test_levelling_an_empty_recording_is_itself():
    assert len(levelled(np.zeros(0, dtype=np.float32))) == 0


@pytest.mark.parametrize("windows", [1, 2])
def test_levelling_fewer_than_three_windows_keeps_the_length(windows: int):
    wave = np.full(windows * 8_000, 0.01, dtype=np.float32)

    out = levelled(wave, window=0.5)

    assert out.shape == wave.shape
    assert out.dtype == np.float32
    assert np.all(out > wave)


def test_levelling_a_partial_window_keeps_the_length():
    wave = np.full(8_000 + 3_000, 0.01, dtype=np.float32)

    assert len(levelled(wave, window=0.5)) == len(wave)


def test_of_the_second_look_only_words_in_the_silence_of_the_first_are_kept():
    [found] = phrases_of_chunk(
        [("Центр", 0.0, 0.3), ("иммунологии.", 0.35, 0.9), ("Здравствуйте,", 1.0, 1.5), ("девушка", 1.55, 1.9)],
        offset=20.0,
    )
    heard = [(21.05, 21.5), (21.55, 21.9), (22.4, 22.9)]

    kept = unheard(found, heard)

    # The client's words are in the transcript already; the greeting before them is new.
    assert [segment.text for segment in kept] == [" Центр иммунологии."]
    assert (kept[0].start, kept[0].end) == (20.0, 20.9)
    assert unheard(found, [(19.0, 23.0)]) == []


def test_quiet_speech_setting_reaches_the_engine(monkeypatch):
    built: list[dict[str, Any]] = []
    monkeypatch.setattr("asr_api.gigaam_engine.GigaAmModel", lambda *args, **kwargs: built.append(kwargs))
    monkeypatch.setattr(server.settings, "engine", "gigaam")
    monkeypatch.setattr(server.settings, "gigaam_quiet_speech", False)

    BUILD_MODEL("v3_e2e_rnnt", "cuda", "int8")

    assert built[0]["quiet_speech"] is False
    assert server.settings.__class__().gigaam_quiet_speech is True


def test_short_pcm_checks_layout_and_length(tmp_path):
    path = tmp_path / "voice.wav"
    samples = np.array([-32768, -1, 0, 1, 32767], dtype="<i2")
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        w.writeframes(samples.tobytes())
    assert np.array_equal(_short_pcm(str(path)), samples.astype(np.float32) / 32768.0)
    good = path.read_bytes()
    for bad in (b"", good[:-1], good + b"x", good[:36] + b"LIST" + good[40:]):
        path.write_bytes(bad)
        assert _short_pcm(str(path)) is None
    for offset in (0, 4, 8, 12, 16, 20, 22, 24, 28, 32, 34, 36, 40):
        wrong = bytearray(good)
        wrong[offset] ^= 1
        path.write_bytes(wrong)
        assert _short_pcm(str(path)) is None


@pytest.mark.parametrize(("fast", "same", "expected"), [(False, True, 2), (True, True, 1), (True, False, 2)])
def test_unique_decodes_for_quiet_speech(fast, same, expected):
    engine = object.__new__(GigaAmModel)
    engine._quiet_speech = True
    engine._short_wav_pack = False
    engine._max_chunk = 24
    calls = []

    def speech(waveform, *, threshold):
        return [(0.5, 1.0)] if threshold is None or same else [(1.3, 1.8)]

    def phrases(waveform, chunks):
        calls.append(chunks)
        return phrases_of_chunk([("Hello", 0.1, 0.3)], offset=chunks[0][0])

    engine._sequence_speech = engine._speech = speech
    engine._phrases = phrases
    segments = engine._segments(np.zeros(32000, dtype=np.float32), 2.0, fast=fast)
    assert len(calls) == expected
    assert len(segments) == (1 if same else 2)


def test_short_wav_switch_is_opt_in(monkeypatch):
    cfg = type(server.settings)
    monkeypatch.delenv("GIGAAM_SHORT_WAV", raising=False)
    assert not cfg(_env_file=None).gigaam_short_wav
    monkeypatch.setenv("GIGAAM_SHORT_WAV", "true")
    assert cfg(_env_file=None).gigaam_short_wav


def test_short_wav_dispatch_and_fallback(monkeypatch, tmp_path):
    path = tmp_path / "short.wav"
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        w.writeframes(bytes(32000))
    seen = []

    def record(waveform, duration, *, fast):
        seen.append((fast, duration))
        return []

    engine = object.__new__(GigaAmModel)
    engine._language = None
    engine._segments = record
    engine._short_wav = True
    engine.transcribe(str(path))
    engine.transcribe(np.zeros(8000, dtype=np.float32))
    monkeypatch.setattr("asr_api.gigaam_engine._load", lambda audio: np.zeros(4000, dtype=np.float32))
    engine._short_wav = False
    engine.transcribe(str(path))
    engine._short_wav = True
    path.write_bytes(b"other codec")
    engine.transcribe(str(path))
    assert seen == [(True, 1.0), (False, 0.5), (False, 0.25), (False, 0.25)]


def test_short_wav_sequence_uses_the_shared_detector(monkeypatch):
    detector = object()
    thresholds = []

    def detect(audio, model, **kwargs):
        assert model is detector
        thresholds.append(kwargs.get("threshold"))
        return [{"start": 0.1, "end": 0.8}]

    monkeypatch.setitem(sys.modules, "silero_vad.sequence_vad", SimpleNamespace(get_speech_timestamps_sequence=detect))
    engine = object.__new__(GigaAmModel)
    engine._sequence_vad = detector
    for t in (None, 0.3):
        assert engine._sequence_speech(np.zeros(16000, dtype=np.float32), threshold=t) == [(0.1, 0.8)]
    assert thresholds == [None, 0.3]


@pytest.mark.parametrize(
    ("pack", "size", "duration", "same", "calls"),
    [
        (True, 16, 3.0, False, [2]),
        (True, 16, 3.0, True, [1]),
        (False, 16, 3.0, False, [1, 1]),
        (True, 1, 3.0, False, [1, 1]),
        (True, 16, 12.0, False, [1, 1]),
    ],
)
def test_pack_short_wav_preserves_quiet_offset(pack, size, duration, same, calls):
    engine = object.__new__(GigaAmModel)
    engine._quiet_speech = True
    engine._max_chunk = 24
    engine._short_wav_pack = pack
    engine._batch_size = size
    seen = []

    def speech(waveform, *, threshold):
        return [(0.5, 1.0)] if threshold is None or same else [(1.7, 2.1)]

    def recognise(waveform, batch):
        seen.append(len(batch))
        return [[("Hello", 0.3, 0.6)] for span in batch]

    engine._sequence_speech = speech
    engine._recognise = recognise
    segments = engine._segments(np.zeros(int(16000 * duration), dtype=np.float32), duration, fast=True)
    assert seen == calls
    assert [seg.start for seg in segments] == pytest.approx([0.55] if same else [0.55, 1.7])
