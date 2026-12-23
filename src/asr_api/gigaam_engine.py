"""GigaAM v3 and v4 behind the `transcribe()` interface of faster-whisper.

The server talks to its model through `WhisperModel.transcribe(audio, **options)`, which
returns segments with words and an info object. This class answers the same call, so the
queue, the workers, the channel split and every response format work with either engine.

Silero VAD finds speech, `plan_chunks` merges
it into chunks of at most `max_chunk` seconds cut at pauses, the chunks go through the
model in batches straight from memory, and each chunk is then split into phrases at the
pauses between its words: a segment is a phrase and not 20 s of speech.

GigaAM has no text input: `hotwords`, `initial_prompt` and the decoding options of Whisper
are accepted and ignored. v4 recognises Russian and English without language hints.

The packages are an optional extra (`uv sync --extra gigaam`); nothing here is imported
until the engine is built.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from importlib import import_module
import logging
from pathlib import Path
from queue import Empty, SimpleQueue
import struct
from typing import Any, Generator, Iterator

import numpy as np

from .audio import SAMPLE_RATE
from .chunking import MAX_CHUNK, Span, plan_chunks

logger = logging.getLogger("asr-api.gigaam")

PAUSE = 0.5
"""Seconds of silence between two words that end a phrase."""
SENTENCE_PAUSE = 0.25
"""The same after a word that ends a sentence."""
LEVEL_WINDOW_S = 0.5
"""The stretch of sound brought to one loudness for the second look of the speech detector."""
QUIET_THRESHOLD = 0.3
"""Speech probability that counts as speech in that second look (the detector's own is 0.5)."""
# A dialogue dash comes out of the model as a word of its own.
NOT_A_WORD = "—–- "


@dataclass(frozen=True, slots=True)
class Word:
    """One word in the shape faster-whisper gives it: the text starts with a space."""

    word: str
    start: float
    end: float
    probability: float | None = None


@dataclass(frozen=True, slots=True)
class Segment:
    start: float
    end: float
    text: str
    words: list[Word]
    avg_logprob: float | None = None
    compression_ratio: float | None = None
    no_speech_prob: float | None = None


@dataclass(frozen=True, slots=True)
class Info:
    duration: float
    language: str | None = "ru"


def split_at_pauses(words: list[Word]) -> list[list[Word]]:
    """Phrases of `words`: a new one starts after a pause, a shorter pause ends a sentence."""

    phrases: list[list[Word]] = []
    for word in words:
        if phrases:
            previous = phrases[-1][-1]
            sentence_end = previous.word.endswith((".", "?", "!"))
            if word.start - previous.end < (SENTENCE_PAUSE if sentence_end else PAUSE):
                phrases[-1].append(word)
                continue
        phrases.append([word])
    return phrases


def phrases_of_chunk(words: list[tuple[str, float, float]], *, offset: float) -> list[Segment]:
    """Segments of one recognised chunk; `words` are (text, start, end) inside the chunk."""

    spoken = [
        Word(word=" " + text.strip(), start=offset + start, end=offset + end)
        for text, start, end in words
        if text.strip(NOT_A_WORD)
    ]
    return [
        Segment(start=phrase[0].start, end=phrase[-1].end, text="".join(w.word for w in phrase), words=phrase)
        for phrase in split_at_pauses(spoken)
    ]


def batches(chunks: list[tuple[float, float]], size: int) -> list[list[tuple[float, float]]]:
    """Chunks of similar length side by side: a batch is padded to its longest member."""

    by_length = sorted(chunks, key=lambda chunk: chunk[1] - chunk[0], reverse=True)
    return [by_length[i : i + size] for i in range(0, len(by_length), max(1, size))]


def levelled(
    waveform: np.ndarray, *, window: float = LEVEL_WINDOW_S, target: float = 0.1, ceiling: float = 20.0
) -> np.ndarray:
    """The recording with every `window` seconds brought to the same loudness.

    The gain is capped at `ceiling`, so silence stays silence, and smoothed over three
    windows, so a word is not cut in the middle by a jump of the level.
    """

    size = int(window * SAMPLE_RATE)
    if size <= 0 or not len(waveform):
        return waveform
    frames = np.pad(waveform, (0, (-len(waveform)) % size)).reshape(-1, size)
    rms = np.sqrt((frames**2).mean(axis=1)) + 1e-6
    # Zero-padded "valid" gives one gain per window; mode="same" returns 3 for fewer than 3 windows.
    gain = np.convolve(np.pad(np.minimum(target / rms, ceiling), 1), np.ones(3) / 3, mode="valid")
    return np.clip(frames * gain[:, None], -1.0, 1.0).reshape(-1)[: len(waveform)].astype(np.float32)


def unheard(segment: Segment, heard: list[Span], *, margin: float = 0.15) -> list[Segment]:
    """Phrases of the words of `segment` that no `heard` word overlaps in time."""

    fresh = [
        word
        for word in segment.words
        if not any(start - margin < word.end and word.start < end + margin for start, end in heard)
    ]
    return [
        Segment(start=phrase[0].start, end=phrase[-1].end, text="".join(w.word for w in phrase), words=phrase)
        for phrase in split_at_pauses(fresh)
    ]


class GigaAmModel:
    """A loaded GigaAM model that several threads may call at once."""

    def __init__(
        self,
        name: str,
        device: str,
        *,
        download_root: str | None = None,
        batch_size: int = 16,
        max_chunk: float = MAX_CHUNK,
        quiet_speech: bool = True,
        short_wav: bool = False,
        short_wav_pack: bool = False,
        cpu_threads: int = 0,
    ) -> None:
        try:
            torch = import_module("torch")
            # Asked before silero_vad is imported: that import leaves torch with one thread.
            available = _torch_threads()
            import gigaam

            self._silero = import_module("silero_vad")
        except ImportError as error:
            raise RuntimeError("ENGINE=gigaam needs the optional packages: uv sync --extra gigaam") from error
        _drop_flash_import_error()
        if max_chunk > 30.0:
            raise ValueError("max_chunk must not exceed 30 s")
        self._torch = torch
        self._device = torch.device(device)
        # Only the model on CPU gains from more threads. The speech detector gets slower with them.
        self._threads = (cpu_threads or available) if device == "cpu" else 1
        self._batch_size = max(1, batch_size)
        self._max_chunk = max_chunk
        self._quiet_speech = quiet_speech
        self._short_wav = short_wav and name == "v4_rnnt"
        self._short_wav_pack = short_wav_pack
        root = Path(download_root).expanduser() if download_root else Path.home() / ".cache" / "gigaam"
        root.mkdir(parents=True, exist_ok=True)
        asr = gigaam.load_model(name, device=self._device, download_root=str(root))
        # v4 has two heads but no language classifier. Decode only the formatted
        # result: the raw pass would also run an entire RNN-T decoding loop.
        if isinstance(asr, gigaam.GigaAMDualASR):
            self._head = asr.heads["e2e"]
            self._decoding = asr.decodings["e2e"]
            self._language = None
        elif isinstance(asr, gigaam.GigaAMASR):
            self._head = asr.head
            self._decoding = asr.decoding
            self._language = "ru"
        else:
            raise ValueError(f"GIGAAM_MODEL={name!r} is not a speech recognition model")
        self._asr = asr
        # Silero VAD keeps a recurrent state between calls, so concurrent calls need one each.
        # They are pooled and not bound to threads: the server's idle threads end after 10 s.
        self._vads: SimpleQueue[Any] = SimpleQueue()
        self._vads.put(self._silero.load_silero_vad())
        # The sequence variant passes its state explicitly, so all threads share one.
        self._sequence_vad: Any = None
        if self._short_wav:
            self._sequence_vad = self._silero.load_silero_vad(sequence=True, sampling_rate=SAMPLE_RATE)
        if device == "cuda":
            self._warm_up()

    def _warm_up(self) -> None:
        """Let CUDA prepare its kernels now and not during the first request, which would wait 1.6 s.

        Noise and not silence, so that the decoder has something to do. A batch of two has
        its own preparation of about 0.4 s. A CPU gains nothing from this.
        """

        noise = np.random.default_rng(0).normal(0.0, 0.05, 3 * SAMPLE_RATE).astype(np.float32)
        self._recognise(noise, [(0.0, 3.0)])
        if self._batch_size > 1:
            self._recognise(noise, [(0.0, 3.0), (0.0, 2.0)])

    def transcribe(self, audio: str | np.ndarray, **_options: Any) -> tuple[Iterator[Segment], Info]:
        pcm = _short_pcm(audio) if self._short_wav and isinstance(audio, str) else None
        waveform = _load(audio) if pcm is None else pcm
        duration = len(waveform) / SAMPLE_RATE
        return iter(self._segments(waveform, duration, fast=pcm is not None)), Info(
            duration=duration, language=self._language
        )

    @contextmanager
    def _vad(self) -> Generator[Any]:
        try:
            vad = self._vads.get_nowait()
        except Empty:
            vad = self._silero.load_silero_vad()
        try:
            yield vad
        finally:
            self._vads.put(vad)

    @contextmanager
    def _model_threads(self) -> Generator[None]:
        if self._threads == 1:
            yield
            return
        self._torch.set_num_threads(self._threads)
        try:
            yield
        finally:
            self._torch.set_num_threads(1)

    def _sequence_speech(self, waveform: np.ndarray, *, threshold: float | None) -> list[Span]:
        detect = import_module("silero_vad.sequence_vad").get_speech_timestamps_sequence
        options = {} if threshold is None else {"threshold": threshold}
        found = detect(waveform, self._sequence_vad, sampling_rate=SAMPLE_RATE, return_seconds=True, **options)
        return [(float(s["start"]), float(s["end"])) for s in found]

    def _segments(self, waveform: np.ndarray, duration: float, *, fast: bool = False) -> list[Segment]:
        if not len(waveform):
            return []
        speech = self._sequence_speech if fast else self._speech
        spans = speech(waveform, threshold=None)
        chunks = plan_chunks(spans, duration=duration, max_chunk=self._max_chunk)
        combine = fast and self._quiet_speech and duration < 12 and self._short_wav_pack and self._batch_size >= 2
        segments = [] if combine else self._phrases(waveform, chunks)
        if self._quiet_speech:
            # A second look at the same recording with every moment brought to one loudness:
            # the detector misses a quiet voice next to a loud one (an operator answering
            # right after the music on hold), and the model skips it inside a chunk with a
            # loud voice. The speech of the second look is recognised as chunks of its own,
            # and only the words that fall where the first look left silence are kept:
            # nothing of the first look changes or doubles.
            quiet = speech(levelled(waveform), threshold=QUIET_THRESHOLD)
            extra = plan_chunks(quiet, duration=duration, max_chunk=self._max_chunk)
            if combine and len(chunks) == len(extra) == 1 and chunks != extra:
                # The two views of this utterance share one encoder call. Keep their original offsets.
                primary, secondary = self._recognise(waveform, [chunks[0], extra[0]])
                segments = phrases_of_chunk(primary, offset=chunks[0][0])
                second = phrases_of_chunk(secondary, offset=extra[0][0])
            else:
                if combine:
                    segments = self._phrases(waveform, chunks)
                # Equal boundaries refer to the very same unmodified samples in both passes.
                second = list(segments) if fast and extra == chunks else self._phrases(waveform, extra)
            heard = [(word.start, word.end) for segment in segments for word in segment.words]
            for segment in second:
                segments.extend(unheard(segment, heard))
        return sorted(segments, key=lambda segment: (segment.start, segment.end))

    def _phrases(self, waveform: np.ndarray, chunks: list[Span]) -> list[Segment]:
        segments: list[Segment] = []
        for batch in batches(chunks, self._batch_size):
            for (start, _end), words in zip(batch, self._recognise(waveform, batch), strict=True):
                segments.extend(phrases_of_chunk(words, offset=start))
        return segments

    def _speech(self, waveform: np.ndarray, *, threshold: float | None) -> list[Span]:
        options = {} if threshold is None else {"threshold": threshold}
        with self._vad() as vad:
            found = self._silero.get_speech_timestamps(
                self._torch.from_numpy(waveform), vad, sampling_rate=SAMPLE_RATE, return_seconds=True, **options
            )
        return [(float(s["start"]), float(s["end"])) for s in found]

    def _recognise(
        self, waveform: np.ndarray, batch: list[tuple[float, float]]
    ) -> list[list[tuple[str, float, float]]]:
        """Words of every chunk of the batch, timed from the start of the chunk."""

        torch = self._torch
        pieces = [waveform[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)] for start, end in batch]
        lengths = torch.tensor([len(piece) for piece in pieces], device=self._device)
        padded = np.zeros((len(pieces), max(len(piece) for piece in pieces)), dtype=np.float32)
        for row, piece in enumerate(pieces):
            padded[row, : len(piece)] = piece
        with self._model_threads(), torch.inference_mode():
            # The preprocessor always takes float32. GigaAM handles the encoder dtype.
            wav = torch.from_numpy(padded).to(self._device)
            encoded, encoded_len = self._asr.forward(wav, lengths)
            decoded = self._asr._decode_head(
                self._head, self._decoding, encoded, encoded_len, lengths, word_timestamps=True
            )
        return [[(str(w.text), float(w.start), float(w.end)) for w in (words or [])] for _text, words in decoded]


@cache
def _torch_threads() -> int:
    """The thread count torch chose for this machine, remembered from the first load."""

    return int(import_module("torch").get_num_threads())


def _drop_flash_import_error() -> None:
    """Keep `gigaam.encoder` from pinning the first model in memory forever.

    Without flash_attn the module keeps the ImportError of its import in `IMPORT_FLASH_ERR`.
    The traceback of that error holds the frames of the import, and through `f_back` every
    frame below it: when the module is first imported while a model is being built, that is
    the `__init__` of the model, so unloading it never freed its weights (447 MiB of VRAM
    on the GPU). Importing the module here and dropping the traceback breaks the chain.
    """

    error = getattr(import_module("gigaam.encoder"), "IMPORT_FLASH_ERR", None)
    if isinstance(error, BaseException):
        error.__traceback__ = None


def _short_pcm(path: str) -> np.ndarray | None:
    """Accept only the exact short PCM WAV layout emitted by the station bridge."""
    with open(path, "rb") as source:
        header = source.read(44)
        if len(header) != 44:
            return None
        size = int.from_bytes(header[40:44], "little")
        if not 0 < size <= SAMPLE_RATE * 2 * 35 or size % 2:
            return None
        expected = struct.pack(
            "<4sI8sIHHIIHH4sI",
            b"RIFF",
            size + 36,
            b"WAVEfmt ",
            16,
            1,
            1,
            SAMPLE_RATE,
            SAMPLE_RATE * 2,
            2,
            16,
            b"data",
            size,
        )
        if header != expected:
            return None
        data = source.read(size + 1)
        if len(data) != size:
            return None
        return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def _load(audio: str | np.ndarray) -> np.ndarray:
    """Mono float32 at 16 kHz: a file is decoded and downmixed, an array is one channel already."""

    if isinstance(audio, np.ndarray):
        return np.ascontiguousarray(audio, dtype=np.float32)
    from faster_whisper.audio import decode_audio

    return np.ascontiguousarray(decode_audio(audio, sampling_rate=SAMPLE_RATE), dtype=np.float32)
