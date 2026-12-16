from typing import Any

class Word:
    text: str
    start: float
    end: float

class _LongformASR:
    def forward(self, features: Any, lengths: Any) -> tuple[Any, Any]: ...
    def _decode_head(
        self, head: Any, decoding: Any, encoded: Any, encoded_lengths: Any, wav_lengths: Any, word_timestamps: bool
    ) -> list[tuple[str, list[Word] | None]]: ...

class GigaAMASR(_LongformASR):
    head: Any
    decoding: Any

class GigaAMDualASR(_LongformASR):
    heads: dict[str, Any]
    decodings: dict[str, Any]

def load_model(model_name: str, *, device: Any, download_root: str) -> object: ...
