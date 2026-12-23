import logging
import math
from typing import Any

from pydantic import ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


logger = logging.getLogger("asr-api.config")


class Settings(BaseSettings):
    port: int = 3373
    whisper_model: str = "large-v3-turbo"
    # Which recogniser serves the requests: faster-whisper or GigaAM (optional extra `gigaam`).
    engine: str = "whisper"
    # Keep the pre-v4 default for existing ENGINE=gigaam installations.
    gigaam_model: str = "v3_e2e_rnnt"
    # Where GigaAM keeps its weights. Empty means ~/.cache/gigaam.
    gigaam_download_root: str = ""
    # Chunks of one recording that go through GigaAM together.
    gigaam_batch_size: int = 16
    # Look for quiet speech with a second pass of the speech detector over the recording
    # brought to one loudness. Without it a quiet voice right after loud sound is skipped.
    gigaam_quiet_speech: bool = True
    gigaam_short_wav: bool = False
    gigaam_short_wav_pack: bool = False
    log_level: str = "INFO"
    device: str = "auto"
    compute_type: str = "int8"
    log_file: str = "logs/asr.log"
    queue_max_size: int = 8
    # Recordings transcribed at the same time. One GPU model serves all of them
    # (CTranslate2 `num_workers`); each takes its own share of VRAM while it runs.
    transcribe_workers: int = 1
    default_timeout_seconds: float = 180.0
    vad_filter: bool = True
    vad_threshold: float = 0.5
    vad_min_silence_duration_ms: int = 500
    vad_speech_pad_ms: int = 200
    condition_on_previous_text: bool = False
    repetition_penalty: float = 1.1
    no_repeat_ngram_size: int = 3
    compression_ratio_threshold: float = 2.2
    log_prob_threshold: float = -1.0
    no_speech_threshold: float = 0.6
    temperature_fallback: bool = True
    hallucination_silence_threshold: float = 1.0
    # CPU threads of faster-whisper and of GigaAM on CPU. 0 leaves the choice to the library.
    cpu_threads: int = 0
    # If >0, automatically unload the model after this many seconds of idle time.
    # Set to 0 to disable automatic unload.
    model_unload_seconds: float = 60.0
    # Run a /health probe only when it does not have to wake a sleeping model.
    health_wake_model: bool = False
    # Fall back to CPU inference when CUDA runs out of memory.
    cuda_oom_fallback_cpu: bool = True
    # Model used by that CPU fallback. Empty keeps WHISPER_MODEL, which is usually
    # far too slow on CPU for the GPU-sized default.
    cpu_fallback_model: str = "small"
    # Compute type for any CPU run. GPU-only types such as int8_float16 are not
    # supported by CTranslate2 on CPU.
    cpu_fallback_compute_type: str = "int8"
    # Upload size cap. 500 MB covers a 2 h call recorded as WAV or MP3.
    max_upload_mb: float = 500.0
    # Longest accepted recording; longer audio is rejected with 413.
    max_audio_seconds: float = 7500.0
    # The wait for a result is max(DEFAULT_TIMEOUT_SECONDS, duration * this value),
    # so a long recording is not cut off by the short default.
    timeout_per_audio_second: float = 1.0
    api_token: str | None = None
    # Backward-compatible alias used by bratishkabot-whisper-server.
    # If API_TOKEN is set, it takes precedence over API_KEY.
    api_key: str | None = None

    @classmethod
    def _default(cls, info: ValidationInfo, value: Any) -> Any:
        assert info.field_name is not None
        default = cls.model_fields[info.field_name].default
        logger.warning(
            "Invalid %s=%r; using default %r",
            info.field_name.upper(),
            value,
            default,
        )
        return default

    @field_validator("device", mode="before")
    @classmethod
    def _valid_device(cls, value: Any, info: ValidationInfo) -> str:
        normalized = str(value).lower().strip()
        return normalized if normalized in {"auto", "cpu", "cuda"} else cls._default(info, value)

    @field_validator("engine", mode="before")
    @classmethod
    def _valid_engine(cls, value: Any, info: ValidationInfo) -> str:
        normalized = str(value).lower().strip()
        return normalized if normalized in {"whisper", "gigaam"} else cls._default(info, value)

    @field_validator("compute_type", "cpu_fallback_compute_type", mode="before")
    @classmethod
    def _valid_compute_type(cls, value: Any, info: ValidationInfo) -> str:
        normalized = str(value).lower().strip()
        valid = {
            "auto",
            "default",
            "int8",
            "int8_float16",
            "int8_float32",
            "int8_bfloat16",
            "int16",
            "float16",
            "float32",
            "bfloat16",
        }
        return normalized if normalized in valid else cls._default(info, value)

    @field_validator(
        "vad_filter",
        "condition_on_previous_text",
        "temperature_fallback",
        "health_wake_model",
        "gigaam_quiet_speech",
        "gigaam_short_wav",
        "gigaam_short_wav_pack",
        "cuda_oom_fallback_cpu",
        mode="before",
    )
    @classmethod
    def _valid_bool(cls, value: Any, info: ValidationInfo) -> bool:
        if isinstance(value, bool):
            return value
        normalized = str(value).lower().strip()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
        return cls._default(info, value)

    @field_validator(
        "port",
        "queue_max_size",
        "gigaam_batch_size",
        "transcribe_workers",
        mode="before",
    )
    @classmethod
    def _valid_positive_int(cls, value: Any, info: ValidationInfo) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return cls._default(info, value)
        return parsed if parsed > 0 else cls._default(info, value)

    @field_validator(
        "vad_min_silence_duration_ms",
        "vad_speech_pad_ms",
        "no_repeat_ngram_size",
        "cpu_threads",
        mode="before",
    )
    @classmethod
    def _valid_nonnegative_int(cls, value: Any, info: ValidationInfo) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return cls._default(info, value)
        return parsed if parsed >= 0 else cls._default(info, value)

    @field_validator("vad_threshold", "no_speech_threshold", mode="before")
    @classmethod
    def _valid_probability(cls, value: Any, info: ValidationInfo) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return cls._default(info, value)
        return parsed if math.isfinite(parsed) and 0 <= parsed <= 1 else cls._default(info, value)

    @field_validator(
        "default_timeout_seconds",
        "repetition_penalty",
        "compression_ratio_threshold",
        "max_upload_mb",
        "max_audio_seconds",
        "timeout_per_audio_second",
        mode="before",
    )
    @classmethod
    def _valid_positive_float(cls, value: Any, info: ValidationInfo) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return cls._default(info, value)
        valid = parsed >= 1 if info.field_name == "repetition_penalty" else parsed > 0
        return parsed if math.isfinite(parsed) and valid else cls._default(info, value)

    @field_validator(
        "log_prob_threshold",
        "model_unload_seconds",
        "hallucination_silence_threshold",
        mode="before",
    )
    @classmethod
    def _valid_finite_float(cls, value: Any, info: ValidationInfo) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return cls._default(info, value)
        if not math.isfinite(parsed):
            return cls._default(info, value)
        if info.field_name in {"model_unload_seconds", "hallucination_silence_threshold"} and parsed < 0:
            return cls._default(info, value)
        return parsed

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()
