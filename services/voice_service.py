"""
voice_service.py
Speech-to-text — lazy loads Whisper only when actually needed.
Model is cached so it is not re-downloaded on every call.
"""

import os
import tempfile
import functools

SUPPORTED_AUDIO_FORMATS = {"wav", "mp3", "m4a"}

try:
    from faster_whisper import WhisperModel as _FasterWhisperModel
    _BACKEND = "faster_whisper"
except ImportError:
    try:
        import whisper as _openai_whisper
        _BACKEND = "openai_whisper"
    except ImportError:
        _BACKEND = None

# Module-level model cache — loaded once, reused forever
_cached_model = None


def is_voice_available() -> bool:
    return _BACKEND is not None


def _get_model():
    """Return cached Whisper model, loading it on first call only."""
    global _cached_model
    if _cached_model is None:
        if _BACKEND == "faster_whisper":
            _cached_model = _FasterWhisperModel("base", device="cpu", compute_type="int8")
        elif _BACKEND == "openai_whisper":
            _cached_model = _openai_whisper.load_model("base")
    return _cached_model


def transcribe_audio(audio_bytes: bytes, filename: str) -> str:
    """
    Transcribe audio bytes to text.
    Model is loaded lazily on first call, then cached for subsequent calls.
    """
    if not is_voice_available():
        raise RuntimeError(
            "No Whisper backend installed. Run: pip install faster-whisper"
        )

    ext = os.path.splitext(filename)[-1].lower().lstrip(".")
    if ext not in SUPPORTED_AUDIO_FORMATS:
        raise ValueError(f"Unsupported audio format '.{ext}'. Use wav, mp3, or m4a.")

    with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        model = _get_model()
        if _BACKEND == "faster_whisper":
            segments, _ = model.transcribe(tmp_path, beam_size=5)
            return " ".join(seg.text.strip() for seg in segments).strip()
        else:
            result = model.transcribe(tmp_path)
            return result.get("text", "").strip()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
