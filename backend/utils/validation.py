"""Checks an uploaded audio file and decodes it into a mono signal."""
from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import UploadFile

from backend.utils.audio_file import is_mp3_in_wav, is_truncated, looks_like_wav
from backend.utils.errors import ErrorCode, api_error
from config import DURATION, DURATION_TOLERANCE, SAMPLE_RATE
from data_loader import load_audio

# Keep in sync with LIMITS in frontend/src/constants/errors.ts.
MAX_SIZE = 10 * 1024 * 1024                  # bytes, exactly 10 MB is still accepted
ALLOWED_EXTENSION = ".wav"
ALLOWED_FORMATS = ("WAV", "WAVEX", "RF64")   # libsndfile's names; the content, not the extension
SILENCE_THRESHOLD = 1e-3                     # peak amplitude (-60 dB)


def is_silent(signal: np.ndarray) -> bool:
    """True if nothing can be heard. A constant offset (DC) is not sound."""
    return signal.size == 0 or np.max(np.abs(signal - signal.mean())) < SILENCE_THRESHOLD


def check_content(raw: bytes) -> None:
    """Reject content that is not a complete WAV file, whatever its extension says."""
    # Decided here first: libsndfile's MP3 decoder would print about the content
    # of other files in the server log.
    if not looks_like_wav(raw) or is_mp3_in_wav(raw):
        raise api_error(415, ErrorCode.UNSUPPORTED_FORMAT, "The content is not WAV audio")

    try:
        audio_format = sf.info(BytesIO(raw)).format          # reads the header only
    except RuntimeError:
        raise api_error(422, ErrorCode.CORRUPT_FILE, "The WAV file is damaged")

    if audio_format not in ALLOWED_FORMATS:
        raise api_error(415, ErrorCode.UNSUPPORTED_FORMAT, "The content is not WAV audio")
    if is_truncated(raw):
        raise api_error(422, ErrorCode.CORRUPT_FILE, "The WAV file is cut off")


def decode(raw: bytes) -> np.ndarray:
    """Decode the first `DURATION` seconds, with the loader the training data went through.

    Only the part that is classified is read, *before* resampling. A long
    recording and its first 10 seconds therefore give exactly the same signal.
    """
    try:
        signal = load_audio(BytesIO(raw), duration=DURATION)
    except Exception:
        raise api_error(422, ErrorCode.CORRUPT_FILE, "The audio could not be decoded")
    if not np.isfinite(signal).all():
        raise api_error(422, ErrorCode.CORRUPT_FILE, "The audio contains invalid samples")
    return signal


def validate_file(file: UploadFile) -> np.ndarray:
    """Check an upload and decode it.

    Returns:
        Mono float32 signal at ``SAMPLE_RATE``, at most about ``DURATION`` seconds.

    Raises:
        HTTPException: with ``detail={"code", "message"}`` (see `errors`):
            415 UNSUPPORTED_FORMAT, 413 FILE_TOO_LARGE, and 422 for
            CORRUPT_FILE, DURATION_TOO_SHORT and SILENT_AUDIO.
    """
    if Path(file.filename or "").suffix.lower() != ALLOWED_EXTENSION:
        raise api_error(415, ErrorCode.UNSUPPORTED_FORMAT, "Only WAV files are accepted")

    raw = file.file.read(MAX_SIZE + 1)
    if len(raw) > MAX_SIZE:
        raise api_error(413, ErrorCode.FILE_TOO_LARGE, f"File larger than {MAX_SIZE // 1024 ** 2} MB")

    check_content(raw)
    signal = decode(raw)

    # The same tolerance as the training data, where clips that are up to 0.02 s
    # short are stretched to the full duration.
    if len(signal) + int(SAMPLE_RATE * DURATION_TOLERANCE) < int(SAMPLE_RATE * DURATION):
        raise api_error(422, ErrorCode.DURATION_TOO_SHORT, f"The recording must last at least {DURATION:g} seconds")

    if is_silent(signal):
        raise api_error(422, ErrorCode.SILENT_AUDIO, "The recording is silent")

    return signal
