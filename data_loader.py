"""Find and load the audio dataset.

Expected layout, one sub-folder per source:

    dataset/
        audio_ldm2/xxxx.wav
        music_caps/xxxx.wav
        ...

Which folders are used, and which class each belongs to, is set in config.py.
"""

import warnings
from pathlib import Path

import librosa
import pandas as pd
import soundfile as sf

import config

PROJECT_ROOT = Path(__file__).resolve().parent
AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg"}

CLASS_SOURCES = {
    "AI": config.AI_SOURCES,
    "Human": config.HUMAN_SOURCES,
}


def find_audio_files(folder):
    """Return every audio file in `folder` and its sub-folders, sorted."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")

    files = sorted(
        path for path in folder.rglob("*") if path.suffix.lower() in AUDIO_EXTENSIONS
    )
    if not files:
        raise ValueError(f"No audio files in: {folder}")
    return files


def load_dataset(root=config.DATASET, class_sources=None):
    """List the dataset as a table with one row per file. No audio is read.

    Columns:
        path      full path to the audio file
        source    folder name, e.g. "mustango"
        label     class name, e.g. "AI" or "Human"
        track_id  file name without extension. The same id in several sources
                  means the same caption, so use it as the group when splitting.
    """
    # A relative root is relative to the project, so this also works when the
    # notebook or script is started from another directory.
    root = PROJECT_ROOT / root
    class_sources = CLASS_SOURCES if class_sources is None else class_sources

    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root}")

    rows = []
    used = set()
    for label, sources in class_sources.items():
        for source in sources:
            if source in used:
                raise ValueError(f"Source listed more than once: {source}")
            used.add(source)
            for path in find_audio_files(root / source):
                rows.append((str(path), source, label, path.stem))

    unused = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name not in used)
    if unused:
        warnings.warn(f"Folders not assigned to a class, skipped: {unused}", stacklevel=2)

    return pd.DataFrame(rows, columns=["path", "source", "label", "track_id"])


def load_audio(path, sample_rate=config.SAMPLE_RATE, duration=None):
    """Read one file as a mono float32 array at `sample_rate`.

    `duration` (seconds) keeps only the start of longer clips. Shorter clips
    are returned as they are, without padding.
    """
    with sf.SoundFile(path) as file:
        frames = -1 if duration is None else round(duration * file.samplerate)
        signal = file.read(frames, dtype="float32", always_2d=True).mean(axis=1)
        original_rate = file.samplerate

    if original_rate != sample_rate:
        signal = librosa.resample(signal, orig_sr=original_rate, target_sr=sample_rate)
    return signal


def iter_audio(dataset, **load_options):
    """Yield (row, signal) one file at a time, so memory use stays small."""
    for row in dataset.itertuples(index=False):
        yield row, load_audio(row.path, **load_options)
