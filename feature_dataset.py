"""Extract the features of a whole partition and keep them on disk.

    train_data = load_or_extract(train, "train")
    test_data = load_or_extract(test, "test")

    train_data["mfcc"]     (clips, 40), one summarized row per clip
    train_data["y"]        1 for AI, -1 for Human, see config.LABEL_TO_INT
    train_data["groups"]   caption id, for a K-fold split without leakage
    train_data["sources"]  folder name, for example "mustango"
"""

import json
import os

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

import config
from audio_pipeline import compute_feature, iter_prepared, load_prepared
from data_loader import PROJECT_ROOT
from feature_extraction import summarize_features

# Every setting in config.py that changes the feature values.
SETTING_NAMES = [
    "FEATURES", "SAMPLE_RATE", "DURATION", "DURATION_TOLERANCE",
    "N_FFT", "WIN_LENGTH", "HOP_LENGTH", "N_MELS", "N_MFCC", "N_FILTER", "N_LFCC", "F_MIN",
    "CQT_F_MIN", "CQT_N_BINS", "BINS_PER_OCTAVE", "CQT_HOP_LENGTH", "N_CQCC", "LABEL_TO_INT",
]  # fmt: skip


def current_settings():
    """Return the settings of this process that change the feature values."""
    return {name: getattr(config, name) for name in SETTING_NAMES}


def extract_record(record, settings=None):
    """Return the summarized features of one clip, {name: vector}.

    `settings` are those of the notebook. A parallel worker reads config.py by
    itself, so it stops here rather than use other settings than the notebook.
    """
    if settings is not None and settings != current_settings():
        raise RuntimeError(
            "config.py and the running notebook have different settings. "
            "Edit config.py, save it, restart the kernel and run all cells."
        )
    signal = load_prepared(record)["signal"]
    return {name: summarize_features(compute_feature(signal, name)) for name in config.FEATURES}


def extract_all(audio, n_jobs=4):
    """Extract every clip of `audio`, in order. See the top of this file.

    `audio` is what iter_prepared() returns, a DataFrame or a list of records.
    """
    records = iter_prepared(audio).records
    if not records:
        raise ValueError("No clips to extract")

    settings = current_settings()
    jobs = (delayed(extract_record)(record, settings) for record in records)
    results = Parallel(n_jobs=n_jobs, return_as="generator")(jobs)
    rows = list(tqdm(results, total=len(records), desc="Extracting"))

    data = {name: np.stack([row[name] for row in rows]) for name in config.FEATURES}
    data["y"] = np.array([config.LABEL_TO_INT[r["label"]] for r in records])
    data["groups"] = np.array([r["track_id"] for r in records])
    data["sources"] = np.array([r["source"] for r in records])
    return data


def _fingerprint(audio):
    """Describe the clips and settings a saved file was made from."""
    clips = [[r["source"], r["track_id"]] for r in iter_prepared(audio).records]
    return json.dumps([current_settings(), clips], sort_keys=True)


def load_or_extract(audio, name, n_jobs=4, force=False):
    """Load features/<name>.npz, or extract and save it when that is needed.

    It is extracted again when the clips, their order or a setting in config.py
    changed. Changes to the code of the features or to the audio files cannot
    be noticed: use force=True after those.
    """
    folder = PROJECT_ROOT / config.FEATURE_FOLDER
    path = folder / f"{name}.npz"
    fingerprint = _fingerprint(audio)

    if path.exists() and not force:
        with np.load(path) as saved:
            data = dict(saved)
        if str(data.pop("fingerprint", "")) == fingerprint:
            print(f"Loaded {len(data['y'])} clips from {path}")
            return data
        print(f"The clips or the settings changed, extracting '{name}' again")

    data = extract_all(audio, n_jobs)

    # Write to another file first, so an interruption cannot leave a broken one.
    folder.mkdir(exist_ok=True)
    unfinished = folder / f"{name}.unfinished.npz"
    np.savez(unfinished, fingerprint=np.array(fingerprint), **data)
    os.replace(unfinished, path)
    print(f"Saved {len(data['y'])} clips to {path}")
    return data
