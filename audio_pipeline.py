"""Connect the dataset table, the preprocessing functions and the audio files.

    records = to_records(add_audio_info(load_dataset()))
    records = filter_by_duration(records)          # header info only, no audio
    for sample in iter_prepared(records):          # audio read here, one by one
        sample["signal"], sample["label"]

The whole dataset is about 21 GB, so signals are never all held in memory.
"""

import warnings

import pandas as pd

import config
from config import DURATION, DURATION_TOLERANCE, SAMPLE_RATE
from data_loader import load_audio
from feature_extraction import cqcc, lfcc, mfcc
from preprocessing import _duration_standardization_one, normalize


def to_records(dataset):
    """Turn the table from add_audio_info() into the list of dicts that
    preprocessing.py works with. Unreadable files are left out."""
    if "n_samples" not in dataset.columns:
        raise ValueError("'n_samples' is missing, run add_audio_info(dataset) first")

    unreadable = int(dataset["n_samples"].isna().sum())
    if unreadable:
        warnings.warn(f"Skipped {unreadable} unreadable file(s)", stacklevel=2)

    return dataset[dataset["n_samples"].notna()].to_dict("records")


def load_standardized(record):
    """Load one record's audio and fix its duration, without normalizing.

    Returns a new record with a "signal" key.
    """
    sample = {**record, "signal": load_audio(record["path"])}
    sample, status = _duration_standardization_one(
        sample,
        int(SAMPLE_RATE * DURATION),
        int(SAMPLE_RATE * DURATION_TOLERANCE),
        SAMPLE_RATE,
        DURATION,
    )
    if status == "dropped":
        raise ValueError(f"Too short, run filter_by_duration first: {record['path']}")

    return sample


def load_prepared(record):
    """Load one record's audio, fix its duration, then peak-normalize it.

    Returns a new record with a "signal" key. Normalizing comes last because
    stretching and trimming both change the peak.
    """
    sample = load_standardized(record)
    return {**sample, "signal": normalize(sample["signal"])}


class PreparedAudio:
    """Prepared samples, loaded one at a time each time they are looped over.

    Unlike a generator it can be looped over again, for example once for each
    kind of feature.
    """

    def __init__(self, records):
        if isinstance(records, pd.DataFrame):
            records = records.to_dict("records")
        self.records = list(records)

    def __len__(self):
        return len(self.records)

    def __iter__(self):
        return map(load_prepared, self.records)


def iter_prepared(records):
    """Return the prepared samples of `records`, see PreparedAudio.

    `records` is a list of records or a DataFrame such as `train` or `test`.
    Passing an earlier result returns it unchanged, so a notebook cell with
    train = iter_prepared(train) can be run twice.
    """
    if isinstance(records, PreparedAudio):
        return records
    if not isinstance(records, (list, pd.DataFrame)):
        # Turning a generator into a list would load every clip into memory.
        raise TypeError(
            f"Expected a list of records or a DataFrame, got {type(records).__name__}. "
            "Run the data splitting cell again to get the table back."
        )
    return PreparedAudio(records)


def compute_feature(signal, name):
    """Compute "mfcc", "lfcc" or "cqcc" with the settings from config.py.

    Returns an array of shape (coefficients, frames).
    """
    if name == "mfcc":
        return mfcc(
            signal,
            SAMPLE_RATE,
            n_fft=config.N_FFT,
            hop_length=config.HOP_LENGTH,
            win_length=config.WIN_LENGTH,
            n_mels=config.N_MELS,
            n_mfcc=config.N_MFCC,
            f_min=config.F_MIN,
        )
    if name == "lfcc":
        return lfcc(
            signal,
            SAMPLE_RATE,
            n_fft=config.N_FFT,
            hop_length=config.HOP_LENGTH,
            win_length=config.WIN_LENGTH,
            n_filter=config.N_FILTER,
            n_lfcc=config.N_LFCC,
            f_min=config.F_MIN,
        )
    if name == "cqcc":
        return cqcc(
            signal,
            SAMPLE_RATE,
            f_min=config.CQT_F_MIN,
            n_bins=config.CQT_N_BINS,
            bins_per_octave=config.BINS_PER_OCTAVE,
            hop_length=config.CQT_HOP_LENGTH,
            n_cqcc=config.N_CQCC,
        )
    raise ValueError(f"'name'({name}) must be 'mfcc', 'lfcc' or 'cqcc'")
