import numpy as np
import librosa as lb
from typing import Tuple, Optional, Dict, List
from collections import Counter
from tqdm import tqdm
import pandas as pd
from sklearn.model_selection import train_test_split
import json

from config import SAMPLE_RATE, DURATION_TOLERANCE, DURATION, TRAIN_SIZE, TEST_SIZE, RANDOM_STATE

# ---------------------------------------------------------------------------
# Duration standardization
# ---------------------------------------------------------------------------

def signal_stretching(signal: np.ndarray, rate: float, target_len: int) -> np.ndarray:
    """Time-stretch a signal and force it to exactly `target_len` samples.

    Time stretching changes duration without changing pitch, so the stretched
    audio keeps the spectral character the features depend on. Rounding inside
    the stretch can still land a sample or two off, hence the final trim/pad.

    Args:
        signal: 1-D audio samples.
        rate: Stretch factor. Values below 1 lengthen the signal, above 1
            shorten it. Must be > 0.
        target_len: Exact output length in samples.

    Returns:
        1-D array of exactly `target_len` samples.

    Raises:
        ValueError: If `rate` is not positive or `target_len` is not positive.
    """
    if rate <= 0:
        raise ValueError(f"'rate'({rate}) must be greater than 0")
    if target_len <= 0:
        raise ValueError(f"'target_len'({target_len}) must be greater than 0")

    stretched_signal = lb.effects.time_stretch(signal, rate=rate)

    if len(stretched_signal) > target_len:
        stretched_signal = stretched_signal[:target_len]
    elif len(stretched_signal) < target_len:
        stretched_signal = np.pad(stretched_signal, (0, target_len - len(stretched_signal)))

    return stretched_signal


def _duration_status(signal_len: int, target_len: int, tolerance_len: int) -> str:
    """Decide what duration standardization does to a clip of `signal_len` samples."""
    if signal_len < target_len:
        return "stretched" if signal_len + tolerance_len >= target_len else "dropped"
    if signal_len > target_len:
        return "truncated"
    return "unchanged"


def _duration_standardization_one(
    sample: Dict, target_len: int, tolerance_len: int, sample_rate: int, s_duration: float
) -> Tuple[Optional[Dict], str]:
    """Standardize one record. Returns (record or None, status)."""
    signal = sample["signal"]
    signal_len = len(signal)
    status = _duration_status(signal_len, target_len, tolerance_len)

    if status == "stretched":
        rate = (signal_len / sample_rate) / s_duration
        return {**sample, "signal": signal_stretching(signal, rate, target_len)}, status
    if status == "dropped":
        return None, status
    if status == "truncated":
        # Copy, so the slice does not keep the longer original buffer alive.
        return {**sample, "signal": signal[:target_len].copy()}, status
    return sample, status


def _print_duration_summary(kept: int, total: int, counts: Counter, estimated: bool = False) -> None:
    """Print how many clips duration standardization keeps, stretches and drops."""
    prefix = "[filter_by_duration]" if estimated else "[duration_standarization]"
    print(
        f"{prefix} kept {kept}/{total} samples "
        f"(stretched {counts['stretched']}, truncated {counts['truncated']}, "
        f"dropped {counts['dropped']})"
    )


def duration_standarization(
    data: List[Dict],
    sample_rate: int = SAMPLE_RATE,
    tolerance: float = DURATION_TOLERANCE,
    s_duration: float = DURATION,
    desc:str = "Dataset"
) -> List[Dict]:
    """Force every sample to the same duration, dropping those too far off.

    Samples that are short by no more than `tolerance` are stretched up to
    length. Anything shorter than that is discarded rather than padded with
    silence, which would be an artefact the classifier could learn instead of
    the real signal.

    Runs in the calling process: only the stretched clips do real work, and
    shipping every signal to a worker and back would cost more than that work
    and briefly double the memory held.

    Args:
        data: Records from `read_dataset`.
        sample_rate: Sampling rate in Hz, used to convert seconds to samples.
        tolerance: How short a sample may be, **in seconds**, and still be
            stretched. The default of 0.01 s is strict; raise it if the drop
            count printed below is higher than you expect.
        s_duration: Target duration in seconds.

    Returns:
        A new list of records, each with a signal of exactly
        ``sample_rate * s_duration`` samples. Input records are not mutated.
    """

    target_len: int = int(sample_rate * s_duration)
    tolerance_len: int = int(sample_rate * tolerance)

    outputs = [
        _duration_standardization_one(sample, target_len, tolerance_len, sample_rate, s_duration)
        for sample in tqdm(data, desc=f"duration standardization on {desc}")
    ]

    result = [record for record, _ in outputs if record is not None]
    _print_duration_summary(len(result), len(data), Counter(status for _, status in outputs))
    return result


def filter_by_duration(
    data: List[Dict],
    sample_rate: int = SAMPLE_RATE,
    tolerance: float = DURATION_TOLERANCE,
    s_duration: float = DURATION,
) -> List[Dict]:
    """Drop the records `duration_standarization` would drop, using metadata only.

    Applies the same rule to the header-derived ``n_samples`` of each
    `scan_dataset` record, so clips can be excluded before any audio is
    loaded. The stretch or truncation itself happens later, per clip, in the
    extraction workers.

    Args:
        data: Records from `scan_dataset`.
        sample_rate: Sampling rate in Hz, used to convert seconds to samples.
        tolerance: How short a sample may be, in seconds, and still be kept.
        s_duration: Target duration in seconds.

    Returns:
        The records that survive, in their original order.
    """
    target_len: int = int(sample_rate * s_duration)
    tolerance_len: int = int(sample_rate * tolerance)

    statuses = [_duration_status(r["n_samples"], target_len, tolerance_len) for r in data]
    result = [r for r, status in zip(data, statuses) if status != "dropped"]

    _print_duration_summary(len(result), len(data), Counter(statuses), estimated=True)
    return result

# ---------------------------------------------------------------------------
# Class balancing and partitioning
# ---------------------------------------------------------------------------

def _stratified_split(df: pd.DataFrame, train_size, seed: int, stratify_col: str = "source"):
    """Split a DataFrame, falling back to unstratified when stratifying fails.

    Stratifying needs at least two rows per class and at least as many rows
    per side as there are classes, which a small or lopsided source mix can
    violate. Rather than crash the run, fall back and say so.

    Args:
        df: Rows to split.
        train_size: Fraction or absolute row count for the first half.
        seed: Random state.
        stratify_col: Column whose distribution should be preserved.

    Returns:
        Tuple ``(left, right)`` of DataFrames.
    """
    try:
        return train_test_split(
            df, train_size=train_size, random_state=seed, stratify=df[stratify_col]
        )
    except ValueError as err:
        print(f"[_stratified_split] stratify on '{stratify_col}' failed ({err}); splitting unstratified")
        return train_test_split(df, train_size=train_size, random_state=seed)


def class_balancing(data: List[Dict], n_per_source: int, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Cap every source at `n_per_source` rows, so no generator dominates.

    Args:
        data: AI records from `read_dataset`.
        n_per_source: Maximum rows to keep per source. Sources with fewer rows
            are kept whole. Must be > 0.
        seed: Random state for the per-source sampling.

    Returns:
        DataFrame holding the sampled rows from every source.

    Raises:
        ValueError: If `data` is empty or `n_per_source` is not positive.
    """
    if not data:
        raise ValueError("'data' is empty, nothing to balance")
    if n_per_source <= 0:
        raise ValueError(
            f"'n_per_source'({n_per_source}) must be greater than 0; "
            "the human class may be too small relative to the number of AI sources"
        )

    df = pd.DataFrame(data)
    sampled = [
        group.sample(n=min(len(group), n_per_source), random_state=seed)
        for _, group in df.groupby("source")
    ]

    return pd.concat(sampled, ignore_index=True)



# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def normalize(data: np.ndarray) -> np.ndarray:
    """Peak-normalize a signal to the range [-1, 1].

    Dividing by the peak *absolute* value keeps the waveform centred; dividing
    by the raw maximum would shift asymmetric signals and flip any signal
    whose maximum is negative.

    Args:
        data: 1-D audio samples.

    Returns:
        The scaled signal, or the input unchanged when it is empty or
        digitally silent, since neither can be scaled.
    """
    if data.size == 0:
        return data

    peak = float(np.max(np.abs(data)))
    if peak == 0.0:
        return data

    return data / peak

def fit_scaler(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-feature mean and std, and optionally save them as JSON.

    Fit on the training features only, then reuse the result for the test
    features, so no test information leaks into training.

    Args:
        data: Training features of shape ``(n_samples, n_features)``.
        path: JSON file to save to. ``None`` skips saving.

    Returns:
        ``(mean, std)``, each of shape ``(n_features,)``. A std of zero
        (constant feature) is replaced by 1 to avoid dividing by zero.
    """
    mean = np.mean(data, axis=0, dtype=np.float32)
    std = np.std(data, axis=0, dtype=np.float32)
    std[std == 0] = 1.0
    
    return mean, std


def z_score_standardization(data: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Scale features to zero mean and unit variance: ``(data - mean) / std``.

    Args:
        data: Features of shape ``(n_samples, n_features)``.
        mean: Per-feature mean from `fit_scaler` or `load_scaler`.
        std: Per-feature std from `fit_scaler` or `load_scaler`.

    Returns:
        float32 array with the same shape as `data`.
    """
    return ((data - mean) / std).astype(np.float32)