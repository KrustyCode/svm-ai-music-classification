"""Plot waveforms and cepstral features (MFCC, LFCC, CQCC)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import config
from audio_pipeline import compute_feature, load_prepared, load_standardized
from config import SAMPLE_RATE
from feature_extraction import summarize_features
from preprocessing import normalize

WAVE_COLOR = "#2a78d6"
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
MUTED_TEXT = "#52514e"
GRID = "#e1e0d9"

MAX_CLIPS = 12
MAX_BINS = 1_000

# Coefficient colors: blue is negative, red is positive, gray is zero.
COEFFICIENT_COLORS = LinearSegmentedColormap.from_list(
    "coefficient", ["#104281", "#2a78d6", "#f0efec", "#e34948", "#8a1c1c"]
)


def plot_waveform(signal, ax, sample_rate=SAMPLE_RATE, start=0.0):
    """Draw one signal on `ax`. `start` (s) is the time of its first sample.

    A long signal is drawn as the minimum and maximum of each small block, so
    that no peak is lost. A short one is drawn sample by sample.
    """
    block = len(signal) // MAX_BINS
    if block < 2:
        ax.plot(start + np.arange(len(signal)) / sample_rate, signal, color=WAVE_COLOR, lw=1.2)
    else:
        edges = np.arange(0, len(signal), block)
        low = np.minimum.reduceat(signal, edges)
        high = np.maximum.reduceat(signal, edges)
        ax.fill_between(start + edges / sample_rate, low, high, color=WAVE_COLOR, lw=0.4)

    ax.set_facecolor(SURFACE)
    ax.set_xlim(start, start + len(signal) / sample_rate)
    ax.tick_params(colors=MUTED_TEXT, labelsize=8, length=0)
    ax.spines[:].set_visible(False)
    ax.set_yticks([-1, 0, 1])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _as_record_list(records):
    """Accept one record, a list of records or a DataFrame."""
    if isinstance(records, dict):
        return [records]
    if isinstance(records, pd.Series):
        return [records.to_dict()]
    if isinstance(records, pd.DataFrame):
        return records.to_dict("records")
    if isinstance(records, list):
        return records
    raise TypeError(
        f"Expected a record, a list of records or a DataFrame, got {type(records).__name__}. "
        "If you wrote train = iter_prepared(train), use another name for the result."
    )


def plot_normalization(records, start=0.0, seconds=None):
    """Show each clip before (left) and after (right) peak normalization.

    Both sides of a row share one amplitude scale, so they can be compared
    directly. `start` and `seconds` zoom in on part of the clip. The peaks
    printed above the plots are always those of the whole clip.
    """
    records = _as_record_list(records)
    if not records:
        raise ValueError("No clips to plot")
    if len(records) > MAX_CLIPS:
        raise ValueError(f"{len(records)} clips is too many, choose at most {MAX_CLIPS}")

    first = int(start * SAMPLE_RATE)
    last = None if seconds is None else first + int(seconds * SAMPLE_RATE)

    fig, axes = plt.subplots(
        len(records),
        2,
        figsize=(11, 1.9 * len(records) + 0.6),
        sharey="row",
        squeeze=False,
        facecolor=SURFACE,
        layout="constrained",
    )

    for row, record in zip(axes, records):
        before = load_standardized(record)["signal"]
        after = normalize(before)
        if first < 0 or len(before[first:last]) == 0:
            raise ValueError(f"Nothing to show from {start} s for {seconds} s")

        name = f"{record['label']} · {record['source']} · {record['track_id']}"
        for ax, signal, stage in zip(row, (before, after), ("Before", "After")):
            plot_waveform(signal[first:last], ax, start=start)
            peak = np.max(np.abs(signal))
            ax.set_title(f"{stage}, peak {peak:.3f}", loc="right", fontsize=9, color=MUTED_TEXT)
        row[0].set_title(name, loc="left", fontsize=9, color=TEXT, parse_math=False)
        limit = 1.08 * max(1.0, np.max(np.abs(before)))
        row[0].set_ylim(-limit, limit)
        row[0].set_ylabel("Amplitude", fontsize=8, color=MUTED_TEXT)

    for ax in axes[-1]:
        ax.set_xlabel("Time (s)", fontsize=8, color=MUTED_TEXT)
    plt.show()


HOPS = {"mfcc": config.HOP_LENGTH, "lfcc": config.HOP_LENGTH, "cqcc": config.CQT_HOP_LENGTH}


def _color_limit(features):
    """Return the largest absolute value the colors should cover.

    Coefficient 0 (overall loudness) is far larger than the others and would
    wash them out, so it is left out. It then shows in the strongest color.
    """
    others = features[1:] if len(features) > 1 else features
    limit = float(np.percentile(np.abs(others), 99.5))
    return limit if limit > 0 else 1.0


def _draw_coefficients(features, hop, limit, ax):
    """Draw one (coefficients, frames) array on `ax` and return the image."""
    n_coefficients, n_frames = features.shape
    half_frame = hop / SAMPLE_RATE / 2
    image = ax.imshow(
        features,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap=COEFFICIENT_COLORS,
        vmin=-limit,
        vmax=limit,
        extent=(-half_frame, (2 * n_frames - 1) * half_frame, -0.5, n_coefficients - 0.5),
    )
    ax.set_yticks(range(0, n_coefficients, 5))
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED_TEXT, labelsize=8, length=0)
    ax.spines[:].set_visible(False)
    return image


def plot_spectrogram(records, kinds=("mfcc", "lfcc", "cqcc"), start=0.0, seconds=None):
    """Show the MFCC, LFCC and CQCC coefficients of each clip, one row per clip.

    Above every plot are the shape of the features, (coefficients, frames), and
    the shape they have after summarize_features().

    `records` is a sample from iter_prepared(), a record, a list of them or a
    DataFrame. `kinds` is one of "mfcc", "lfcc" and "cqcc", or a list of them.
    `start` and `seconds` zoom in on part of the clip. The shapes are always
    those of the whole clip. Clips share one color scale per kind.
    """
    records = _as_record_list(records)
    kinds = [kinds] if isinstance(kinds, str) else list(kinds)
    if not records or not kinds:
        raise ValueError("No clips or no kinds to plot")
    if len(records) > MAX_CLIPS:
        raise ValueError(f"{len(records)} clips is too many, choose at most {MAX_CLIPS}")
    for kind in kinds:
        if kind not in HOPS:
            raise ValueError(f"'kinds' contains {kind!r}, choose from {list(HOPS)}")
    if start < 0 or start >= config.DURATION or (seconds is not None and seconds <= 0):
        raise ValueError(f"Nothing to show from {start} s for {seconds} s")

    table = []
    for record in records:
        sample = record if "signal" in record else load_prepared(record)
        table.append([compute_feature(sample["signal"], kind) for kind in kinds])

    end = config.DURATION if seconds is None else min(config.DURATION, start + seconds)
    fig, axes = plt.subplots(
        len(records),
        len(kinds),
        figsize=(11 if len(kinds) == 1 else 5 * len(kinds), 2.8 * len(records) + 0.4),
        squeeze=False,
        facecolor=SURFACE,
        layout="constrained",
    )

    for column, kind in enumerate(kinds):
        limit = max(_color_limit(row[column]) for row in table)
        for row, record in enumerate(records):
            features, ax = table[row][column], axes[row, column]
            image = _draw_coefficients(features, HOPS[kind], limit, ax)
            ax.set_xlim(start, end)

            name = f"{record['label']} · {record['source']} · {record['track_id']}"
            shapes = f"features {features.shape}, summarized {summarize_features(features).shape}"
            title = f"{kind.upper()}: {shapes}"
            if column == 0:
                title = f"{name}\n{title}"
            ax.set_title(title, loc="left", fontsize=9, color=TEXT, parse_math=False)

        axes[-1, column].set_xlabel("Time (s)", fontsize=8, color=MUTED_TEXT)
        bar = fig.colorbar(
            image, ax=axes[:, column], pad=0.01, aspect=20 * len(records), extend="both",
            extendfrac=0.03 / len(records),
        )
        bar.ax.tick_params(colors=MUTED_TEXT, labelsize=8, length=0)
        bar.outline.set_visible(False)

    for ax in axes[:, 0]:
        ax.set_ylabel("Coefficient", fontsize=8, color=MUTED_TEXT)
    plt.show()
