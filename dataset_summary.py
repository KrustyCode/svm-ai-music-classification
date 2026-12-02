"""Print an overview of the dataset: distribution, audio format and duration."""

import math
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import soundfile as sf

import config

# Opening thousands of files is mostly waiting, so threads make it much faster.
READER_THREADS = 16

INFO_COLUMNS = ["sample_rate", "channels", "duration", "n_samples"]


def read_audio_info(path):
    """Return the values of INFO_COLUMNS for one file, from its header.

    `n_samples` is the length load_audio() will return, that is, after
    resampling to config.SAMPLE_RATE. Returns missing values if the file cannot
    be opened. No audio is decoded.
    """
    try:
        info = sf.info(path)
    except sf.LibsndfileError:
        return None, None, None, None
    n_samples = math.ceil(info.frames * config.SAMPLE_RATE / info.samplerate)
    return info.samplerate, info.channels, info.frames / info.samplerate, n_samples


def add_audio_info(dataset):
    """Return a copy of `dataset` with the INFO_COLUMNS added (duration in s)."""
    # Drop earlier results first, so a notebook cell can be run twice.
    dataset = dataset.drop(columns=INFO_COLUMNS, errors="ignore")

    with ThreadPoolExecutor(READER_THREADS) as pool:
        records = list(pool.map(read_audio_info, dataset["path"]))

    info = pd.DataFrame(
        records,
        columns=INFO_COLUMNS,
        index=dataset.index,
    )
    # Int64 and Float64 can hold missing values without changing the numbers.
    info = info.astype(
        {"sample_rate": "Int64", "channels": "Int64", "duration": "Float64", "n_samples": "Int64"}
    )
    return dataset.join(info)


def count_files(dataset, columns):
    """Return the number and percentage of files for each value of `columns`."""
    table = dataset.groupby(columns, sort=False).size().to_frame("files")
    table["percent"] = (100 * table["files"] / len(dataset)).round(2)
    return table


def duration_stats(dataset, min_duration=config.DURATION):
    """Return duration statistics per source, in seconds.

    The last column counts the clips shorter than `min_duration`.
    """
    durations = dataset.groupby(["label", "source"], sort=False)["duration"]
    table = durations.agg(["min", "mean", "median", "max"]).astype("Float64").round(2)
    table[f"under_{min_duration}s"] = durations.agg(lambda d: (d < min_duration).sum()).astype(int)
    return table


def print_summary(dataset):
    """Print every section. `dataset` must come from add_audio_info()."""
    sections = {
        "Class distribution": count_files(dataset, ["label"]),
        "Source distribution": count_files(dataset, ["label", "source"]),
        "Sample rate (Hz)": count_files(dataset, ["source", "sample_rate"])[["files"]],
        "Channels (1 = mono, 2 = stereo)": count_files(dataset, ["source", "channels"])[["files"]],
        "Duration (s)": duration_stats(dataset),
    }

    print(f"Total files: {len(dataset):,}")
    for title, table in sections.items():
        print(f"\n{title}\n{'-' * len(title)}")
        print(table.reset_index().to_string(index=False))

    unreadable = dataset.loc[dataset["duration"].isna(), "path"]
    print(f"\nUnreadable files: {len(unreadable)}")
    for path in unreadable:
        print(f"  {path}")


if __name__ == "__main__":
    from data_loader import load_dataset

    print_summary(add_audio_info(load_dataset()))
