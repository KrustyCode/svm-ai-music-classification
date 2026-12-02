"""From-scratch audio feature extraction.

Every transform here is implemented directly from its definition (no librosa
calls) so the intermediate steps stay visible:

    signal -> STFT -> filterbank -> log -> DCT -> cepstral coefficients

Feature entry points: `stft`, `mel_spectrogram`, `mfcc`, `lfcc`, `cqt`,
`cqcc`, `chroma`.

Shape convention
----------------
Every spectrogram-like array is indexed as ``(n_bins, n_frames)``: one column
per time frame.

Docstring convention
--------------------
Args / Returns / Raises sections are standard Google style. Multi-stage
functions additionally carry a `Steps` section that mirrors the numbered
comments in the body, so the code and its description stay in sync.
"""

from functools import lru_cache
from typing import Callable
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.interpolate import CubicSpline


# ---------------------------------------------------------------------------
# Scale conversion utilities
# ---------------------------------------------------------------------------

def complex_to_magnitude(x: np.ndarray) -> np.ndarray:
    """Return the element-wise magnitude |x| of a complex array.

    Args:
        x: Complex (or real) array of any shape.

    Returns:
        Real-valued array with the same shape as `x`.
    """
    return np.abs(x)


def complex_to_power(x: np.ndarray) -> np.ndarray:
    """Return the element-wise power |x|**2 of a complex array.

    Args:
        x: Complex (or real) array of any shape.

    Returns:
        Real-valued array with the same shape as `x`.
    """
    return complex_to_magnitude(x) ** 2


def complex_to_db(x: np.ndarray, ref: float | None = None) -> np.ndarray:
    """Convert a complex array to a decibel-scaled power array.

    Values are floored at 1e-10 before the logarithm so that silent bins
    produce a finite floor instead of -inf.

    Args:
        x: Complex (or real) array of any shape.
        ref: Reference power that maps to 0 dB. Defaults to the peak power
            of `x`, which makes the loudest bin 0 dB.

    Returns:
        Real-valued dB array with the same shape as `x`. An empty input is
        returned unchanged, since a peak reference is undefined for it.
    """
    power = complex_to_power(x)
    if power.size == 0:
        return power
    if ref is None:
        ref = float(np.max(power))
    return 10 * np.log10(np.maximum(power, 1e-10) / ref)


def power_to_db(x: np.ndarray, ref: float | None = None) -> np.ndarray:
    """Convert an already power-scaled array to decibels.

    Args:
        x: Non-negative power values of any shape.
        ref: Reference power that maps to 0 dB. Defaults to ``max(x)``.

    Returns:
        Real-valued dB array with the same shape as `x`. An empty input is
        returned unchanged, since a peak reference is undefined for it.
    """
    if x.size == 0:
        return x
    if ref is None:
        ref = float(np.max(x))
    return 10 * np.log10(np.maximum(x, 1e-10) / ref)


# ---------------------------------------------------------------------------
# Window and transform primitives
# ---------------------------------------------------------------------------

def hann_window(win_length: int) -> np.ndarray:
    """Build a periodic-endpoint Hann window.

    The window follows ``w[n] = 0.5 * (1 - cos(2*pi*n / (L - 1)))``, i.e. the
    symmetric form that touches zero at both ends.

    Args:
        win_length: Number of samples in the window. Must be at least 2,
            because the formula divides by ``win_length - 1``.

    Returns:
        Real array of shape (win_length,).

    Raises:
        ValueError: If `win_length` is less than 2.
    """
    if win_length < 2:
        raise ValueError(f"'win_length'({win_length}) must be at least 2")

    n = np.arange(win_length)
    return 0.5 * (1 - np.cos((2 * np.pi * n) / (win_length - 1)))


def _is_power_of_two(n: int) -> bool:
    """Return True if `n` is a positive power of two."""
    return n > 0 and n & (n - 1) == 0


# Below this length `fft` evaluates the DFT sum directly instead of splitting
# further. It gives the same result, but stops the recursion from making
# thousands of tiny Python calls on 1- and 2-sample slices.
_FFT_DIRECT_SIZE: int = 32


@lru_cache(maxsize=None)
def _dft_matrix(N: int) -> np.ndarray:
    """Return the N x N DFT matrix ``W[n, k] = exp(-2j*pi*n*k / N)``, read-only."""
    n = np.arange(N)
    W = np.exp(-2j * np.pi * np.outer(n, n) / N)
    W.flags.writeable = False
    return W


@lru_cache(maxsize=None)
def _twiddles(N: int) -> np.ndarray:
    """Return the radix-2 twiddle factors ``exp(-2j*pi*k / N)`` for k < N/2, read-only."""
    t = np.exp(-2j * np.pi * np.arange(N // 2) / N)
    t.flags.writeable = False
    return t


def fft(x: np.ndarray) -> np.ndarray:
    """Compute the discrete Fourier transform via recursive radix-2 FFT.

    This is the textbook Cooley-Tukey decimation-in-time split: the even and
    odd samples are transformed separately and recombined with twiddle
    factors. The radix-2 split only closes if every recursion level has an
    even length, so the input length must be a power of two.

    The transform runs along the last axis, so a ``(n_frames, N)`` stack of
    frames is transformed in one call. Each recursion level combines every
    frequency index and every frame with array arithmetic rather than a
    Python loop, and lengths up to `_FFT_DIRECT_SIZE` use the DFT definition
    directly.

    Args:
        x: Array whose last axis has length ``2**k``.

    Returns:
        Complex array of the same shape holding all frequency bins along the
        last axis.

    Raises:
        ValueError: If the last-axis length is not a power of two.
    """
    N: int = x.shape[-1]

    if not _is_power_of_two(N):
        raise ValueError(f"segment size must be a power of 2, the value given is: {N}")

    if N <= _FFT_DIRECT_SIZE:
        return x @ _dft_matrix(N)   # W is symmetric, so x @ W == W @ x per frame

    x_even: np.ndarray = fft(x[..., ::2])
    x_odd: np.ndarray = fft(x[..., 1::2])

    t = _twiddles(N) * x_odd
    return np.concatenate([x_even + t, x_even - t], axis=-1)


def stft(
    signal: np.ndarray,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    center: bool = True,
) -> np.ndarray:
    """Compute the short-time Fourier transform of a signal.

    Args:
        signal: 1-D real-valued audio samples.
        n_fft: FFT size. Must be a power of two, as required by `fft`.
        hop_length: Samples advanced between consecutive frames. Must be > 0.
        win_length: Length of the Hann window. Defaults to `n_fft`. When it is
            shorter, each windowed frame is zero-padded up to `n_fft`, which
            interpolates the spectrum without adding real resolution. Must not
            exceed `n_fft`.
        center: If True, reflect-pad the signal by ``n_fft // 2`` on both sides
            so frame `t` is centred on sample ``t * hop_length``.

    Returns:
        Complex array of shape ``(n_fft // 2 + 1, n_frames)``. Only the
        non-negative frequencies are kept; for a real signal the rest are
        conjugate duplicates.

    Raises:
        ValueError: If `n_fft` is not a power of two, if `hop_length` is not
            positive, if `win_length` exceeds `n_fft`, or if the signal is too
            short to fill a single frame.

    Steps:
        1. Validate the parameters and default `win_length` to `n_fft`.
        2. Reflect-pad the signal when `center` is set.
        3. Work out how many frames fit, and build the Hann window once.
        4. Stack every frame into one matrix, window it, zero-pad to `n_fft`,
           and FFT all frames in a single call.
        5. Keep the non-negative-frequency half of each spectrum.
    """
    # STEP 1) Validate the parameters and default win_length to n_fft
    if win_length is None:
        win_length = n_fft

    if not _is_power_of_two(n_fft):
        raise ValueError(f"'n_fft'({n_fft}) must be a power of 2 for this fft implementation")

    if hop_length <= 0:
        raise ValueError(f"'hop_length'({hop_length}) must be greater than 0")

    if win_length > n_fft:
        raise ValueError(f"'win_length'({win_length}) must be less than or equal to 'n_fft'({n_fft})")

    # STEP 2) Reflect-pad the signal when center is set
    if center:
        pad: int = n_fft // 2
        signal = np.pad(signal, (pad, pad), mode="reflect")

    # STEP 3) Work out how many frames fit, and build the Hann window once
    s_len: int = len(signal)
    num_frames: int = 1 + (s_len - win_length) // hop_length

    if num_frames < 1:
        raise ValueError(
            f"signal of {s_len} samples is too short for 'win_length'({win_length}); "
            "shorten the window or pass a longer signal"
        )

    window_vals: np.ndarray = hann_window(win_length)

    # STEP 4) Frame matrix (n_frames, win_length): a strided view, no copy
    # until the window multiplies it. Then zero-pad and FFT every frame at once.
    frames = sliding_window_view(signal, win_length)[::hop_length][:num_frames]
    windowed = frames * window_vals

    if win_length < n_fft:
        windowed = np.pad(windowed, ((0, 0), (0, n_fft - win_length)))

    spectrum = fft(windowed)

    # STEP 5) Keep the non-negative-frequency half, as (n_bins, n_frames)
    return np.ascontiguousarray(spectrum[:, :n_fft // 2 + 1].T)


# ---------------------------------------------------------------------------
# Mel scale and mel-based features
# ---------------------------------------------------------------------------

def hz_to_mel(f_hz: float) -> float:
    """Convert a frequency in Hz to the mel scale (O'Shaughnessy formula).

    Args:
        f_hz: Frequency in Hz. Accepts arrays element-wise.

    Returns:
        The corresponding mel value.
    """
    return 2595 * np.log10(1 + f_hz / 700)


def mel_to_hz(m_mel: float) -> float:
    """Convert a mel value back to a frequency in Hz.

    Args:
        m_mel: Mel value. Accepts arrays element-wise.

    Returns:
        The corresponding frequency in Hz.
    """
    return 700 * (10 ** (m_mel / 2595) - 1)


def fmaxmin_check(sample_rate: int, f_max: float | None, f_min: float) -> tuple[float, float]:
    """Resolve and validate the frequency range of a filterbank.

    Args:
        sample_rate: Sampling rate of the signal in Hz. Must be > 0.
        f_max: Upper edge of the filterbank in Hz. `None` defaults to the
            Nyquist frequency, ``sample_rate / 2``, which is the highest
            frequency the STFT can represent.
        f_min: Lower edge of the filterbank in Hz.

    Returns:
        The resolved ``(f_max, f_min)`` pair.

    Raises:
        ValueError: If `sample_rate` is not positive, if `f_min` is negative,
            if `f_max` exceeds Nyquist, or if `f_max` is not above `f_min`.
    """
    if sample_rate <= 0:
        raise ValueError(f"'sample_rate'({sample_rate}) must be greater than 0")

    nyquist = sample_rate / 2

    if f_max is None:
        f_max = nyquist
    elif f_max > nyquist:
        raise ValueError(
            f"'f_max'({f_max}) must not exceed the nyquist frequency ({nyquist})"
        )

    if f_min < 0:
        raise ValueError(f"'f_min'({f_min}) must be greater than or equal to 0")

    if f_max <= f_min:
        raise ValueError(f"'f_max'({f_max}) must be greater than 'f_min'({f_min})")

    return f_max, f_min


def _cached_readonly(fn: Callable[..., np.ndarray]) -> Callable[..., np.ndarray]:
    """Memoise an array-returning function of hashable settings.

    Filterbanks and DCT bases depend only on the settings, not on the signal,
    so they are built once per process instead of once per clip. The cached
    array is shared between callers, so it is made read-only to stop one
    caller's in-place edit from corrupting every later result.
    """
    @lru_cache(maxsize=None)
    def cached(*args, **kwargs):
        arr = fn(*args, **kwargs)
        arr.flags.writeable = False
        return arr

    cached.__doc__ = fn.__doc__
    cached.__name__ = fn.__name__
    return cached


def _triangular_filterbank(bin_points: np.ndarray, n_filter: int, n_fft: int) -> np.ndarray:
    """Build triangular filters from a set of FFT bin edges.

    Filter `m` rises linearly from ``bin_points[m]`` to its peak of 1.0 at
    ``bin_points[m + 1]``, then falls back to 0 at ``bin_points[m + 2]``, so
    adjacent filters overlap by half their width.

    Args:
        bin_points: FFT bin indices of the filter edges, length ``n_filter + 2``.
        n_filter: Number of triangular filters to build.
        n_fft: FFT size, which fixes the number of columns.

    Returns:
        Array of shape ``(n_filter, n_fft // 2 + 1)``. Filters whose edges
        collapse onto the same FFT bin, which happens at low frequencies when
        `n_filter` is large, come out as all-zero rows.
    """
    filterbank = np.zeros((n_filter, n_fft // 2 + 1))

    for m in range(1, n_filter + 1):
        left = bin_points[m - 1]
        center = bin_points[m]
        right = bin_points[m + 1]

        for k in range(left, center):
            filterbank[m - 1, k] = (k - left) / (center - left)

        for k in range(center, right):
            filterbank[m - 1, k] = (right - k) / (right - center)

    return filterbank


@_cached_readonly
def mel_filterbank(
    n_fft: int,
    sample_rate: int,
    n_mels: int = 128,
    f_min: float = 32.7,
    f_max: float | None = None,
) -> np.ndarray:
    """Build a mel-spaced triangular filterbank.

    Args:
        n_fft: FFT size the filterbank will be applied to.
        sample_rate: Sampling rate of the signal in Hz.
        n_mels: Number of mel bands. Must be > 0.
        f_min: Lower edge in Hz. Defaults to 32.7 Hz (C1).
        f_max: Upper edge in Hz. Defaults to the Nyquist frequency.

    Returns:
        Array of shape ``(n_mels, n_fft // 2 + 1)``, ready to be matrix
        multiplied with an STFT magnitude array.

    Raises:
        ValueError: If `n_mels` is not positive, or from `fmaxmin_check` if
            the frequency range is invalid.

    Steps:
        1. Validate `n_mels` and resolve the frequency range.
        2. Convert the range to mel, where equal spacing matches perception.
        3. Place ``n_mels + 2`` equally spaced points on the mel scale.
        4. Convert those points back to Hz and snap them to FFT bin indices.
        5. Build one triangular filter per consecutive triple of points.
    """
    # STEP 1) Validate n_mels and resolve the frequency range
    if n_mels <= 0:
        raise ValueError(f"'n_mels'({n_mels}) must be greater than 0")

    f_max, f_min = fmaxmin_check(sample_rate, f_max, f_min)

    # STEP 2-3) Space the band edges evenly on the mel scale
    mel_min = hz_to_mel(f_min)
    mel_max = hz_to_mel(f_max)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)

    # STEP 4) Back to Hz, then to FFT bin indices
    hz_points = mel_to_hz(mel_points)
    bin_points = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    # STEP 5) Build the triangles
    return _triangular_filterbank(bin_points, n_mels, n_fft)


def mel_spectrogram(
    signal: np.ndarray,
    sample_rate: int,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    n_mels: int = 128,
    f_min: float = 32.7,
    f_max: float | None = None,
) -> np.ndarray:
    """Compute a mel spectrogram of the given signal.

    Args:
        signal: 1-D real-valued audio samples.
        sample_rate: Sampling rate of the signal in Hz.
        n_fft: FFT size. Must be a power of two.
        hop_length: Samples advanced between consecutive frames.
        win_length: Hann window length. Defaults to `n_fft`.
        n_mels: Number of mel bands.
        f_min: Lower edge of the filterbank in Hz.
        f_max: Upper edge of the filterbank in Hz. Defaults to Nyquist.

    Returns:
        Real array of shape ``(n_mels, n_frames)``.

    Raises:
        ValueError: Propagated from `stft` and `mel_filterbank`.

    Steps:
        1. Compute the STFT and take its magnitude.
        2. Build the mel filterbank for this FFT size and sample rate.
        3. Project the spectrum onto the mel bands by matrix multiplication.
    """
    # STEP 1) STFT magnitude
    stft_complex = stft(signal, n_fft, hop_length, win_length)
    stft_mag = complex_to_magnitude(stft_complex)

    # STEP 2) Mel filterbank
    filterbank = mel_filterbank(n_fft, sample_rate, n_mels, f_min, f_max)

    # STEP 3) Project onto the mel bands
    return filterbank @ stft_mag


# ---------------------------------------------------------------------------
# DCT and cepstral features
# ---------------------------------------------------------------------------

@_cached_readonly
def _dct_basis(N: int, n_out: int) -> np.ndarray:
    """Orthonormal DCT-II basis of shape ``(n_out, N)``.

    Row `k` holds ``2 * scale_k * cos(pi / N * (n + 0.5) * k)`` over the input
    index `n`, so one matrix product evaluates every cosine-weighted sum.
    """
    n = np.arange(N)
    k = np.arange(n_out)[:, None]
    basis = np.cos(np.pi / N * (n + 0.5) * k)

    # Orthonormal scale, which differs for k == 0
    scale = np.full(n_out, np.sqrt(1 / (2 * N)))
    scale[0] = np.sqrt(1 / (4 * N))

    return 2 * scale[:, None] * basis


def dct(x: np.ndarray, n_out: int) -> np.ndarray:
    """Compute the first `n_out` orthonormal DCT-II coefficients of `x`.

    Applied to a log-spectrum, the DCT decorrelates neighbouring bands and
    packs the spectral envelope into the first few coefficients, which is what
    makes MFCC/LFCC/CQCC compact.

    Args:
        x: 1-D input vector, typically one log-scaled spectral frame, or a
            2-D ``(n_bins, n_frames)`` spectrogram, in which case every column
            is transformed at once.
        n_out: Number of coefficients to keep. Must be > 0. Keeping more than
            ``len(x)`` is allowed but adds no information.

    Returns:
        Real array of shape ``(n_out,)`` for 1-D input or
        ``(n_out, n_frames)`` for 2-D input, scaled with the orthonormal
        ("ortho") normalisation so that the transform preserves energy.

    Raises:
        ValueError: If `n_out` is not positive, or if `x` is empty.

    Steps:
        1. Validate `n_out` and the input length.
        2. Build (or reuse) the scaled cosine basis for this size.
        3. Project the input onto it with one matrix product.
    """
    # STEP 1) Validate n_out and the input length
    if n_out <= 0:
        raise ValueError(f"'n_out'({n_out}) must be greater than 0")

    N = len(x)
    if N == 0:
        raise ValueError("'x' is an empty array, compute failed")

    # STEP 2-3) Cosine-weighted sums with orthonormal scaling, as a projection
    return _dct_basis(N, n_out) @ x


def mfcc(
    signal: np.ndarray,
    sample_rate: int,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    n_mels: int = 128,
    n_mfcc: int = 13,
    f_min: float = 32.7,
    f_max: float | None = None,
) -> np.ndarray:
    """Compute mel-frequency cepstral coefficients.

    Args:
        signal: 1-D real-valued audio samples.
        sample_rate: Sampling rate of the signal in Hz.
        n_fft: FFT size. Must be a power of two.
        hop_length: Samples advanced between consecutive frames.
        win_length: Hann window length. Defaults to `n_fft`.
        n_mels: Number of mel bands feeding the DCT.
        n_mfcc: Number of cepstral coefficients to keep. Must be in
            ``1..n_mels``.
        f_min: Lower edge of the filterbank in Hz.
        f_max: Upper edge of the filterbank in Hz. Defaults to Nyquist.

    Returns:
        Real array of shape ``(n_mfcc, n_frames)``.

    Raises:
        ValueError: If `n_mfcc` is outside ``1..n_mels``, or as propagated
            from `mel_spectrogram` and `dct`.

    Steps:
        1. Compute the mel spectrogram.
        2. Convert it to a dB scale, so the DCT sees a log-spectrum.
        3. DCT each time frame down to `n_mfcc` coefficients.
    """
    if not 1 <= n_mfcc <= n_mels:
        raise ValueError(f"'n_mfcc'({n_mfcc}) must be between 1 and 'n_mels'({n_mels})")

    # STEP 1) Mel spectrogram
    mel_spec = mel_spectrogram(signal, sample_rate, n_fft, hop_length, win_length, n_mels, f_min, f_max)

    # STEP 2) Log (dB) scale
    db_mel_spec = power_to_db(mel_spec)

    # STEP 3) DCT per frame (all frames in one projection)
    return dct(db_mel_spec, n_mfcc)


@_cached_readonly
def linear_filterbank(
    n_fft: int,
    sample_rate: int,
    n_filter: int = 128,
    f_min: float = 0,
    f_max: float | None = None,
) -> np.ndarray:
    """Build a linearly spaced triangular filterbank.

    Identical in construction to `mel_filterbank`, except that the band edges
    are equally spaced in Hz rather than in mel, so every band is equally wide
    and high frequencies are not compressed.

    Args:
        n_fft: FFT size the filterbank will be applied to.
        sample_rate: Sampling rate of the signal in Hz.
        n_filter: Number of linear bands. Must be > 0.
        f_min: Lower edge in Hz. Defaults to 0.
        f_max: Upper edge in Hz. Defaults to the Nyquist frequency.

    Returns:
        Array of shape ``(n_filter, n_fft // 2 + 1)``.

    Raises:
        ValueError: If `n_filter` is not positive, or from `fmaxmin_check` if
            the frequency range is invalid.

    Steps:
        1. Validate `n_filter` and resolve the frequency range.
        2. Place ``n_filter + 2`` equally spaced points in Hz and snap them to
           FFT bin indices.
        3. Build one triangular filter per consecutive triple of points.
    """
    # STEP 1) Validate n_filter and resolve the frequency range
    if n_filter <= 0:
        raise ValueError(f"'n_filter'({n_filter}) must be greater than 0")

    f_max, f_min = fmaxmin_check(sample_rate, f_max, f_min)

    # STEP 2) Equally spaced edges in Hz, then FFT bin indices
    hz_points = np.linspace(f_min, f_max, n_filter + 2)
    bin_points = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    # STEP 3) Build the triangles
    return _triangular_filterbank(bin_points, n_filter, n_fft)


def lfcc(
    signal: np.ndarray,
    sample_rate: int,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    n_filter: int = 128,
    n_lfcc: int = 13,
    f_min: float = 32.7,
    f_max: float | None = None,
) -> np.ndarray:
    """Compute linear-frequency cepstral coefficients.

    The pipeline matches `mfcc` step for step; only the filterbank differs,
    which keeps high-frequency detail that the mel scale would smear together.

    Args:
        signal: 1-D real-valued audio samples.
        sample_rate: Sampling rate of the signal in Hz.
        n_fft: FFT size. Must be a power of two.
        hop_length: Samples advanced between consecutive frames.
        win_length: Hann window length. Defaults to `n_fft`.
        n_filter: Number of linear bands feeding the DCT.
        n_lfcc: Number of cepstral coefficients to keep. Must be in
            ``1..n_filter``.
        f_min: Lower edge of the filterbank in Hz.
        f_max: Upper edge of the filterbank in Hz. Defaults to Nyquist.

    Returns:
        Real array of shape ``(n_lfcc, n_frames)``.

    Raises:
        ValueError: If `n_lfcc` is outside ``1..n_filter``, or as propagated
            from `stft`, `linear_filterbank` and `dct`.

    Steps:
        1. Compute the STFT and take its magnitude.
        2. Build the linear filterbank and project the spectrum onto it.
        3. Convert to a dB scale.
        4. DCT each time frame down to `n_lfcc` coefficients.
    """
    if not 1 <= n_lfcc <= n_filter:
        raise ValueError(f"'n_lfcc'({n_lfcc}) must be between 1 and 'n_filter'({n_filter})")

    # STEP 1) STFT magnitude
    stft_complex = stft(signal, n_fft, hop_length, win_length)
    stft_mag = complex_to_magnitude(stft_complex)

    # STEP 2) Linear filterbank projection
    filterbank = linear_filterbank(n_fft, sample_rate, n_filter, f_min, f_max)
    filtered_stft = filterbank @ stft_mag

    # STEP 3) Log (dB) scale
    db_stft = power_to_db(filtered_stft)

    # STEP 4) DCT per frame (all frames in one projection)
    return dct(db_stft, n_lfcc)


# ---------------------------------------------------------------------------
# Constant-Q transform and CQCC
# ---------------------------------------------------------------------------

def cqt_frequencies(f_min: float, n_bins: int, bins_per_octave: int) -> np.ndarray:
    """Build the geometrically spaced centre frequencies of a CQT.

    Bin `k` sits at ``f_min * 2**(k / bins_per_octave)``, so a fixed number of
    bins spans every octave and the bins line up with musical pitch.

    Args:
        f_min: Centre frequency of the lowest bin in Hz. Must be > 0; a value
            of 0 would collapse every bin onto 0 Hz.
        n_bins: Total number of bins. Must be > 0.
        bins_per_octave: Bins per octave, e.g. 12 for semitone resolution.
            Must be > 0.

    Returns:
        Array of shape (n_bins,) holding the centre frequencies in Hz.

    Raises:
        ValueError: If any argument is not positive.
    """
    if f_min <= 0:
        raise ValueError(f"'f_min'({f_min}) must be greater than 0")
    if n_bins <= 0:
        raise ValueError(f"'n_bins'({n_bins}) must be greater than 0")
    if bins_per_octave <= 0:
        raise ValueError(f"'bins_per_octave'({bins_per_octave}) must be greater than 0")

    k = np.arange(n_bins)
    return f_min * 2 ** (k / bins_per_octave)


def cqt_kernel_lengths(frequencies: np.ndarray, sample_rate: int, Q: float) -> np.ndarray:
    """Compute the kernel length of every CQT bin.

    Length ``Q * sample_rate / f`` keeps the ratio of centre frequency to
    bandwidth constant across bins: low bins get long kernels (fine frequency
    resolution) and high bins get short ones (fine time resolution).

    Args:
        frequencies: Centre frequencies in Hz, all > 0. Must be non-empty.
        sample_rate: Sampling rate of the signal in Hz. Must be > 0.
        Q: Quality factor, normally from `compute_Q`. Must be > 0.

    Returns:
        Array of shape ``frequencies.shape`` holding kernel lengths in samples,
        rounded up.

    Raises:
        ValueError: If `frequencies` is empty or contains a non-positive
            value, or if `sample_rate` or `Q` is not positive.
    """
    n_bins = len(frequencies)

    if n_bins == 0:
        raise ValueError("the given 'frequencies' array is empty")
    if np.any(frequencies <= 0):
        raise ValueError("every entry of 'frequencies' must be greater than 0")
    if sample_rate <= 0:
        raise ValueError(f"'sample_rate'({sample_rate}) must be greater than 0")
    if Q <= 0:
        raise ValueError(f"'Q'({Q}) must be greater than 0")

    return np.ceil(Q * sample_rate / frequencies)


def compute_Q(bins_per_octave: int) -> float:
    """Compute the CQT quality factor for a given bin density.

    ``Q = 1 / (2**(1/bins_per_octave) - 1)`` is the value at which neighbouring
    filters meet at their half-power points, so the bank covers the spectrum
    without gaps or excessive overlap.

    Args:
        bins_per_octave: Bins per octave. Must be > 0.

    Returns:
        The quality factor, i.e. centre frequency divided by bandwidth.

    Raises:
        ValueError: If `bins_per_octave` is not positive.
    """
    if bins_per_octave <= 0:
        raise ValueError(f"'bins_per_octave'({bins_per_octave}) must be greater than 0")
    return 1 / (2 ** (1 / bins_per_octave) - 1)


def cqt_single_bin(
    signal: np.ndarray,
    freq_k: float,
    length_k: int,
    sample_rate: int,
    window_fn: Callable[[int], np.ndarray],
    hop_length: int,
) -> np.ndarray:
    """Compute one CQT bin across every time frame.

    The bin is evaluated as the inner product of each frame with a windowed
    complex exponential tuned to `freq_k`, which is a single-frequency DFT
    sized specifically for this bin.

    Args:
        signal: 1-D real-valued audio samples.
        freq_k: Centre frequency of this bin in Hz.
        length_k: Kernel length in samples for this bin.
        sample_rate: Sampling rate of the signal in Hz.
        window_fn: Callable mapping a length to a window array, e.g.
            `hann_window`.
        hop_length: Samples advanced between consecutive frames. Must be > 0.

    Returns:
        Complex array of shape (n_frames_k,). Because `length_k` varies per
        bin, low-frequency bins yield fewer frames than high-frequency ones;
        `cqt` reconciles that.

    Raises:
        ValueError: If `hop_length` is not positive, or if `length_k` exceeds
            the signal length so that not even one frame fits.
    """
    if hop_length <= 0:
        raise ValueError(f"'hop_length'({hop_length}) must be greater than 0")
    if length_k > len(signal):
        raise ValueError(
            f"kernel length ({length_k}) exceeds the signal length ({len(signal)})"
        )

    window_vals = window_fn(length_k)
    n = np.arange(length_k)
    kernel = window_vals * np.exp(-2j * np.pi * freq_k * n / sample_rate)
    kernel = kernel / length_k   # normalise so bins stay comparable across lengths

    # Every frame as a row of a strided view (no copy), then one inner product
    # per row against the conjugated kernel. einsum walks the overlapping view
    # directly; `@` would first copy it, which is ~3x slower for long kernels.
    frames = sliding_window_view(np.asarray(signal, dtype=np.float64), length_k)[::hop_length]
    return np.einsum("fl,l->f", frames, np.conjugate(kernel))


def cqt(
    signal: np.ndarray,
    sample_rate: int,
    f_min: float = 32.7,
    n_bins: int = 84,
    bins_per_octave: int = 12,
    hop_length: int = 512,
    window_fn: Callable[[int], np.ndarray] = hann_window,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the constant-Q transform of a signal.

    Unlike the STFT, where every bin shares one window length, each CQT bin
    uses its own kernel length. That is the defining difference: resolution
    follows the geometric spacing of musical pitch instead of a fixed grid.

    Args:
        signal: 1-D real-valued audio samples. Must be long enough for the
            longest kernel, i.e. the lowest bin.
        sample_rate: Sampling rate of the signal in Hz.
        f_min: Centre frequency of the lowest bin in Hz. Defaults to 32.7 Hz
            (C1).
        n_bins: Number of bins. The default of 84 covers 7 octaves at 12 bins
            per octave, the usual piano-friendly setting.
        bins_per_octave: Bins per octave; 12 gives semitone resolution.
        hop_length: Samples advanced between consecutive frames.
        window_fn: Callable mapping a length to a window array.

    Returns:
        Tuple ``(spectrum, frequencies)`` where `spectrum` is a complex array
        of shape ``(n_bins, n_frames)`` and `frequencies` holds the centre
        frequency of each bin in Hz.

    Raises:
        ValueError: If the signal is empty or shorter than the longest kernel,
            or as propagated from the helpers.

    Steps:
        1. Validate the signal and derive Q, the bin frequencies and the
           per-bin kernel lengths.
        2. Size the output by the longest kernel, which fits the fewest frames.
        3. Compute each bin with its own kernel length.
        4. Clip each bin to the common frame count, leaving any trailing
           frames of short-kernel bins as zeros.
    """
    # STEP 1) Validate and derive the bin geometry
    N = len(signal)
    if N == 0:
        raise ValueError("the given signal array is empty")
    if hop_length <= 0:
        raise ValueError(f"'hop_length'({hop_length}) must be greater than 0")

    Q = compute_Q(bins_per_octave)
    frequencies = cqt_frequencies(f_min, n_bins, bins_per_octave)
    lengths = cqt_kernel_lengths(frequencies, sample_rate, Q)

    # STEP 2) Size the output by the longest (lowest-frequency) kernel
    max_length = int(lengths.max())
    if max_length > N:
        raise ValueError(
            f"signal of {N} samples is too short for the lowest bin, which needs "
            f"{max_length} samples; raise 'f_min' or pass a longer signal"
        )

    num_frames = 1 + (N - max_length) // hop_length
    out = np.zeros((n_bins, num_frames), dtype=complex)

    # STEP 3) One kernel length per bin
    for k in range(n_bins):
        bin_k_result = cqt_single_bin(
            signal, frequencies[k], int(lengths[k]), sample_rate, window_fn, hop_length
        )

        # STEP 4) Clip to the common frame count
        n = min(len(bin_k_result), num_frames)
        out[k, :n] = bin_k_result[:n]

    return out, frequencies


def geometric_to_linear(
    log_power: np.ndarray,
    frequencies: np.ndarray,
    n_bins: int | None = None,
    n_frames: int | None = None,
    n_lin: int | None = None,
) -> np.ndarray:
    """Resample a geometrically spaced spectrum onto a linear frequency axis.

    The DCT that follows assumes uniformly spaced input, so the CQT's
    geometric bin spacing has to be interpolated onto an even grid first.

    Args:
        log_power: Log-scaled spectrum of shape ``(n_bins, n_frames)``.
        frequencies: Centre frequency of each row in Hz, strictly increasing.
        n_bins: Row count. Defaults to ``log_power.shape[0]``.
        n_frames: Column count. Defaults to ``log_power.shape[1]``.
        n_lin: Number of points on the linear grid. Defaults to `n_bins`.

    Returns:
        Real array of shape ``(n_lin, n_frames)`` sampled on a linear grid
        spanning ``frequencies[0]`` to ``frequencies[-1]``.

    Raises:
        ValueError: If `frequencies` has fewer than two entries, if its length
            does not match the row count, or if `n_lin` is not positive.
    """
    if n_bins is None or n_frames is None:
        n_bins, n_frames = log_power.shape

    n_lin = n_bins if n_lin is None else n_lin

    if len(frequencies) != n_bins:
        raise ValueError(
            f"'frequencies' has {len(frequencies)} entries but 'log_power' has {n_bins} rows"
        )
    if n_bins < 2:
        raise ValueError("at least 2 frequency bins are required to interpolate")
    if n_lin <= 0:
        raise ValueError(f"'n_lin'({n_lin}) must be greater than 0")

    linear_freqs = np.linspace(frequencies[0], frequencies[-1], n_lin)

    # One spline per frame, fitted together along the frequency axis.
    interpolator = CubicSpline(frequencies, log_power, axis=0)
    return interpolator(linear_freqs)


def cqcc(
    signal: np.ndarray,
    sample_rate: int,
    f_min: float = 32.7,
    n_bins: int = 84,
    bins_per_octave: int = 12,
    hop_length: int = 512,
    window_fn: Callable[[int], np.ndarray] = hann_window,
    n_cqcc: int = 20,
) -> np.ndarray:
    """Compute constant-Q cepstral coefficients.

    Same cepstral idea as `mfcc`, but built on the CQT. The extra resampling
    step exists because the CQT bins are geometrically spaced while the DCT
    expects a uniform axis.

    Args:
        signal: 1-D real-valued audio samples.
        sample_rate: Sampling rate of the signal in Hz.
        f_min: Centre frequency of the lowest CQT bin in Hz.
        n_bins: Number of CQT bins.
        bins_per_octave: Bins per octave.
        hop_length: Samples advanced between consecutive frames.
        window_fn: Callable mapping a length to a window array.
        n_cqcc: Number of cepstral coefficients to keep. Must be in
            ``1..n_bins``.

    Returns:
        Real array of shape ``(n_cqcc, n_frames)``.

    Raises:
        ValueError: If `n_cqcc` is outside ``1..n_bins``, or as propagated
            from `cqt`, `geometric_to_linear` and `dct`.

    Steps:
        1. Compute the CQT and convert it to power.
        2. Take the natural log, floored at 1e-10 to keep silence finite.
        3. Resample the geometric frequency axis onto a linear one.
        4. DCT each time frame down to `n_cqcc` coefficients.
    """
    if not 1 <= n_cqcc <= n_bins:
        raise ValueError(f"'n_cqcc'({n_cqcc}) must be between 1 and 'n_bins'({n_bins})")

    # STEP 1) CQT power
    cqt_spec, freqs = cqt(signal, sample_rate, f_min, n_bins, bins_per_octave, hop_length, window_fn)
    power_cqt_spec = complex_to_power(cqt_spec)

    # STEP 2) Log scale
    log_cqt_spec = np.log(power_cqt_spec + 1e-10)
    n_bins, n_frames = log_cqt_spec.shape

    # STEP 3) Geometric -> linear frequency axis
    resampled = geometric_to_linear(log_cqt_spec, freqs, n_bins, n_frames)

    # STEP 4) DCT per frame (all frames in one projection)
    return dct(resampled, n_cqcc)


# ---------------------------------------------------------------------------
# Chroma
# ---------------------------------------------------------------------------

def chroma(
    signal: np.ndarray,
    sample_rate: int,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
) -> np.ndarray:
    """Compute a chromagram: energy folded into the 12 pitch classes.

    Every FFT bin is mapped to its nearest MIDI note and then reduced modulo
    12, so all octaves of the same note collapse into one row. The result
    describes harmony while ignoring register.

    Args:
        signal: 1-D real-valued audio samples.
        sample_rate: Sampling rate of the signal in Hz.
        n_fft: FFT size. Must be a power of two.
        hop_length: Samples advanced between consecutive frames.
        win_length: Hann window length. Defaults to `n_fft`.

    Returns:
        Real array of shape ``(12, n_frames)``, each column normalised to sum
        to 1. Row 0 is pitch class C, row 1 C#, and so on.

    Raises:
        ValueError: Propagated from `stft`.

    Steps:
        1. Compute the STFT power spectrum.
        2. Convert each FFT bin's centre frequency to a MIDI note number,
           relative to A4 = 440 Hz = MIDI 69.
        3. Fold the note numbers to pitch classes and accumulate bin energy.
        4. Normalise each frame to sum to 1.
    """
    # STEP 1) STFT power
    complex_stft = stft(signal, n_fft, hop_length, win_length)
    power_stft = complex_to_power(complex_stft)
    n_bins, n_frames = power_stft.shape

    # STEP 2) Bin centre frequencies -> MIDI note numbers.
    # Bin 0 is DC; nudge it off zero so log2 stays finite.
    freqs = np.arange(n_bins) * sample_rate / n_fft
    freqs[0] = 1e-6
    midi = 69 + 12 * np.log2(freqs / 440.0)

    # STEP 3) Fold to pitch classes and accumulate
    pitch_class = np.round(midi).astype(int) % 12
    fold = np.zeros((12, n_bins))
    fold[pitch_class, np.arange(n_bins)] = 1.0   # one-hot: bin k -> its pitch class
    chroma_out = fold @ power_stft

    # STEP 4) Normalise each frame, with an epsilon for silent frames
    chroma_out /= chroma_out.sum(axis=0, keepdims=True) + 1e-10

    return chroma_out


def summarize_features(data:np.ndarray) -> np.ndarray:
    means = np.mean(data, axis=1)  # array([25., 30., 35.])
    stds  = np.std(data, axis=1)   # array([11.180..., 11.180..., 11.180...])

    return np.concatenate((means, stds))
