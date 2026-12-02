"""Looks at the raw bytes of an upload: is it a WAV file, and is all of it there?

libsndfile reads whatever is left of a cut-off file without an error, so a
truncated upload has to be found here, by comparing what the file says it
contains with what it actually contains.
"""
import struct

# Data size written by encoders that stream and cannot go back to fill it in
_UNKNOWN_SIZE = 0xFFFFFFFF


def looks_like_wav(data: bytes) -> bool:
    """True if `data` starts like a WAV file, even one with a damaged header.

    Other RIFF files (AVI, WebP) are not WAV. An empty file cannot be told apart
    from a WAV that lost its content, so it counts as a (broken) WAV.
    """
    riff = data[:4] in (b"RIFF", b"RIFX", b"RF64")
    wave = data[8:12] == b"WAVE"
    fmt = data[12:16] == b"fmt "
    cut_off = riff and b"WAVE".startswith(data[8:12])
    return not data or wave or cut_off or (riff and fmt)


def is_mp3_in_wav(data: bytes) -> bool:
    """True if the file is MPEG audio (MP3) inside a WAV container."""
    order = ">" if data[:4] == b"RIFX" else "<"
    pos = data.find(b"fmt ", 12, 4096)
    if pos == -1 or pos + 10 > len(data):
        return False
    codec, = struct.unpack_from(order + "H", data, pos + 8)
    return codec in (0x50, 0x55)


def is_truncated(data: bytes) -> bool:
    """True if the ``data`` chunk is missing or holds less than it declares."""
    order = ">" if data[:4] == b"RIFX" else "<"
    pos, size_rf64 = 12, None
    while pos + 8 <= len(data):
        name = data[pos:pos + 4]
        size, = struct.unpack_from(order + "I", data, pos + 4)
        pos += 8
        if name == b"ds64" and pos + 16 <= len(data):       # RF64: 64-bit sizes are kept here
            size_rf64, = struct.unpack_from("<Q", data, pos + 8)
        if name == b"data":
            if size == _UNKNOWN_SIZE and size_rf64 is not None:
                size = size_rf64
            return size != _UNKNOWN_SIZE and pos + size > len(data)
        pos += size + size % 2          # chunks are padded to an even length
    return True
