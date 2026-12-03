
from __future__ import annotations

import numpy as np
import soundfile as sf

SUPPORTED_EXTS = ("wav", "flac", "ogg", "mp3", "aif", "aiff", "w64", "caf", "au")


def load_audio(path: str):

    data, sr = sf.read(path, dtype="float32", always_2d=False)
    return data, int(sr)


def save_wav(path: str, x: np.ndarray, sr: int):

    y = np.asarray(x, dtype=np.float32)
    y = np.clip(y, -1.0, 1.0)
    sf.write(path, y, int(sr), subtype="PCM_16")


def to_mono(x: np.ndarray) -> np.ndarray:

    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        return x
    return x.mean(axis=1)
