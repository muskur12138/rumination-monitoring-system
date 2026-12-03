
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d


DEFAULT_PARAMS = {

    "pre_gain": 0.0,
    "post_gain": 0.0,


    "hp_enabled": False,
    "hp_cutoff": 30.0,


    "lp_enabled": False,
    "lp_cutoff": 5000.0,


    "notch_enabled": False,
    "notch_freq": 50.0,


    "denoise_enabled": False,
    "denoise_beta": 2.0,
    "denoise_scale": 1.0,
    "denoise_smoothing": 0.5,
    "denoise_floor": 0.08,
}






def to_mono(x: np.ndarray) -> np.ndarray:

    x = np.asarray(x)
    if x.ndim == 1:
        return x
    return x.mean(axis=1)


def apply_gain(x: np.ndarray, db: float) -> np.ndarray:
    if db == 0:
        return x
    return x * (10.0 ** (db / 20.0))


def soft_clip(x: np.ndarray, threshold: float = 0.9) -> np.ndarray:

    y = x.astype(np.float32)
    over = np.abs(y) > threshold
    if over.any():
        e = (np.abs(y[over]) - threshold) / (1.0 - threshold)
        y[over] = np.sign(y[over]) * (threshold + (1.0 - threshold) * np.tanh(e))
    return y






def _sos_highpass(cutoff: float, sr: float, order: int = 4):
    if cutoff <= 0:
        return None
    nyq = 0.5 * sr
    if cutoff >= nyq * 0.98:
        return None
    return signal.butter(order, cutoff / nyq, btype="highpass", output="sos")


def _sos_lowpass(cutoff: float, sr: float, order: int = 4):
    if cutoff <= 0:
        return None
    nyq = 0.5 * sr
    if cutoff >= nyq * 0.98:
        return None
    return signal.butter(order, cutoff / nyq, btype="lowpass", output="sos")


def _notch_ba(freq: float, sr: float, q: float = 30.0):
    if freq <= 0:
        return None
    nyq = 0.5 * sr
    if freq >= nyq * 0.98:
        return None
    return signal.iirnotch(freq, q, fs=sr)


def apply_filters(x: np.ndarray, sr: float, params: dict) -> np.ndarray:

    y = x.astype(np.float64)
    if params.get("hp_enabled") and params.get("hp_cutoff", 0) > 0:
        sos = _sos_highpass(params["hp_cutoff"], sr)
        if sos is not None:
            y = signal.sosfiltfilt(sos, y)
    if params.get("lp_enabled") and params.get("lp_cutoff", 0) > 0:
        sos = _sos_lowpass(params["lp_cutoff"], sr)
        if sos is not None:
            y = signal.sosfiltfilt(sos, y)
    if params.get("notch_enabled") and params.get("notch_freq", 0) > 0:
        ba = _notch_ba(params["notch_freq"], sr)
        if ba is not None:
            b, a = ba
            y = signal.filtfilt(b, a, y)
    return y.astype(np.float32)


def graphic_eq(x: np.ndarray, sr: float, centers, gains_db, nperseg: int = 4096) -> np.ndarray:

    x = np.asarray(x, dtype=np.float32)
    gains = np.asarray(gains_db, dtype=np.float64)
    if gains.size == 0 or not np.any(np.abs(gains) > 1e-3):
        return x
    hop = max(nperseg // 4, 1)
    f, _, Z = signal.stft(x, fs=sr, nperseg=nperseg, noverlap=nperseg - hop, window="hann")
    centers = np.asarray(centers, dtype=np.float64)
    log_f = np.log10(np.clip(f, 1.0, None))
    log_c = np.log10(np.clip(centers, 1.0, None))
    gain_f = np.interp(log_f, log_c, gains)
    mult = 10.0 ** (gain_f / 20.0)
    Z_eq = Z * mult[:, None]
    _, y = signal.istft(Z_eq, fs=sr, nperseg=nperseg, noverlap=nperseg - hop, window="hann")
    n = len(x)
    if len(y) > n:
        y = y[:n]
    elif len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    return y.astype(np.float32)






class NoiseProfile:


    def __init__(self, sr: float, nperseg: int, hop: int, freqs: np.ndarray, mean_psd: np.ndarray):
        self.sr = float(sr)
        self.nperseg = int(nperseg)
        self.hop = int(hop)
        self.freqs = np.asarray(freqs, dtype=np.float64)
        self.mean_psd = np.asarray(mean_psd, dtype=np.float64)

    def psd_db(self) -> np.ndarray:
        return 10.0 * np.log10(self.mean_psd + 1e-12)


def learn_noise_profile(noise: np.ndarray, sr: float, nperseg: int = 4096) -> NoiseProfile:

    x = to_mono(np.asarray(noise, dtype=np.float32))
    hop = max(nperseg // 4, 1)
    if len(x) < nperseg:
        x = np.pad(x, (0, nperseg - len(x)))

    f, _, Z = signal.stft(x, fs=sr, nperseg=nperseg, noverlap=nperseg - hop, window="hann")
    P = np.abs(Z) ** 2 + 1e-12
    mean_psd = np.mean(P, axis=1)

    mean_psd = uniform_filter1d(mean_psd, size=5, mode="nearest")
    return NoiseProfile(sr=sr, nperseg=nperseg, hop=hop, freqs=f, mean_psd=mean_psd)


def spectral_gate(x: np.ndarray, sr: float, profile: NoiseProfile,
                  beta: float = 2.0, noise_scale: float = 1.0,
                  smoothing: float = 0.5, floor: float = 0.08) -> np.ndarray:

    x = np.asarray(x, dtype=np.float32)
    nperseg = profile.nperseg
    hop = profile.hop

    f, _, Z = signal.stft(x, fs=sr, nperseg=nperseg, noverlap=nperseg - hop, window="hann")
    P = np.abs(Z) ** 2 + 1e-12


    N = np.interp(f, profile.freqs, profile.mean_psd) * noise_scale
    N = N[:, None] + 1e-12


    G = (P - beta * N) / P
    G = np.clip(G, floor, 1.0)

    if smoothing > 0:

        G = uniform_filter1d(G, size=3, axis=0, mode="nearest")

        alpha = float(np.clip(smoothing, 0.0, 0.98))
        G = signal.lfilter([1.0 - alpha], [1.0, -alpha], G, axis=1)

    Z_clean = Z * G.astype(np.float32)
    _, y = signal.istft(Z_clean, fs=sr, nperseg=nperseg, noverlap=nperseg - hop, window="hann")


    n = len(x)
    if len(y) > n:
        y = y[:n]
    elif len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    return y.astype(np.float32)






def _process_mono(x: np.ndarray, sr: float, params: dict, profile) -> np.ndarray:
    y = np.asarray(x, dtype=np.float32).copy()
    y = apply_gain(y, params.get("pre_gain", 0.0))
    y = apply_filters(y, sr, params)

    eq_centers = params.get("eq_centers")
    eq_gains = params.get("eq_gains")
    if eq_centers and eq_gains:
        y = graphic_eq(y, sr, eq_centers, eq_gains)
    if params.get("denoise_enabled") and profile is not None:
        y = spectral_gate(y, sr, profile,
                          beta=params.get("denoise_beta", 2.0),
                          noise_scale=params.get("denoise_scale", 1.0),
                          smoothing=params.get("denoise_smoothing", 0.5),
                          floor=params.get("denoise_floor", 0.08))
    y = apply_gain(y, params.get("post_gain", 0.0))

    if params.get("pre_gain", 0.0) != 0 or params.get("post_gain", 0.0) != 0:
        y = soft_clip(y)
    return y.astype(np.float32)


def process(x: np.ndarray, sr: float, params: dict, profile=None) -> np.ndarray:

    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        return _process_mono(x, sr, params, profile)
    outs = [_process_mono(x[:, c], sr, params, profile) for c in range(x.shape[1])]
    return np.stack(outs, axis=1).astype(np.float32)






def compute_spectrogram(x: np.ndarray, sr: float, target_sr: float = 8192.0,
                        nperseg: int = 512, max_time_bins: int = 1600):

    m = to_mono(np.asarray(x, dtype=np.float32))
    if target_sr and sr != target_sr and len(m) > 16:
        m = signal.resample_poly(m, up=int(round(target_sr)), down=int(round(sr)))
        sr = target_sr
    hop = max(nperseg // 2, 1)
    f, t, Z = signal.stft(m, fs=sr, nperseg=nperseg, noverlap=nperseg - hop, window="hann")
    S = np.abs(Z)
    if S.shape[1] > max_time_bins:
        idx = np.linspace(0, S.shape[1] - 1, max_time_bins).astype(int)
        S = S[:, idx]
        t = t[idx]
    S_db = 20.0 * np.log10(S + 1e-12)
    return S_db, f, t
