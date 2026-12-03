
from __future__ import annotations

import os
import pickle
import time
import numpy as np

import audio_io
import dsp
from dsp import DEFAULT_PARAMS, NoiseProfile

MODEL_FORMAT = "spectral_denoise_v1"


class DenoiseModel:


    def __init__(self, profile: NoiseProfile, name: str = "未命名模型",
                 sample_sr: int = 0, sample_seconds: float = 0.0):
        self.profile = profile
        self.name = name
        self.sample_sr = int(sample_sr)
        self.sample_seconds = float(sample_seconds)
        self.created = time.strftime("%Y-%m-%d %H:%M:%S")

    def to_dict(self):
        return {
            "format": MODEL_FORMAT,
            "name": self.name,
            "profile": self.profile,
            "sample_sr": self.sample_sr,
            "sample_seconds": self.sample_seconds,
            "created": self.created,
        }

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self.to_dict(), f)

    @staticmethod
    def load(path: str) -> "DenoiseModel":
        with open(path, "rb") as f:
            data = pickle.load(f)
        if data.get("format") != MODEL_FORMAT:
            raise ValueError("模型格式不兼容")
        m = DenoiseModel(
            profile=data["profile"],
            name=data.get("name", "未命名模型"),
            sample_sr=data.get("sample_sr", 0),
            sample_seconds=data.get("sample_seconds", 0.0),
        )
        m.created = data.get("created", "")
        return m


def train_model(noise_files, name: str = "未命名模型", log_func=None) -> DenoiseModel:

    from scipy import signal as _sig

    clips = []
    sample_sr = 0
    for fp in noise_files:
        try:
            x, sr = audio_io.load_audio(fp)
            x = dsp.to_mono(x)
            if sample_sr == 0:
                sample_sr = sr
            elif sr != sample_sr:
                x = _sig.resample_poly(x, sample_sr, sr).astype(np.float32)
            clips.append(x)
        except Exception as e:
            if log_func:
                log_func(f"  ⚠ 跳过 {os.path.basename(fp)}: {e}")
    if not clips:
        raise ValueError("未加载到有效底噪文件")

    full = np.concatenate(clips)
    profile = dsp.learn_noise_profile(full, sample_sr)
    seconds = len(full) / sample_sr if sample_sr else 0.0
    return DenoiseModel(profile, name=name, sample_sr=sample_sr, sample_seconds=seconds)


def denoise_file(model: DenoiseModel, in_path: str, out_path: str,
                 params: dict | None = None, log_func=None) -> str:

    x, sr = audio_io.load_audio(in_path)
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)
    p["denoise_enabled"] = True
    if log_func:
        log_func(f"  降噪: {os.path.basename(in_path)} ({len(x)/sr:.1f}s)")
    out = dsp.process(x, sr, p, model.profile)
    audio_io.save_wav(out_path, out, sr)
    return out_path


def batch_denoise(model: DenoiseModel, files, out_dir: str,
                  params: dict | None = None, log_func=None, progress_cb=None) -> list:

    os.makedirs(out_dir, exist_ok=True)
    outs = []
    total = len(files)
    for i, fp in enumerate(files):
        base = os.path.splitext(os.path.basename(fp))[0]
        out_path = os.path.join(out_dir, f"{base}_denoised.wav")
        denoise_file(model, fp, out_path, params, log_func)
        outs.append(out_path)
        if progress_cb:
            progress_cb(int((i + 1) / total * 100))
    return outs


def evaluate_model(model: DenoiseModel, test_audio, sr: int,
                   params: dict | None = None) -> dict:

    x = dsp.to_mono(np.asarray(test_audio, dtype=np.float32))
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)
    p["denoise_enabled"] = True

    t0 = time.time()
    out = dsp.process(x, sr, p, model.profile)
    elapsed = time.time() - t0

    rms_in = float(np.sqrt(np.mean(x ** 2)) + 1e-12)
    rms_out = float(np.sqrt(np.mean(out ** 2)) + 1e-12)


    attenuation_db = float(20.0 * np.log10(rms_in / rms_out)) if rms_out > 0 else 60.0

    return {
        "name": model.name,
        "sample_seconds": model.sample_seconds,
        "test_duration": float(len(x) / sr) if sr else 0.0,
        "rms_in": rms_in,
        "rms_out": rms_out,
        "attenuation_db": attenuation_db,
        "elapsed": elapsed,
        "sample_sr": sr,
    }


def format_evaluation(ev: dict) -> str:

    lines = [
        f"模型名称: {ev['name']}",
        f"训练底噪时长: {ev['sample_seconds']:.1f} 秒",
        f"测试音频时长: {ev['test_duration']:.1f} 秒",
        f"输入 RMS: {ev['rms_in']:.5f}",
        f"输出 RMS: {ev['rms_out']:.5f}",
        f"底噪衰减: {ev['attenuation_db']:.1f} dB",
        f"处理耗时: {ev['elapsed']:.2f} 秒",
    ]
    return "\n".join(lines)







def train_neural_denoiser(noise_files, name="未命名模型",
                          sr=16000, epochs=30, batch_size=16, n_samples=1000,
                          seed=42, device=None, val_ratio=0.2,
                          log_func=None, progress_cb=None, loss_cb=None):

    import neural_denoiser
    return neural_denoiser.train_neural_denoiser(
        noise_files, name=name, sr=sr, epochs=epochs,
        batch_size=batch_size, n_samples=n_samples, seed=seed, device=device,
        val_ratio=val_ratio, log_func=log_func, progress_cb=progress_cb, loss_cb=loss_cb)


class NeuralDenoiseModel:


    @staticmethod
    def load(path: str, device=None):
        import neural_denoiser
        return neural_denoiser.NeuralDenoiseModel.load(path, device=device)


def denoise_file_neural(model, in_path: str, out_path: str, log_func=None) -> str:

    import neural_denoiser
    return neural_denoiser.denoise_file_neural(model, in_path, out_path, log_func=log_func)


def evaluate_neural(model, test_audio, sr: int, clean_audio=None) -> dict:

    import neural_denoiser
    return neural_denoiser.evaluate_model(model, test_audio, sr, clean_audio=clean_audio)


def format_neural_evaluation(ev: dict) -> str:
    import neural_denoiser
    return neural_denoiser.format_evaluation(ev)


def batch_denoise_neural(model, files, out_dir: str, log_func=None, progress_cb=None) -> list:

    import neural_denoiser
    return neural_denoiser.batch_denoise(model, files, out_dir, log_func=log_func, progress_cb=progress_cb)


def load_any_denoiser(path: str):

    try:
        return "spectral", DenoiseModel.load(path)
    except Exception:
        pass
    try:
        return "neural", NeuralDenoiseModel.load(path)
    except Exception:
        pass
    raise ValueError(f"无法识别降噪模型格式：{path}")
