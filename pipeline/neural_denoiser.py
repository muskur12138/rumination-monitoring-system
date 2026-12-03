
from __future__ import annotations

import os
import time
from math import gcd

import numpy as np
from scipy import signal as _sig


N_FFT = 256
HOP = 64
F_BINS = N_FFT // 2 + 1
SEG_FRAMES = 64
LOG_LO = -8.0
LOG_HI = 0.0
MASK_FLOOR = 0.05

MODEL_FORMAT = "neural_denoise_v3"






def _stft(x: np.ndarray, sr: int):
    f, _, Z = _sig.stft(x, fs=sr, nperseg=N_FFT, noverlap=N_FFT - HOP, window="hann")
    return Z


def _istft(Z, sr: int, length: int):
    _, y = _sig.istft(Z, fs=sr, nperseg=N_FFT, noverlap=N_FFT - HOP, window="hann")
    if len(y) > length:
        y = y[:length]
    elif len(y) < length:
        y = np.pad(y, (0, length - len(y)))
    return y


def _logmag(mag: np.ndarray) -> np.ndarray:
    return np.log10(mag + 1e-7)


def _norm(logmag: np.ndarray) -> np.ndarray:

    return np.clip((logmag - LOG_LO) / (LOG_HI - LOG_LO), 0.0, 1.0)


def _unnorm(x_norm: np.ndarray) -> np.ndarray:

    return x_norm * (LOG_HI - LOG_LO) + LOG_LO


def _resample(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:

    if src_sr == dst_sr:
        return x.astype(np.float32)
    g = gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g
    return _sig.resample_poly(x.astype(np.float64), up, down).astype(np.float32)


def _load_mono(path: str, sr: int):
    import audio_io
    x, s = audio_io.load_audio(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return _resample(x.astype(np.float32), int(s), sr)






class NoiseAutoencoder:


    @staticmethod
    def build():
        import torch
        import torch.nn as nn

        def gn(ch):
            return nn.GroupNorm(min(8, ch), ch)

        def conv_block(cin, cout, stride=1):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, stride=stride, padding=1),
                gn(cout),
                nn.ReLU(inplace=True),
            )

        class _AE(nn.Module):
            def __init__(self, in_ch=1, ch=32, latent_ch=8):
                super().__init__()

                self.enc = nn.Sequential(
                    conv_block(in_ch, ch),
                    conv_block(ch, ch),
                    conv_block(ch, ch * 2, stride=2),
                    conv_block(ch * 2, ch * 2),
                    conv_block(ch * 2, ch * 4, stride=2),
                    conv_block(ch * 4, ch * 4),
                    conv_block(ch * 4, latent_ch, stride=2),
                )

                self.dec = nn.Sequential(
                    nn.ConvTranspose2d(latent_ch, ch * 4, 3, stride=2, padding=1, output_padding=1),
                    gn(ch * 4), nn.ReLU(inplace=True),
                    conv_block(ch * 4, ch * 4),
                    nn.ConvTranspose2d(ch * 4, ch * 2, 3, stride=2, padding=1, output_padding=1),
                    gn(ch * 2), nn.ReLU(inplace=True),
                    conv_block(ch * 2, ch * 2),
                    nn.ConvTranspose2d(ch * 2, ch, 3, stride=2, padding=1, output_padding=1),
                    gn(ch), nn.ReLU(inplace=True),
                    conv_block(ch, ch),
                    nn.Conv2d(ch, in_ch, 3, padding=1),
                    nn.Sigmoid(),
                )

            def forward(self, x):
                B, C, F, T = x.shape
                pad_f = (-F) % 8
                pad_t = (-T) % 8
                if pad_f or pad_t:
                    x = nn.functional.pad(x, (0, pad_t, 0, pad_f), mode="constant", value=0.0)
                e = self.enc(x)
                d = self.dec(e)
                if pad_f or pad_t:
                    d = d[:, :, :F, :T]
                return d

        return _AE()






class NeuralDenoiseModel:


    def __init__(self, net, name: str = "未命名模型", sr: int = 16000,
                 sample_seconds: float = 0.0, n_samples: int = 0, epochs: int = 0,
                 device=None):
        self.net = net
        self.name = name
        self.sr = int(sr)
        self.sample_seconds = float(sample_seconds)
        self.n_samples = int(n_samples)
        self.epochs = int(epochs)
        self.device = str(device) if device is not None else "cpu"
        self.created = time.strftime("%Y-%m-%d %H:%M:%S")

    def to_dict(self):
        return {
            "format": MODEL_FORMAT,
            "name": self.name,
            "sr": self.sr,
            "n_fft": N_FFT,
            "hop": HOP,
            "sample_seconds": self.sample_seconds,
            "n_samples": self.n_samples,
            "epochs": self.epochs,
            "device": self.device,
            "created": self.created,
            "state_dict": {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
        }

    def save(self, path: str):
        import torch
        torch.save(self.to_dict(), path)

    @staticmethod
    def load(path: str, device=None) -> "NeuralDenoiseModel":
        import torch
        data = torch.load(path, map_location="cpu")
        if data.get("format") != MODEL_FORMAT:
            raise ValueError("模型格式不兼容（不是 v3 神经网络降噪模型）")
        if device is None:
            saved = data.get("device", "cpu")

            device = saved if (saved != "cpu" and torch.cuda.is_available()) else "cpu"
        net = NoiseAutoencoder.build()
        net.load_state_dict(data["state_dict"])
        net.to(device)
        net.eval()
        m = NeuralDenoiseModel(net, name=data.get("name", "未命名模型"),
                               sr=data.get("sr", 16000), device=device)
        m.sample_seconds = data.get("sample_seconds", 0.0)
        m.n_samples = data.get("n_samples", 0)
        m.epochs = data.get("epochs", 0)
        m.created = data.get("created", "")
        return m

    def _noise_ratio(self, logmag: np.ndarray):

        import torch
        x = torch.from_numpy(_norm(logmag)[None, None].astype(np.float32))
        T = x.shape[3]
        chunk = 256
        outs = []
        with torch.no_grad():
            for s in range(0, T, chunk):
                xb = x[:, :, :, s:s + chunk].to(self.device)
                outs.append(self.net(xb)[0, 0].cpu())
        recon = torch.cat(outs, dim=1).numpy()
        recon_log = _unnorm(recon)


        diff = recon_log - logmag
        diff = diff - np.median(diff)
        ratio = 10.0 ** diff
        return ratio

    def denoise(self, x: np.ndarray, sr: int) -> np.ndarray:

        x = np.asarray(x, dtype=np.float32)
        if x.ndim > 1:
            x = x.mean(axis=1)
        orig_sr = int(sr)
        if sr != self.sr:
            x = _resample(x, orig_sr, self.sr)
            sr = self.sr
        min_len = N_FFT + HOP
        orig_len = len(x)
        if orig_len < min_len:
            x = np.pad(x, (0, min_len - orig_len))

        Z = _stft(x, sr)
        mag = np.abs(Z)
        ratio = self._noise_ratio(_logmag(mag))
        mask = np.clip(1.0 - ratio, MASK_FLOOR, 1.0)
        Z_clean = Z * mask.astype(np.float32)
        y = _istft(Z_clean, sr, orig_len)
        if orig_sr != self.sr:
            y = _resample(y, self.sr, orig_sr)
        return y.astype(np.float32)

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:

        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 1:
            return self.denoise(x, sr)
        outs = [self.denoise(x[:, c], sr) for c in range(x.shape[1])]
        return np.stack(outs, axis=1).astype(np.float32)


def denoise_file_neural(model: NeuralDenoiseModel, in_path: str, out_path: str,
                        log_func=None) -> str:

    import audio_io
    x, sr = audio_io.load_audio(in_path)
    if log_func:
        log_func(f"  神经网络降噪: {os.path.basename(in_path)} ({len(x) / sr:.1f}s)")
    out = model.process(x, sr)
    audio_io.save_wav(out_path, out, sr)
    return out_path






def _random_segment(clips, seg_samples, rng):

    idx = rng.randint(0, len(clips))
    c = clips[idx]
    if len(c) >= seg_samples:
        start = rng.randint(0, len(c) - seg_samples)
        return c[start:start + seg_samples].astype(np.float32)
    seg = np.zeros(seg_samples, dtype=np.float32)
    seg[:len(c)] = c
    return seg


def _build_noise_dataset(noise_clips, n_samples, seg_samples, sr, rng):

    X = np.zeros((n_samples, 1, F_BINS, SEG_FRAMES), dtype=np.float32)
    for i in range(n_samples):
        n = _random_segment(noise_clips, seg_samples, rng)
        mag = np.abs(_stft(n, sr))[:, :SEG_FRAMES]
        X[i, 0] = _norm(_logmag(mag))
    return X


def train_neural_denoiser(noise_files, name: str = "未命名模型",
                          sr: int = 16000, epochs: int = 30, batch_size: int = 16,
                          n_samples: int = 1000, seed: int = 42, device=None,
                          val_ratio: float = 0.2,
                          log_func=None, progress_cb=None, loss_cb=None) -> NeuralDenoiseModel:

    import torch
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    torch.set_num_threads(max(1, min(8, (os.cpu_count() or 4))))
    torch.manual_seed(seed)

    if log_func:
        tag = "GPU (CUDA)" if device.type == "cuda" else "CPU（未检测到 CUDA）"
        log_func(f"设备: {tag}")
        log_func(f"加载 {len(noise_files)} 个纯底噪文件…")

    noise_clips = []
    for fp in noise_files:
        try:
            noise_clips.append(_load_mono(fp, sr))
        except Exception as e:
            if log_func:
                log_func(f"  ⚠ 跳过 {os.path.basename(fp)}: {e}")
    if not noise_clips:
        raise ValueError("未加载到有效底噪文件")

    rng = np.random.RandomState(seed)
    seg_samples = N_FFT + (SEG_FRAMES - 1) * HOP


    n_clips = len(noise_clips)
    train_clips, val_clips = noise_clips, []
    if 0 < val_ratio < 1 and n_clips >= 2:
        n_val = max(1, min(int(round(n_clips * val_ratio)), n_clips - 1))
        perm = rng.permutation(n_clips)
        val_idx = set(int(i) for i in perm[:n_val])
        train_clips = [c for i, c in enumerate(noise_clips) if i not in val_idx]
        val_clips = [c for i, c in enumerate(noise_clips) if i in val_idx]

    if log_func:
        if val_clips:
            log_func(f"训练/验证划分：训练 {len(train_clips)} 文件 · 验证 {len(val_clips)} 文件（{val_ratio:.0%}）")
        else:
            log_func(f"从底噪中截取 {n_samples} 个窗口，训练噪声自编码器…")

    X_train = _build_noise_dataset(train_clips, n_samples, seg_samples, sr, rng)
    X_val = None
    if val_clips:
        n_val_samples = max(32, n_samples // 4)
        X_val = _build_noise_dataset(val_clips, n_val_samples, seg_samples, sr, rng)
    total_seconds = sum(len(c) for c in noise_clips) / sr

    net = NoiseAutoencoder.build().to(device)
    optim = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()

    Xt = torch.from_numpy(X_train)
    Xv = torch.from_numpy(X_val) if X_val is not None else None
    n_batches = max(1, n_samples // batch_size)

    net.train()
    for ep in range(epochs):
        perm = torch.randperm(n_samples)
        total_loss = 0.0
        for b in range(n_batches):
            idx = perm[b * batch_size:(b + 1) * batch_size]
            if len(idx) == 0:
                continue
            xb = Xt[idx].to(device)
            pred = net(xb)
            loss = loss_fn(pred, xb)
            optim.zero_grad()
            loss.backward()
            optim.step()
            total_loss += float(loss.item()) * len(idx)
        avg = total_loss / n_samples


        val_avg = None
        if Xv is not None:
            net.eval()
            with torch.no_grad():
                nv = len(Xv)
                v_total = 0.0
                for b in range(max(1, nv // batch_size)):
                    vb = Xv[b * batch_size:(b + 1) * batch_size].to(device)
                    v_total += float(loss_fn(net(vb), vb).item()) * len(vb)
                val_avg = v_total / nv
            net.train()

        if log_func and (ep % max(1, epochs // 5) == 0 or ep == epochs - 1):
            line = f"  epoch {ep + 1}/{epochs}  train={avg:.5f}"
            if val_avg is not None:
                line += f"  val={val_avg:.5f}"
            log_func(line)
        if loss_cb:
            loss_cb(ep + 1, avg, val_avg)
        if progress_cb:
            progress_cb(int((ep + 1) / epochs * 100))

    net.eval()
    model = NeuralDenoiseModel(net, name=name, sr=sr,
                               sample_seconds=total_seconds,
                               n_samples=n_samples, epochs=epochs, device=device)
    return model






def evaluate_model(model: NeuralDenoiseModel, test_audio, sr: int,
                   clean_audio=None) -> dict:

    x = np.asarray(test_audio, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)

    t0 = time.time()
    out = model.process(x, sr)
    elapsed = time.time() - t0

    rms_in = float(np.sqrt(np.mean(x ** 2)) + 1e-12)
    rms_out = float(np.sqrt(np.mean(out ** 2)) + 1e-12)
    attenuation_db = float(20.0 * np.log10(rms_in / rms_out)) if rms_out > 0 else 60.0

    res = {
        "name": model.name,
        "n_samples": model.n_samples,
        "epochs": model.epochs,
        "test_duration": float(len(x) / sr) if sr else 0.0,
        "rms_in": rms_in,
        "rms_out": rms_out,
        "attenuation_db": attenuation_db,
        "energy_ratio": float(rms_out / rms_in),
        "elapsed": elapsed,
    }
    if clean_audio is not None:
        c = np.asarray(clean_audio, dtype=np.float32)
        if c.ndim > 1:
            c = c.mean(axis=1)
        n = min(len(x), len(c), len(out))
        xc, cc, oc = x[:n], c[:n], out[:n]
        p_noise_in = float(np.sum((xc - cc) ** 2))
        p_noise_out = float(np.sum((oc - cc) ** 2))
        p_sig = float(np.sum(cc ** 2)) + 1e-12
        res["snr_in"] = 10.0 * np.log10(p_sig / (p_noise_in + 1e-12))
        res["snr_out"] = 10.0 * np.log10(p_sig / (p_noise_out + 1e-12))
        res["snr_gain"] = res["snr_out"] - res["snr_in"]
    return res


def format_evaluation(ev: dict) -> str:

    lines = [
        f"模型名称: {ev['name']}",
        f"训练窗口/轮数: {ev.get('n_samples', 0)} 个 · {ev.get('epochs', 0)} 轮",
        f"测试音频时长: {ev['test_duration']:.1f} 秒",
        f"输入 RMS: {ev['rms_in']:.5f}",
        f"输出 RMS: {ev['rms_out']:.5f}",
        f"底噪衰减: {ev['attenuation_db']:.1f} dB",
        f"输出/输入能量比: {ev.get('energy_ratio', 0):.3f}",
    ]
    if "snr_in" in ev:
        lines += [
            f"信噪比: {ev['snr_in']:.1f} dB -> {ev['snr_out']:.1f} dB",
            f"SNR 提升: {ev['snr_gain']:+.1f} dB",
        ]
    lines.append(f"处理耗时: {ev['elapsed']:.2f} 秒")
    return "\n".join(lines)


def batch_denoise(model: NeuralDenoiseModel, files, out_dir: str,
                  log_func=None, progress_cb=None) -> list:

    os.makedirs(out_dir, exist_ok=True)
    outs = []
    total = len(files)
    for i, fp in enumerate(files):
        base = os.path.splitext(os.path.basename(fp))[0]
        out_path = os.path.join(out_dir, f"{base}_denoised.wav")
        denoise_file_neural(model, fp, out_path, log_func=log_func)
        outs.append(out_path)
        if progress_cb:
            progress_cb(int((i + 1) / total * 100))
    return outs
