
import os
import sys
import tempfile
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication
import audio_io
import dsp
import denoise_core
import workers
from rules import EventAnalyzer, EventRule


def test_dsp():
    sr = 44100
    t = np.arange(sr * 2) / sr
    tone = 0.3 * np.sin(2 * np.pi * 440 * t) * (np.abs(np.sin(2 * np.pi * 2 * t)) > 0.5)
    noise = 0.05 * np.random.randn(sr * 2).astype(np.float32)
    profile = dsp.learn_noise_profile(noise, sr)
    p = dict(dsp.DEFAULT_PARAMS); p["denoise_enabled"] = True
    out = dsp.process(tone + noise, sr, p, profile)
    assert len(out) == len(tone)
    print("[1/5] DSP 谱减法 OK")


def test_model():
    sr = 44100
    noise = (0.05 * np.random.randn(sr)).astype(np.float32)
    tmp = tempfile.mktemp(suffix=".wav")
    audio_io.save_wav(tmp, noise, sr)
    m = denoise_core.train_model([tmp], "测试")
    ev = denoise_core.evaluate_model(m, noise, sr)
    assert ev["attenuation_db"] > 0
    os.remove(tmp)
    print(f"[2/5] 降噪模型训练/测评 OK (衰减 {ev['attenuation_db']:.1f} dB)")


def test_rules():
    class T:
        def __init__(self, a): self._a = a
        def cpu(self): return self
        def numpy(self): return self._a
    class B:
        def __init__(self, cls, xyxyn): self.cls = T(cls); self.xyxyn = T(xyxyn)
    class R:
        def __init__(self, p, cls, xyxyn): self.path = p; self.boxes = B(cls, xyxyn)
    def box(x1, x2):
        return np.array([[x1, 0.5, x2, 0.5]])

    results = [
        R("mel_001_0s.png", [0, 0], np.array([[0.0, 0.5, 0.2, 0.5], [0.3, 0.5, 0.5, 0.5]])),
        R("mel_002_10s.png", [0], box(0.0, 0.2)),
    ]
    ana = EventAnalyzer(results, {0: "咀嚼"}, 10, [EventRule("咀嚼", 3, "吞咽")])
    rep = ana.analyze()
    assert "咀嚼次数: 3 次" in rep, rep
    assert "吞咽次数: 1 次" in rep, rep
    assert "最多连续咀嚼: 2 次" in rep, rep
    assert "最少连续咀嚼: 1 次" in rep, rep
    assert "平均每次吞咽需要咀嚼: 3.0 次" in rep, rep
    print("[3/5] 规则引擎（咀嚼/吞咽/连续指标）OK")


def test_mel():
    sr = 44100
    x = (0.3 * np.sin(2 * np.pi * 440 * np.arange(sr * 8) / sr)).astype(np.float32)
    tmp = tempfile.mktemp(suffix=".wav")
    audio_io.save_wav(tmp, x, sr)
    out = tempfile.mkdtemp()
    n, _ = workers.generate_mel_images(tmp, out, 5)
    pngs = [f for f in os.listdir(out) if f.endswith(".png")]
    assert n == 2 and len(pngs) == 2
    os.remove(tmp)
    print("[4/5] 梅尔图生成 OK")


def test_neural_denoiser():

    sr = 16000
    rng = np.random.RandomState(0)
    noise = (0.3 * rng.randn(sr * 10)).astype(np.float32)
    tmpd = tempfile.mkdtemp()
    nf = os.path.join(tmpd, "noise.wav")
    audio_io.save_wav(nf, noise, sr)

    model = denoise_core.train_neural_denoiser(
        [nf], "冒烟", sr=sr, epochs=20, n_samples=500, batch_size=32)

    tt = np.arange(sr * 3) / sr
    tc = (0.4 * np.sin(2 * np.pi * 400 * tt)
          + 0.3 * np.sin(2 * np.pi * 800 * tt)
          + 0.2 * np.sin(2 * np.pi * 1500 * tt)).astype(np.float32)
    tn = (0.3 * rng.randn(sr * 3)).astype(np.float32)
    gain = np.sqrt(np.mean(tc ** 2) / (np.mean(tn ** 2) * 10 ** (5 / 10)))
    noisy = tc + gain * tn
    out = model.process(noisy, sr)

    snr_in = 10 * np.log10(np.sum(tc ** 2) / np.sum((gain * tn) ** 2))
    snr_out = 10 * np.log10(np.sum(tc ** 2) / np.sum((out - tc) ** 2))
    print(f"[6/5] 神经网络降噪 OK (SNR {snr_in:.1f}dB -> {snr_out:.1f}dB)")
    assert snr_out > snr_in + 3.0, f"降噪增益不足: {snr_in:.1f} -> {snr_out:.1f}"


def test_neural_workers():

    sr = 16000
    rng = np.random.RandomState(1)
    noise = (0.3 * rng.randn(sr * 6)).astype(np.float32)
    d = tempfile.mkdtemp()
    nf = os.path.join(d, "n.wav")
    audio_io.save_wav(nf, noise, sr)

    losses, done = [], []
    w = workers.TrainNeuralDenoiseWorker([nf], "冒烟", 15, 300, 32, sr)
    w.loss.connect(lambda e, tl, vl: losses.append((e, tl)))
    w.done.connect(done.append)
    w.error.connect(lambda e: (_ for _ in ()).throw(AssertionError(e)))
    w.run()
    assert len(done) == 1 and len(losses) == 15 and losses[0][1] > losses[-1][1]

    tt = np.arange(sr * 3) / sr
    tc = (0.4 * np.sin(2 * np.pi * 400 * tt) + 0.3 * np.sin(2 * np.pi * 800 * tt)
          + 0.2 * np.sin(2 * np.pi * 1500 * tt)).astype(np.float32)
    tn = (0.3 * rng.randn(sr * 3)).astype(np.float32)
    g = np.sqrt(np.mean(tc ** 2) / (np.mean(tn ** 2) * 10 ** 0.5))
    noisy = tc + g * tn

    ev = []
    ew = workers.EvaluateNeuralWorker(done[0], noisy, sr, tc)
    ew.done.connect(ev.append)
    ew.error.connect(lambda e: (_ for _ in ()).throw(AssertionError(e)))
    ew.run()
    assert ev[0]["snr_gain"] > 2.0, f"SNR 增益不足: {ev[0]['snr_gain']:.1f} dB"

    f1 = os.path.join(d, "a.wav")
    audio_io.save_wav(f1, noisy, sr)
    bo = []
    bw = workers.BatchDenoiseNeuralWorker(done[0], [f1], d)
    bw.done.connect(bo.append)
    bw.error.connect(lambda e: (_ for _ in ()).throw(AssertionError(e)))
    bw.run()
    assert len(bo[0]) == 1 and os.path.exists(bo[0][0])
    print("[7/5] 神经网络 worker 线程 OK")


def test_pipeline(yolo_pt):
    if not yolo_pt or not os.path.exists(yolo_pt):
        print("[5/5] 跳过端到端测试（未提供 YOLO 模型）")
        return
    sr = 44100
    t = np.arange(sr * 12) / sr
    x = (0.3 * np.sin(2 * np.pi * 300 * t) + 0.03 * np.random.randn(sr * 12)).astype(np.float32)
    tmp = tempfile.mktemp(suffix=".wav")
    audio_io.save_wav(tmp, x, sr)

    cfg = {
        "audio_path": tmp, "noise_model": None, "yolo_pt": yolo_pt,
        "out_dir": tempfile.mkdtemp(), "duration": 5, "low_f": 20, "high_f": 5000,
        "params": dict(dsp.DEFAULT_PARAMS), "rules": [EventRule("咀嚼", 5, "反刍")],
    }
    logs = []
    w = workers.PipelineWorker(cfg)
    w.log.connect(logs.append)
    w.error.connect(lambda e: (_ for _ in ()).throw(AssertionError(e)))
    w.run()
    assert any("统计报告已保存" in l for l in logs), logs
    print("[5/5] 端到端流水线 OK")


if __name__ == "__main__":
    app = QApplication([])
    yolo = sys.argv[1] if len(sys.argv) > 1 else None
    test_dsp()
    test_model()
    test_rules()
    test_mel()
    test_neural_denoiser()
    test_neural_workers()
    test_pipeline(yolo)
    print("=== 全部冒烟测试通过 ===")
