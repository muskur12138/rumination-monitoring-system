
from __future__ import annotations

import os
import sys
import shutil
import re
import json
import traceback
import numpy as np

from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage

import audio_io
import dsp
import yolo_core
import rules
import denoise_core
from viz import build_colormap


class LogCapture:


    def __init__(self, signal):
        self.signal = signal

    def write(self, text):
        t = str(text)
        if t.strip():
            self.signal.emit(t.rstrip("\n"))

    def flush(self):
        pass






class AudioLoadWorker(QThread):
    done = pyqtSignal(object, object, object)
    error = pyqtSignal(str)

    def __init__(self, path, parent=None):
        super().__init__(parent)
        self.path = path

    def run(self):
        try:
            x, sr = audio_io.load_audio(self.path)
            S, f, t = dsp.compute_spectrogram(x, sr)
            self.done.emit(x, sr, (S, f, t))
        except Exception as e:
            self.error.emit(f"{e}\n{traceback.format_exc()}")






class TrainDenoiseWorker(QThread):
    log = pyqtSignal(str)
    progress = pyqtSignal(int)
    done = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, noise_files, name, parent=None):
        super().__init__(parent)
        self.noise_files = noise_files
        self.name = name

    def run(self):
        try:
            n = len(self.noise_files)
            self.log.emit(f"学习 {n} 个底噪文件…")
            for i, fp in enumerate(self.noise_files):
                self.log.emit(f"  [{i+1}/{n}] {os.path.basename(fp)}")
                self.progress.emit(int((i + 1) / (n + 1) * 100))
            model = denoise_core.train_model(self.noise_files, self.name, log_func=self.log.emit)
            self.progress.emit(100)
            self.done.emit(model)
        except Exception as e:
            self.error.emit(f"{e}\n{traceback.format_exc()}")


class BatchDenoiseWorker(QThread):
    log = pyqtSignal(str)
    progress = pyqtSignal(int)
    done = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, model, files, out_dir, params, parent=None):
        super().__init__(parent)
        self.model = model
        self.files = files
        self.out_dir = out_dir
        self.params = params

    def run(self):
        try:
            outs = denoise_core.batch_denoise(
                self.model, self.files, self.out_dir, self.params,
                log_func=self.log.emit, progress_cb=self.progress.emit)
            self.done.emit(outs)
        except Exception as e:
            self.error.emit(f"{e}\n{traceback.format_exc()}")


class EvaluateWorker(QThread):
    done = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, model, test_audio, sr, params, parent=None):
        super().__init__(parent)
        self.model = model
        self.test_audio = test_audio
        self.sr = sr
        self.params = params

    def run(self):
        try:
            ev = denoise_core.evaluate_model(self.model, self.test_audio, self.sr, self.params)
            self.done.emit(ev)
        except Exception as e:
            self.error.emit(f"{e}\n{traceback.format_exc()}")






class TrainNeuralDenoiseWorker(QThread):
    log = pyqtSignal(str)
    progress = pyqtSignal(int)
    loss = pyqtSignal(int, float, object)
    done = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, noise_files, name, epochs, n_samples, batch_size, sr,
                 val_ratio=0.2, parent=None):
        super().__init__(parent)
        self.noise_files = list(noise_files)
        self.name = name
        self.epochs = epochs
        self.n_samples = n_samples
        self.batch_size = batch_size
        self.sr = sr
        self.val_ratio = val_ratio

    def run(self):
        try:
            self.log.emit(f"🧠 神经网络训练：纯底噪 {len(self.noise_files)} 个文件（学习噪声特征）")
            model = denoise_core.train_neural_denoiser(
                self.noise_files, self.name,
                sr=self.sr, epochs=self.epochs, batch_size=self.batch_size,
                n_samples=self.n_samples, val_ratio=self.val_ratio,
                log_func=self.log.emit, progress_cb=self.progress.emit,
                loss_cb=lambda ep, tl, vl: self.loss.emit(ep, tl, vl))
            self.progress.emit(100)
            self.done.emit(model)
        except Exception as e:
            self.error.emit(f"{e}\n{traceback.format_exc()}")


class EvaluateNeuralWorker(QThread):
    done = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, model, test_audio, sr, clean_audio=None, parent=None):
        super().__init__(parent)
        self.model = model
        self.test_audio = test_audio
        self.sr = sr
        self.clean_audio = clean_audio

    def run(self):
        try:
            ev = denoise_core.evaluate_neural(self.model, self.test_audio, self.sr, self.clean_audio)
            self.done.emit(ev)
        except Exception as e:
            self.error.emit(f"{e}\n{traceback.format_exc()}")


class BatchDenoiseNeuralWorker(QThread):
    log = pyqtSignal(str)
    progress = pyqtSignal(int)
    done = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, model, files, out_dir, parent=None):
        super().__init__(parent)
        self.model = model
        self.files = files
        self.out_dir = out_dir

    def run(self):
        try:
            outs = denoise_core.batch_denoise_neural(
                self.model, self.files, self.out_dir,
                log_func=self.log.emit, progress_cb=self.progress.emit)
            self.done.emit(outs)
        except Exception as e:
            self.error.emit(f"{e}\n{traceback.format_exc()}")






def generate_mel_images(audio_path, out_dir, duration, low_f=20, high_f=5000,
                        log_func=None, progress_cb=None, prefix="", start_index=1,
                        overlap=0.0, t_offset=0.0):

    import librosa
    from scipy import signal as scipy_signal

    if log_func:
        log_func(f"加载音频并带通滤波 [{low_f}-{high_f}Hz]…")
    try:
        y, sr = librosa.load(audio_path, sr=None, mono=True)
    except Exception as e:
        if log_func:
            log_func(f"  ⚠ 跳过 {os.path.basename(audio_path)}：音频无法读取（{type(e).__name__}），已跳过")
        return 0, 0, 0.0

    nyq = 0.5 * sr
    high = min(high_f, nyq - 1)
    low = max(low_f, 1)
    b, a = scipy_signal.butter(4, [low / nyq, high / nyq], btype="band")
    y = scipy_signal.filtfilt(b, a, y)

    seg_samples = int(duration * sr)
    total_len = len(y)
    os.makedirs(out_dir, exist_ok=True)

    segments = []
    if overlap > 0 and total_len > seg_samples:

        step_samples = max(1, int((duration - overlap) * sr))
        starts = list(range(0, total_len - seg_samples + 1, step_samples))
        if starts[-1] + seg_samples < total_len:
            starts.append(total_len - seg_samples)
        for start in starts:
            segments.append((y[start:start + seg_samples], start / sr))
    else:
        for start in range(0, total_len, seg_samples):
            end = min(start + seg_samples, total_len)
            if end - start > sr:
                segments.append((y[start:end], start / sr))

    total = len(segments)
    if log_func:
        log_func(f"切分为 {total} 个片段，开始生成梅尔图…")

    colormap = build_colormap()
    amap = {}
    for i, (seg, t0) in enumerate(segments):
        mel = librosa.feature.melspectrogram(y=seg, sr=sr, n_fft=2048,
                                             hop_length=512, fmin=low, fmax=high)
        mel_db = librosa.power_to_db(mel, ref=np.max)


        norm = np.clip((mel_db + 80.0) / 80.0, 0.0, 1.0)
        idx = (norm * 255.0).astype(np.uint8)
        rgb = colormap[idx]
        rgb = rgb[::-1, :, :]
        H, W, _ = rgb.shape
        img = QImage(np.ascontiguousarray(rgb).tobytes(), W, H, W * 3, QImage.Format_RGB888)
        stem = f"{prefix}_" if prefix else ""
        idx = start_index + i
        gstart = t_offset + t0
        fname = os.path.join(out_dir, f"{stem}mel_{idx:03d}_{int(gstart)}s.png")
        img.save(fname, "PNG")
        amap[os.path.basename(fname)] = {"audio": audio_path, "offset": float(t0), "duration": float(duration)}

        if log_func:
            log_func(f"  [{i+1}/{total}] {os.path.basename(fname)}")
        if progress_cb:
            progress_cb(int((i + 1) / total * 100))


    if amap:
        map_path = os.path.join(out_dir, "_audio_map.json")
        try:
            existing = {}
            if os.path.exists(map_path):
                with open(map_path, "r", encoding="utf-8") as f:
                    existing = json.load(f)
            existing.update(amap)
            with open(map_path, "w", encoding="utf-8") as f:
                json.dump(existing, f, ensure_ascii=False)
        except Exception:
            pass
    return total, sr, total_len / sr


class GenMelWorker(QThread):

    log = pyqtSignal(str)
    progress = pyqtSignal(int)
    done = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, audio_path, out_dir, duration=60, parent=None):
        super().__init__(parent)
        self.audio_path = audio_path
        self.out_dir = out_dir
        self.duration = duration

    def run(self):
        try:
            n, _, _ = generate_mel_images(self.audio_path, self.out_dir, self.duration,
                                          log_func=self.log.emit, progress_cb=self.progress.emit)
            self.done.emit(f"已生成 {n} 张梅尔图到 {self.out_dir}")
        except Exception as e:
            self.error.emit(f"{e}\n{traceback.format_exc()}")


class BatchGenMelWorker(QThread):

    log = pyqtSignal(str)
    progress = pyqtSignal(int)
    done = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, audio_paths, out_dir, duration=60, parent=None):
        super().__init__(parent)
        self.audio_paths = list(audio_paths)
        self.out_dir = out_dir
        self.duration = duration

    def run(self):
        try:
            n = len(self.audio_paths)
            total = 0
            for idx, ap in enumerate(self.audio_paths):
                self.log.emit(f"[{idx + 1}/{n}] {os.path.basename(ap)}")
                prefix = re.sub(r"[^\w\-]+", "_", os.path.splitext(os.path.basename(ap))[0])

                def cb(p, _idx=idx, _n=n):
                    self.progress.emit(int((_idx + p / 100.0) / _n * 100))

                cnt, _, _ = generate_mel_images(ap, self.out_dir, self.duration,
                                                log_func=self.log.emit, progress_cb=cb, prefix=prefix)
                total += cnt
            self.progress.emit(100)
            self.done.emit(f"已从 {n} 个音频生成 {total} 张梅尔图到 {self.out_dir}")
        except Exception as e:
            self.error.emit(f"{e}\n{traceback.format_exc()}")


def _natkey(path):
    b = os.path.basename(path).lower()
    return [t.zfill(8) if t.isdigit() else t for t in re.split(r"(\d+)", b)]


def collect_audio_to_dir(input_dirs, out_dir, log_func=None, progress_cb=None):

    exts = set(audio_io.SUPPORTED_EXTS)
    found = []
    for d in input_dirs:
        for root, _, files in os.walk(d):
            for fn in files:
                if fn.lower().rsplit(".", 1)[-1] in exts:
                    found.append(os.path.join(root, fn))
    seen, uniq = set(), []
    for p in found:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    uniq.sort(key=_natkey)
    if not uniq:
        raise ValueError("所选文件夹中未找到音频文件")
    os.makedirs(out_dir, exist_ok=True)
    width = max(4, len(str(len(uniq))))
    outs = []
    total = len(uniq)
    for i, src in enumerate(uniq, start=1):
        ext = os.path.splitext(src)[1].lower() or ".wav"
        dst = os.path.join(out_dir, f"{i:0{width}d}{ext}")
        shutil.copy2(src, dst)
        outs.append(dst)
        if log_func:
            log_func(f"  [{i}/{total}] {os.path.basename(src)} -> {os.path.basename(dst)}")
        if progress_cb:
            progress_cb(int(i / total * 100))
    return outs


class CollectAudioWorker(QThread):

    log = pyqtSignal(str)
    progress = pyqtSignal(int)
    done = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, input_dirs, out_dir, parent=None):
        super().__init__(parent)
        self.input_dirs = list(input_dirs)
        self.out_dir = out_dir

    def run(self):
        try:
            outs = collect_audio_to_dir(self.input_dirs, self.out_dir,
                                        log_func=self.log.emit, progress_cb=self.progress.emit)
            self.progress.emit(100)
            self.done.emit(outs)
        except Exception as e:
            self.error.emit(f"{e}\n{traceback.format_exc()}")






class PipelineWorker(QThread):
    log = pyqtSignal(str)
    progress = pyqtSignal(int)
    done = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, cfg, parent=None):
        super().__init__(parent)
        self.cfg = cfg

    def run(self):
        try:
            cfg = self.cfg
            root = cfg["out_dir"]
            os.makedirs(root, exist_ok=True)
            params = cfg.get("params") or dict(dsp.DEFAULT_PARAMS)
            audio_files = list(cfg.get("audio_paths") or ())
            if not audio_files and cfg.get("audio_path"):
                audio_files = [cfg["audio_path"]]
            if not audio_files:
                raise ValueError("未提供音频文件")


            self.log.emit("=" * 46)
            self.log.emit(f"Step 1/3  降噪与增强（{len(audio_files)} 个文件）")
            self.progress.emit(3)
            if cfg.get("noise_model"):
                kind, model = denoise_core.load_any_denoiser(cfg["noise_model"])
                self.log.emit(f"  降噪引擎: {'神经网络' if kind == 'neural' else '谱减法'}")
                denoised = []
                out_idx = 0
                for i, fp in enumerate(audio_files):
                    out = os.path.join(root, f"denoised_{out_idx:03d}.wav")
                    try:
                        if kind == "neural":
                            denoise_core.denoise_file_neural(model, fp, out, log_func=self.log.emit)
                        else:
                            denoise_core.denoise_file(model, fp, out, params, log_func=self.log.emit)
                    except Exception as e:

                        self.log.emit(f"  ⚠ 跳过 {os.path.basename(fp)}：无法读取或处理（{e}）")
                        continue
                    denoised.append(out)
                    out_idx += 1
                if not denoised:
                    raise ValueError("所有音频都无法降噪处理，请检查音频文件是否有效")
                audio_files = denoised
            else:
                self.log.emit("  (未选择降噪模型，跳过降噪)")
            self.progress.emit(18)


            self.log.emit("Step 2/3  生成梅尔频谱图")
            img_dir = os.path.join(root, "spectrograms")
            self._clean(img_dir)
            self.progress.emit(22)
            start_idx = 1
            t_offset = 0.0
            overlap = float(cfg.get("overlap", 0) or 0)
            for fp in audio_files:
                n_imgs, _, dur_sec = generate_mel_images(
                    fp, img_dir, cfg["duration"], cfg.get("low_f", 20), cfg.get("high_f", 5000),
                    log_func=self.log.emit,
                    progress_cb=lambda p: self.progress.emit(22 + int(p * 0.48)),
                    start_index=start_idx, overlap=overlap, t_offset=t_offset)
                start_idx += n_imgs
                t_offset += dur_sec
            self.progress.emit(72)


            self.log.emit("Step 3/3  YOLO 识别与事件统计")
            yolo_out = os.path.join(root, "results")
            self._clean(yolo_out)
            results, names = yolo_core.YoloManager().predict(cfg["yolo_pt"], img_dir, yolo_out, conf=cfg.get("conf", 0.25))
            self.progress.emit(90)

            analyzer = rules.EventAnalyzer(results, names, cfg["duration"], cfg.get("rules"))
            report = analyzer.analyze()
            txt_path = os.path.join(yolo_out, "detection_report.txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(report)

            self.log.emit("")
            self.log.emit(report)
            self.log.emit("=" * 46)
            self.log.emit(f"📄 统计报告已保存: {txt_path}")
            self.log.emit(f"🖼 识别后图片已保留: {yolo_out}")
            self.progress.emit(100)
            self.done.emit({"report": report, "txt_path": txt_path, "yolo_out": yolo_out})

        except Exception as e:
            self.error.emit(f"{e}\n{traceback.format_exc()}")

    @staticmethod
    def _clean(dir_path):
        if not os.path.exists(dir_path):
            return
        for name in os.listdir(dir_path):
            p = os.path.join(dir_path, name)
            try:
                if os.path.isfile(p) or os.path.islink(p):
                    if name.endswith((".png", ".jpg", ".txt")):
                        os.unlink(p)
                elif os.path.isdir(p):
                    shutil.rmtree(p)
            except Exception:
                pass






def _label_classes(label_path: str):

    ids = []
    try:
        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if parts:
                    try:
                        ids.append(int(float(parts[0])))
                    except ValueError:
                        pass
    except OSError:
        pass
    return tuple(sorted(set(ids))) if ids else ("neg",)


def split_dataset(images_dir, labels_dir, out_root, val_ratio=0.2, seed=42,
                  log_func=None, progress_cb=None):

    exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
    imgs = sorted(f for f in os.listdir(images_dir) if f.lower().endswith(exts))

    labeled, skipped = [], 0
    for f in imgs:
        base = os.path.splitext(f)[0]
        if os.path.exists(os.path.join(labels_dir, base + ".txt")):
            labeled.append(f)
        else:
            skipped += 1
    if not labeled:
        raise ValueError("没有找到任何「已标注」的图片（images 与 labels 文件名需一一对应）")


    step = max(1, round(1.0 / val_ratio)) if val_ratio > 0 else len(labeled)
    train, val = [], []
    for i, f in enumerate(labeled):
        if i % step == 0:
            val.append(f)
        else:
            train.append(f)
    if not val:
        val.append(train.pop())
    if not train:
        train.append(val.pop())


    for split_name in ("train", "val"):
        for sub in ("images", "labels"):
            d = os.path.join(out_root, split_name, sub)
            os.makedirs(d, exist_ok=True)
            for fn in os.listdir(d):
                try:
                    os.remove(os.path.join(d, fn))
                except OSError:
                    pass

    total = len(labeled)
    done = 0

    def copy_one(f, dst_imgs, dst_lbls):
        nonlocal done
        base = os.path.splitext(f)[0]
        shutil.copy2(os.path.join(images_dir, f), os.path.join(dst_imgs, f))
        shutil.copy2(os.path.join(labels_dir, base + ".txt"), os.path.join(dst_lbls, base + ".txt"))
        done += 1
        if progress_cb:
            progress_cb(int(done / total * 100))

    t_imgs = os.path.join(out_root, "train", "images")
    t_lbls = os.path.join(out_root, "train", "labels")
    v_imgs = os.path.join(out_root, "val", "images")
    v_lbls = os.path.join(out_root, "val", "labels")
    for f in train:
        copy_one(f, t_imgs, t_lbls)
    for f in val:
        copy_one(f, v_imgs, v_lbls)

    return len(train), len(val), skipped


class SplitDatasetWorker(QThread):

    log = pyqtSignal(str)
    progress = pyqtSignal(int)
    done = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, images_dir, labels_dir, out_root, val_ratio, parent=None):
        super().__init__(parent)
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.out_root = out_root
        self.val_ratio = val_ratio

    def run(self):
        try:
            res = split_dataset(self.images_dir, self.labels_dir, self.out_root, self.val_ratio,
                                log_func=self.log.emit, progress_cb=self.progress.emit)
            self.progress.emit(100)
            self.done.emit(res)
        except Exception as e:
            self.error.emit(f"{e}\n{traceback.format_exc()}")


class TrainYoloWorker(QThread):
    log = pyqtSignal(str)
    progress = pyqtSignal(int)
    done = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, train_dir, val_dir, classes_str, base_model, epochs, batch, imgsz=640, save_dir='', parent=None):
        super().__init__(parent)
        self.args = (train_dir, val_dir, classes_str, base_model, epochs, batch, imgsz, save_dir)

    def run(self):
        original = sys.stdout
        sys.stdout = LogCapture(self.log)
        try:
            t, v, c, m, e, b, sz, sd = self.args
            self.log.emit(f"准备数据集… train={t} val={v}")
            mgr = yolo_core.YoloManager()
            yaml_path = mgr.create_yaml(t, v, c)
            self.log.emit(f"数据配置已生成: {yaml_path}")
            self.log.emit(f"开始训练（epochs={e}, batch={b}, imgsz={sz}）…")
            best = mgr.train(m, yaml_path, e, b, imgsz=sz, project=(sd or 'runs/train'))
            self.progress.emit(100)
            self.done.emit(best)
        except Exception as err:
            self.error.emit(f"训练出错:\n{traceback.format_exc()}")
        finally:
            sys.stdout = original


class PreAnnotateWorker(QThread):

    log = pyqtSignal(str)
    progress = pyqtSignal(int)
    done = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, model_path, images_dir, labels_dir, conf=0.2, parent=None):
        super().__init__(parent)
        self.model_path = model_path
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.conf = conf

    def run(self):
        try:
            res = yolo_core.YoloManager().preannotate(
                self.model_path, self.images_dir, self.labels_dir,
                conf=self.conf, log_func=self.log.emit, progress_cb=self.progress.emit)
            self.progress.emit(100)
            self.done.emit(res)
        except Exception as e:
            self.error.emit(f"{e}\n{traceback.format_exc()}")
