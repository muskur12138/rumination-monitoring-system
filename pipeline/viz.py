
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import zoom
from PyQt5.QtCore import Qt, pyqtSignal, QRectF, QPointF, QTimer
from PyQt5.QtGui import (QImage, QPainter, QColor, QPen, QFont, QPainterPath,
                         QPolygonF, QPixmap, QLinearGradient, QBrush)
from PyQt5.QtWidgets import QWidget






_COLORMAP_ANCHORS = {
    "viridis": [
        [0.267, 0.005, 0.329],
        [0.229, 0.322, 0.546],
        [0.127, 0.568, 0.550],
        [0.369, 0.789, 0.382],
        [0.993, 0.906, 0.144],
    ],
    "magma": [
        [0.001, 0.000, 0.014],
        [0.254, 0.041, 0.412],
        [0.519, 0.185, 0.477],
        [0.802, 0.385, 0.399],
        [0.990, 0.863, 0.752],
    ],
    "inferno": [
        [0.001, 0.000, 0.014],
        [0.295, 0.075, 0.357],
        [0.690, 0.227, 0.159],
        [0.937, 0.455, 0.111],
        [0.988, 0.906, 0.145],
    ],
}


def build_colormap(name="viridis") -> np.ndarray:

    anchors = np.array(_COLORMAP_ANCHORS.get(name, _COLORMAP_ANCHORS["viridis"]), dtype=np.float64)
    x = np.linspace(0.0, 1.0, 256)
    xa = np.linspace(0.0, 1.0, anchors.shape[0])
    lut = np.empty((256, 3), dtype=np.float64)
    for i in range(3):
        lut[:, i] = np.interp(x, xa, anchors[:, i])
    return (np.clip(lut, 0.0, 1.0) * 255.0).astype(np.uint8)


_COLORMAP = build_colormap("viridis")


def _envelope(x: np.ndarray, buckets: int):

    n = len(x)
    if n == 0:
        return None, None
    buckets = max(1, min(buckets, n))
    edges = np.linspace(0, n, buckets + 1).astype(np.int64)
    idx = edges[:-1]
    mn = np.minimum.reduceat(x, idx).astype(np.float32)
    mx = np.maximum.reduceat(x, idx).astype(np.float32)
    return mn, mx






class WaveformWidget(QWidget):
    startChanged = pyqtSignal(float)


    ENVELOPE_BUCKETS = 262144

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(120)
        self._mn = None
        self._mx = None
        self._sr = 0
        self._dur = 0.0
        self._start = 0.0
        self._playhead = -1.0

        self._view_start = 0.0
        self._view_span = 0.0

        self._press_pos = None
        self._press_view_start = 0.0
        self._dragging = False
        self._bg = QColor(13, 17, 23)
        self._wave = QColor(99, 102, 241)
        self._start_col = QColor(248, 113, 113)
        self._play_col = QColor(245, 158, 11)
        self._proc = None
        self._proc_sr = 0
        self._proc_start = 0.0
        self._proc_col = QColor(34, 211, 238)
        self._cache = None

    def set_waveform(self, x: np.ndarray, sr: int):
        m = np.asarray(x, dtype=np.float32)
        if m.ndim > 1:
            m = m.mean(axis=1)
        self._sr = int(sr)
        self._dur = len(m) / sr if sr else 0.0
        self._mn, self._mx = _envelope(m, self.ENVELOPE_BUCKETS)
        self._start = 0.0
        self._playhead = -1.0
        self._view_start = 0.0
        self._view_span = 0.0
        self._proc = None
        self._cache = None
        self.update()


    def _span(self) -> float:
        return self._view_span if self._view_span > 0 else self._dur

    def _t_to_x(self, t: float, w: int) -> float:
        span = self._span()
        if span <= 0:
            return 0.0
        return (t - self._view_start) / span * w

    def _x_to_t(self, x: float, w: int) -> float:
        span = self._span()
        if w <= 0:
            return 0.0
        return self._view_start + x / w * span

    def set_start(self, sec: float):
        self._start = max(0.0, min(sec, self._dur))
        self.update()

    def get_start(self) -> float:
        return self._start

    def set_playhead(self, sec: float):
        self._playhead = sec
        self.update()

    def clear_playhead(self):
        self._playhead = -1.0
        self.update()

    def set_processed(self, x, start_sec, sr):

        m = np.asarray(x, dtype=np.float32)
        if m.ndim > 1:
            m = m.mean(axis=1)
        self._proc = m
        self._proc_sr = int(sr)
        self._proc_start = float(start_sec)
        self._cache = None
        self.update()

    def clear_processed(self):
        self._proc = None
        self._cache = None
        self.update()

    def reset_view(self):

        self._view_start = 0.0
        self._view_span = 0.0
        self._cache = None
        self.update()

    def _render_cache(self):

        w = max(1, self.width())
        h = max(1, self.height())
        dpr = self.devicePixelRatioF()
        pm = QPixmap(int(w * dpr), int(h * dpr))
        pm.setDevicePixelRatio(dpr)
        pm.fill(self._bg)
        if self._mn is None or self._dur <= 0:
            self._cache = pm
            return
        p = QPainter(pm)
        mid = h / 2.0

        p.setPen(QPen(QColor(42, 45, 58), 1))
        p.drawLine(0, int(mid), w, int(mid))


        n_full = len(self._mn)
        span = self._span()
        i0 = int(self._view_start / self._dur * n_full)
        i0 = max(0, min(n_full - 1, i0))
        i1 = int((self._view_start + span) / self._dur * n_full)
        i1 = max(i0 + 1, min(n_full, i1))
        sub_mn = self._mn[i0:i1]
        sub_mx = self._mx[i0:i1]

        if len(sub_mn) > w:
            sub_mn = _envelope(sub_mn, w)[0]
            sub_mx = _envelope(sub_mx, w)[1]

        n = len(sub_mn)
        p.setPen(QPen(self._wave, 1))
        amp = (h - 6) / 2.0
        for i in range(n):
            x = i * w / n
            y0 = int(mid - sub_mx[i] * amp)
            y1 = int(mid - sub_mn[i] * amp)
            p.drawLine(int(x), y0, int(x), y1)


        if self._proc is not None and self._proc_sr > 0:
            self._draw_processed(p, w, h, mid, amp)
        p.end()
        self._cache = pm

    def _draw_processed(self, p, w, h, mid, amp):

        p_sr = self._proc_sr
        p_len = len(self._proc)
        p_start = self._proc_start
        p_end = p_start + p_len / p_sr
        span = self._span()
        vs, ve = self._view_start, self._view_start + span
        lo, hi = max(vs, p_start), min(ve, p_end)
        if hi <= lo:
            return
        a = int((lo - p_start) * p_sr)
        b = int((hi - p_start) * p_sr)
        a = max(0, min(p_len, a))
        b = max(a + 1, min(p_len, b))
        sub = self._proc[a:b]
        px0 = int(self._t_to_x(lo, w))
        px1 = int(self._t_to_x(hi, w))
        if px1 <= px0 or len(sub) < 2:
            return
        mn, mx = _envelope(sub, px1 - px0)
        p.setPen(QPen(self._proc_col, 1))
        for i in range(len(mn)):
            x = px0 + i
            y0 = int(mid - mx[i] * amp)
            y1 = int(mid - mn[i] * amp)
            p.drawLine(x, y0, x, y1)

    def paintEvent(self, _ev):
        p = QPainter(self)
        if (self._cache is None
                or self._cache.width() != int(self.width() * self.devicePixelRatioF())
                or self._cache.height() != int(self.height() * self.devicePixelRatioF())):
            self._render_cache()
        p.drawPixmap(0, 0, self._cache)

        if self._mn is None or self._dur <= 0:
            p.setPen(QColor(139, 147, 165))
            p.drawText(self.rect(), Qt.AlignCenter,
                       "载入音频后显示波形 · 滚轮缩放 / 拖拽平移 / 双击复位")
            p.end()
            return

        w, h = self.width(), self.height()

        sx = int(self._t_to_x(self._start, w))
        if 0 <= sx <= w:
            p.setPen(QPen(self._start_col, 2))
            p.drawLine(sx, 0, sx, h)

        if 0 <= self._playhead <= self._dur:
            px = int(self._t_to_x(self._playhead, w))
            if 0 <= px <= w:
                p.setPen(QPen(self._play_col, 2))
                p.drawLine(px, 0, px, h)
        p.end()


    def mousePressEvent(self, ev):
        if self._dur <= 0:
            return
        self._press_pos = ev.pos()
        self._press_view_start = self._view_start
        self._dragging = False

    def mouseMoveEvent(self, ev):
        if self._press_pos is None or self._dur <= 0:
            return
        dx = ev.x() - self._press_pos.x()
        if not self._dragging and abs(dx) > 4:
            self._dragging = True
        if self._dragging:
            span = self._span()
            dt = -dx / max(1, self.width()) * span
            self._view_start = max(0.0, min(self._press_view_start + dt, self._dur - span))
            self._cache = None
            self.update()

    def mouseReleaseEvent(self, ev):
        if self._press_pos is None:
            return
        if not self._dragging:

            t = self._x_to_t(ev.x(), self.width())
            self.set_start(t)
            self.startChanged.emit(t)
        self._press_pos = None
        self._dragging = False

    def mouseDoubleClickEvent(self, ev):
        self.reset_view()

    def wheelEvent(self, ev):
        if self._dur <= 0:
            return
        w = self.width()
        t = self._x_to_t(ev.x(), w)
        delta = ev.angleDelta().y()
        if delta == 0:
            return
        factor = 0.8 if delta > 0 else 1.25
        if self._view_span <= 0:
            self._view_span = self._dur
        new_span = max(0.05, min(self._dur, self._view_span * factor))

        frac = (t - self._view_start) / self._view_span if self._view_span > 0 else 0.0
        self._view_start = t - frac * new_span
        self._view_span = new_span

        if self._view_span >= self._dur * 0.999:
            self._view_start = 0.0
            self._view_span = 0.0
        else:
            self._view_start = max(0.0, min(self._view_start, self._dur - self._view_span))
        self._cache = None
        self.update()






class SpectrogramWidget(QWidget):
    clicked = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(140)
        self._S_db = None
        self._f = None
        self._t = None
        self._img = None
        self._img_w = 0
        self._img_h = 0
        self._fmax_full = 0.0
        self._fmin = 0.0
        self._fmax = 0.0
        self._vmin = -80.0
        self._vmax = 0.0
        self._db_range = 80.0
        self._playhead = -1.0
        self._bg = QColor(10, 11, 14)
        self._play_col = QColor(245, 158, 11)
        self._cmap = _COLORMAP

    def set_spectrogram(self, S_db: np.ndarray, f: np.ndarray, t: np.ndarray,
                        vmin: float = None, vmax: float = None):
        S = np.asarray(S_db, dtype=np.float64)
        f = np.asarray(f, dtype=np.float64)
        t = np.asarray(t, dtype=np.float64)
        self._S_db = S
        self._f = f
        self._t = t
        self._fmax_full = float(f[-1]) if len(f) else 0.0

        if S.size:
            peak = float(np.percentile(S, 99.5))
            self._vmax = peak if vmax is None else float(vmax)
            self._vmin = (peak - self._db_range) if vmin is None else float(vmin)

        if self._fmax == 0.0:
            self._fmin = 0.0
            self._fmax = self._fmax_full
        else:
            self._fmax = min(self._fmax, self._fmax_full)
        self._rebuild_img()
        self.update()

    def set_colormap(self, name: str):

        self._cmap = build_colormap(name)
        self._rebuild_img()
        self.update()

    def set_freq_range(self, fmin: float, fmax: float):

        fmin = max(0.0, float(fmin))
        fmax = max(fmin + 1.0, float(fmax))
        if self._fmax_full > 0:
            fmax = min(fmax, self._fmax_full)
        self._fmin = fmin
        self._fmax = fmax
        self._rebuild_img()
        self.update()

    def _rebuild_img(self):
        self._img = None
        if self._S_db is None or self._f is None or self._S_db.size == 0:
            return
        mask = (self._f >= self._fmin) & (self._f <= self._fmax)
        if not mask.any():
            return
        S = self._S_db[mask, :]
        F, T = S.shape
        if F < 1 or T < 1:
            return

        dpr = self.devicePixelRatioF()
        left, top, right, bottom = 56, 10, 10, 24
        pw = max(2, round((self.width() - left - right) * dpr))
        ph = max(2, round((self.height() - top - bottom) * dpr))
        self._img_w = pw
        self._img_h = ph

        if F != ph or T != pw:
            S = zoom(S, (ph / F, pw / T), order=1, mode='nearest')
        denom = self._vmax - self._vmin
        if denom <= 0:
            denom = 1.0
        norm = (S - self._vmin) / denom
        norm = np.clip(norm, 0.0, 1.0)
        idx = (norm * 255.0).astype(np.uint8)
        rgb = self._cmap[idx]
        rgb = rgb[::-1, :, :]
        data = np.ascontiguousarray(rgb).tobytes()
        img = QImage(data, pw, ph, pw * 3, QImage.Format_RGB888)
        img.setDevicePixelRatio(dpr)
        self._img = img

    def clear(self):
        self._img = None
        self._S_db = None
        self._playhead = -1.0
        self.update()

    def set_playhead(self, sec: float):

        self._playhead = float(sec)
        self.update()

    def clear_playhead(self):
        self._playhead = -1.0
        self.update()

    def mousePressEvent(self, ev):

        if self._t is None or len(self._t) == 0:
            return
        left, right = 56, 10
        w = self.width() - left - right
        if w <= 0:
            return
        tmax = float(self._t[-1])
        frac = (ev.x() - left) / w
        frac = min(max(frac, 0.0), 1.0)
        self.clicked.emit(frac * tmax)

    @staticmethod
    def _freq_ticks(fmin: float, fmax: float):

        span = fmax - fmin
        if span <= 0:
            return []
        raw = span / 5.0
        mag = 10.0 ** np.floor(np.log10(raw))
        norm = raw / mag
        if norm < 1.5:
            step = mag
        elif norm < 3.5:
            step = 2.0 * mag
        elif norm < 7.5:
            step = 5.0 * mag
        else:
            step = 10.0 * mag
        ticks = []
        v = np.ceil(fmin / step) * step
        while v <= fmax + step * 1e-6:
            ticks.append(float(v))
            v += step
        return ticks

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.fillRect(self.rect(), self._bg)
        left, top, right, bottom = 56, 10, 10, 24
        plot_rect = QRectF(left, top, self.width() - left - right, self.height() - top - bottom)


        dpr = self.devicePixelRatioF()
        if (self._img is None
                or self._img_w != max(2, round(plot_rect.width() * dpr))
                or self._img_h != max(2, round(plot_rect.height() * dpr))):
            if self._S_db is not None:
                self._rebuild_img()

        if self._img is None:
            p.setPen(QColor(120, 120, 120))
            p.drawText(self.rect(), Qt.AlignCenter, "载入音频后显示频谱")
            p.end()
            return

        p.setRenderHint(QPainter.SmoothPixmapTransform, False)
        p.drawImage(plot_rect, self._img)


        p.setPen(QColor(170, 175, 185))
        font = QFont()
        font.setPixelSize(9)
        p.setFont(font)
        fmin, fmax = self._fmin, self._fmax
        if fmax > fmin:
            for fv in self._freq_ticks(fmin, fmax):
                y = top + plot_rect.height() * (1.0 - (fv - fmin) / (fmax - fmin))
                p.drawLine(int(left - 4), int(y), int(left), int(y))
                label = f"{fv / 1000:g}k" if fv >= 1000 else f"{fv:g}"
                p.drawText(QRectF(0, y - 7, left - 8, 14), Qt.AlignRight | Qt.AlignVCenter, label)
        p.drawText(QRectF(0, top + plot_rect.height() / 2 - 8, 30, 16),
                   Qt.AlignRight | Qt.AlignVCenter, "Hz")


        if len(self._t):
            tmax = float(self._t[-1])
            n_ticks = 5
            for k in range(n_ticks + 1):
                tv = tmax * k / n_ticks
                x = left + plot_rect.width() * k / n_ticks
                p.drawLine(int(x), int(bottom + top + plot_rect.height()),
                           int(x), int(bottom + top + plot_rect.height() + 4))
                label = f"{tv:.1f}s"
                p.drawText(QRectF(x - 22, bottom + top + plot_rect.height() + 4, 44, 14),
                           Qt.AlignHCenter | Qt.AlignTop, label)


        if 0.0 <= self._playhead and self._t is not None and len(self._t):
            tmax = float(self._t[-1])
            if tmax > 0:
                px = left + plot_rect.width() * (min(self._playhead, tmax) / tmax)
                p.setPen(QPen(self._play_col, 2))
                p.drawLine(int(px), int(top), int(px), int(top + plot_rect.height()))
        p.end()






class OscilloscopeWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(90)
        self._seg = None
        self._sr = 0
        self._bg = QColor(10, 12, 16)
        self._grid = QColor(34, 38, 48)
        self._line = QColor(80, 220, 200)
        self._mark = QColor(245, 158, 11)
        self._cache = None

    def set_segment(self, seg, sr):
        if seg is None or len(seg) == 0:
            self._seg = None
            self._sr = 0
        else:
            m = np.asarray(seg, dtype=np.float32)
            if m.ndim > 1:
                m = m.mean(axis=1)
            self._seg = m
            self._sr = int(sr)
        self._cache = None
        self.update()

    def clear(self):
        self._seg = None
        self._sr = 0
        self._cache = None
        self.update()

    def _render_cache(self):
        w = max(1, self.width())
        h = max(1, self.height())
        dpr = self.devicePixelRatioF()
        pm = QPixmap(int(w * dpr), int(h * dpr))
        pm.setDevicePixelRatio(dpr)
        pm.fill(self._bg)
        p = QPainter(pm)
        mid = h / 2.0

        p.setPen(QPen(self._grid, 1))
        p.drawLine(0, int(mid), w, int(mid))
        for gx in range(1, 5):
            x = int(gx * w / 5)
            p.drawLine(x, 0, x, h)
        if self._seg is not None and len(self._seg) > 1:
            mn, mx = _envelope(self._seg, w)
            n = len(mn)
            p.setPen(QPen(self._line, 1))
            amp = (h - 8) / 2.0
            for i in range(n):
                x = int(i * w / n)
                y0 = int(mid - mx[i] * amp)
                y1 = int(mid - mn[i] * amp)
                p.drawLine(x, y0, x, y1)

            p.setPen(QPen(self._mark, 2))
            cx = w // 2
            p.drawLine(cx, 0, cx, h)
        p.end()
        self._cache = pm

    def paintEvent(self, _ev):
        p = QPainter(self)
        if (self._cache is None
                or self._cache.width() != int(self.width() * self.devicePixelRatioF())
                or self._cache.height() != int(self.height() * self.devicePixelRatioF())):
            self._render_cache()
        p.drawPixmap(0, 0, self._cache)
        if self._seg is None:
            p.setPen(QColor(120, 120, 120))
            p.drawText(self.rect(), Qt.AlignCenter, "播放时显示实时波形")
        p.end()






def _fmt_freq(f: float) -> str:

    if f >= 1000.0:
        v = f / 1000.0
        return f"{int(round(v))}k" if abs(v - round(v)) < 0.05 else f"{v:g}k"
    if f >= 100.0:
        return f"{int(round(f))}"
    return f"{f:g}"


class SpectrumBarsWidget(QWidget):


    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(150)
        self._centers = []
        self._levels = np.zeros(0, dtype=np.float32)
        self._bg = QColor(10, 12, 16)
        self._grid = QColor(34, 38, 48)
        self._bar = QColor(34, 211, 238)
        self._bar_hi = QColor(245, 158, 11)
        self._txt = QColor(139, 147, 165)
        self._cache = None
        self._smooth = None

    def set_centers(self, centers):
        self._centers = list(centers)
        self._levels = np.zeros(len(self._centers), dtype=np.float32)
        self._smooth = None
        self._cache = None
        self.update()

    def set_levels(self, levels):
        if levels is None:
            target = np.zeros(len(self._centers), dtype=np.float32)
        else:
            target = np.asarray(levels, dtype=np.float32)
        if self._smooth is None or len(self._smooth) != len(target):
            self._smooth = target.copy()
        else:

            rising = target > self._smooth
            self._smooth = np.where(
                rising,
                self._smooth + (target - self._smooth) * 0.55,
                self._smooth + (target - self._smooth) * 0.18)
        self._levels = self._smooth
        self._cache = None
        self.update()

    def clear(self):
        self._levels = np.zeros(len(self._centers), dtype=np.float32)
        self._smooth = None
        self._cache = None
        self.update()

    def _render_cache(self):
        w = max(1, self.width())
        h = max(1, self.height())
        dpr = self.devicePixelRatioF()
        pm = QPixmap(int(w * dpr), int(h * dpr))
        pm.setDevicePixelRatio(dpr)
        pm.fill(self._bg)
        p = QPainter(pm)
        n = len(self._centers)
        label_h = 16
        plot_h = max(1, h - label_h - 6)

        if n == 0:
            p.setPen(QColor(120, 120, 120))
            p.drawText(QRectF(0, 0, w, h), Qt.AlignCenter, "播放时显示各频段强度")
            p.end()
            self._cache = pm
            return


        p.setPen(QPen(self._grid, 1))
        for k in range(1, 4):
            y = int(plot_h * k / 4)
            p.drawLine(0, y, w, y)


        slot = w / n
        bar_w = max(2, int(slot * 0.58))
        peak_i = int(np.argmax(self._levels)) if n else 0
        p.setPen(Qt.NoPen)
        for i in range(n):
            lvl = float(np.clip(self._levels[i], 0.0, 1.0))
            if lvl < 1e-4:
                continue
            x = int((i + 0.5) * slot)
            bh = max(1, int(lvl * plot_h))
            color = self._bar_hi if i == peak_i else self._bar
            p.setBrush(QColor(color))
            p.drawRect(x - bar_w // 2, plot_h - bh, bar_w, bh)


        p.setPen(QPen(self._txt, 1))
        for i, c in enumerate(self._centers):
            x = (i + 0.5) * slot
            p.drawText(QRectF(x - slot / 2, plot_h + 4, slot, label_h),
                       Qt.AlignHCenter | Qt.AlignTop, _fmt_freq(c))
        p.end()
        self._cache = pm

    def paintEvent(self, _ev):
        p = QPainter(self)
        if (self._cache is None
                or self._cache.width() != int(self.width() * self.devicePixelRatioF())
                or self._cache.height() != int(self.height() * self.devicePixelRatioF())):
            self._render_cache()
        p.drawPixmap(0, 0, self._cache)
        if len(self._centers) == 0:
            p.setPen(QColor(120, 120, 120))
            p.drawText(self.rect(), Qt.AlignCenter, "播放时显示各频段强度")
        p.end()






class ProfileWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(120)
        self._freqs = None
        self._psd_db = None
        self._bg = QColor(16, 18, 24)
        self._line = QColor(80, 170, 255)

    def set_profile(self, freqs: np.ndarray, psd_db: np.ndarray):
        self._freqs = np.asarray(freqs, dtype=np.float64)
        self._psd_db = np.asarray(psd_db, dtype=np.float64)
        self.update()

    def clear(self):
        self._freqs = None
        self._psd_db = None
        self.update()

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.fillRect(self.rect(), self._bg)
        if self._freqs is None or len(self._freqs) == 0:
            p.setPen(QColor(120, 120, 120))
            p.drawText(self.rect(), Qt.AlignCenter, "载入底噪文件后显示噪声频谱")
            p.end()
            return

        left, top, right, bottom = 44, 10, 12, 22
        plot_rect = QRectF(left, top, self.width() - left - right, self.height() - top - bottom)
        p.setPen(QPen(QColor(60, 62, 70), 1))
        p.drawRect(plot_rect)

        f = self._freqs
        v = self._psd_db
        fmax = float(f[-1]) if len(f) else 1.0
        fpos = np.clip(f, 1.0, fmax)

        x = left + plot_rect.width() * (np.log10(fpos) / np.log10(fmax))
        vmin = float(np.percentile(v, 2))
        vmax = float(np.percentile(v, 98))
        if vmax - vmin < 1e-6:
            vmax = vmin + 1.0
        y = top + plot_rect.height() * (1.0 - (v - vmin) / (vmax - vmin))

        path = QPainterPath()
        path.moveTo(x[0], y[0])
        for i in range(1, len(x)):
            path.lineTo(x[i], y[i])
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setPen(QPen(self._line, 2))
        p.drawPath(path)
        p.setRenderHint(QPainter.Antialiasing, False)


        p.setPen(QColor(170, 175, 185))
        font = QFont()
        font.setPixelSize(9)
        p.setFont(font)
        for fv in (10, 100, 1000, 10000):
            if fv > fmax:
                continue
            xx = left + plot_rect.width() * (np.log10(fv) / np.log10(fmax))
            p.drawLine(int(xx), int(top + plot_rect.height()),
                       int(xx), int(top + plot_rect.height() + 4))
            label = f"{fv / 1000:.0f}k" if fv >= 1000 else str(fv)
            p.drawText(QRectF(xx - 18, top + plot_rect.height() + 4, 36, 14),
                       Qt.AlignHCenter | Qt.AlignTop, label)
        p.drawText(QRectF(0, top + plot_rect.height() / 2 - 8, 30, 16),
                   Qt.AlignRight | Qt.AlignVCenter, "dB")
        p.end()


class LossCurveWidget(QWidget):


    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(150)
        self._epochs = []
        self._train = []
        self._val = []
        self._bg = QColor(16, 18, 24)
        self._grid = QColor(60, 62, 70)
        self._line = QColor(34, 211, 238)
        self._val_line = QColor(245, 158, 11)
        self._pulse = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(80)
        self._timer.timeout.connect(self._on_tick)

    def _on_tick(self):
        self._pulse = (self._pulse + 0.2) % (2.0 * math.pi)
        self.update()

    def clear(self):
        self._timer.stop()
        self._pulse = 0.0
        self._epochs = []
        self._train = []
        self._val = []
        self.update()

    def add_point(self, epoch: int, train_loss: float, val_loss=None):
        self._epochs.append(epoch)
        self._train.append(train_loss)
        self._val.append(val_loss)
        if not self._timer.isActive():
            self._timer.start()
        self.update()

    def stop_anim(self):

        self._timer.stop()
        self.update()

    def _has_val(self):
        return any(v is not None for v in self._val)

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.fillRect(self.rect(), self._bg)
        if not self._train:
            p.setPen(QColor(120, 120, 120))
            p.drawText(self.rect(), Qt.AlignCenter, "训练开始后显示损失曲线")
            p.end()
            return

        left, top, right, bottom = 44, 18, 12, 22
        w = self.width()
        h = self.height()
        plot_rect = QRectF(left, top, w - left - right, h - top - bottom)
        p.setPen(QPen(self._grid, 1))
        p.drawRect(plot_rect)

        epochs = np.asarray(self._epochs, dtype=np.float64)
        train = np.asarray(self._train, dtype=np.float64)
        emax = max(1, int(epochs[-1]))
        x = left + plot_rect.width() * (epochs / emax)
        base_y = top + plot_rect.height()


        allv = list(self._train)
        if self._has_val():
            allv += [v for v in self._val if v is not None]
        lmin = float(min(allv))
        lmax = float(max(allv))
        if lmax - lmin < 1e-9:
            lmax = lmin + 1.0

        def _y(v):
            return top + plot_rect.height() * (1.0 - (v - lmin) / (lmax - lmin))

        y_train = np.array([_y(v) for v in train])

        p.setRenderHint(QPainter.Antialiasing, True)


        grad = QLinearGradient(0, top, 0, base_y)
        grad.setColorAt(0.0, QColor(34, 211, 238, 70))
        grad.setColorAt(1.0, QColor(34, 211, 238, 0))
        fill = QPainterPath()
        fill.moveTo(x[0], y_train[0])
        for i in range(1, len(x)):
            fill.lineTo(x[i], y_train[i])
        fill.lineTo(x[-1], base_y)
        fill.lineTo(x[0], base_y)
        fill.closeSubpath()
        p.fillPath(fill, QBrush(grad))
        path = QPainterPath()
        path.moveTo(x[0], y_train[0])
        for i in range(1, len(x)):
            path.lineTo(x[i], y_train[i])
        p.setPen(QPen(self._line, 2))
        p.drawPath(path)


        if self._has_val():
            vx, vy = [], []
            for i, v in enumerate(self._val):
                if v is not None:
                    vx.append(x[i])
                    vy.append(_y(v))
            if len(vx) > 1:
                vpath = QPainterPath()
                vpath.moveTo(vx[0], vy[0])
                for i in range(1, len(vx)):
                    vpath.lineTo(vx[i], vy[i])
                p.setPen(QPen(self._val_line, 2))
                p.drawPath(vpath)


        pulse = 0.5 + 0.5 * math.sin(self._pulse)
        cx, cy = float(x[-1]), float(y_train[-1])
        halo = QColor(34, 211, 238, int(50 + 110 * pulse))
        p.setBrush(halo)
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(cx, cy), 5.0 + 3.0 * pulse, 5.0 + 3.0 * pulse)
        p.setBrush(self._line)
        p.drawEllipse(QPointF(cx, cy), 3.0, 3.0)

        p.setRenderHint(QPainter.Antialiasing, False)


        font = QFont()
        font.setPixelSize(9)
        p.setFont(font)
        p.setPen(self._line)
        p.drawText(QRectF(0, 0, 46, 16), Qt.AlignLeft | Qt.AlignVCenter, "train")
        if self._has_val():
            p.setPen(self._val_line)
            p.drawText(QRectF(46, 0, 40, 16), Qt.AlignLeft | Qt.AlignVCenter, "val")
        p.setPen(QColor(170, 175, 185))
        live = f"{self._train[-1]:.5f}"
        if self._has_val():
            live += f" / {self._val[-1]:.5f}"
        p.drawText(QRectF(left, 0, w - left - right, 16),
                   Qt.AlignRight | Qt.AlignVCenter, live)


        p.setPen(QColor(170, 175, 185))
        p.drawText(QRectF(0, top - 2, 40, 14), Qt.AlignLeft | Qt.AlignVCenter, f"{lmax:.4f}")
        p.drawText(QRectF(0, base_y - 8, 40, 16), Qt.AlignLeft | Qt.AlignVCenter, f"{lmin:.4f}")
        p.drawText(QRectF(left, base_y + 4, plot_rect.width(), 14),
                   Qt.AlignHCenter | Qt.AlignTop, f"epoch (0 ~ {emax})")
        p.end()
