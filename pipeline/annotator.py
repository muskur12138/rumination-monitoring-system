
from __future__ import annotations

import os
import re

from PyQt5.QtCore import Qt, QPointF, QRectF, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QBrush, QFont
from PyQt5.QtWidgets import (
    QDialog, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QListWidget, QListWidgetItem, QComboBox, QFileDialog, QMessageBox,
    QFrame, QSplitter, QSlider,
)


_PALETTE = [
    QColor(99, 102, 241),
    QColor(34, 211, 238),
    QColor(245, 158, 11),
    QColor(167, 139, 250),
    QColor(248, 113, 113),
    QColor(74, 222, 128),
    QColor(251, 191, 36),
    QColor(244, 114, 182),
]

_IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def _natural_key(name: str):

    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def parse_classes(text: str):

    return [n.strip() for n in text.replace("，", ",").split(",") if n.strip()]


class CanvasWidget(QWidget):


    boxChanged = pyqtSignal()
    selectionChanged = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(480, 360)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self._img = None
        self._zoom = 1.0
        self._offset = QPointF(0, 0)
        self._boxes = []
        self._default_cls = 0
        self._drag_start = None
        self._drag_cur = None
        self._dragging = False
        self._panning = False
        self._pan_start = None
        self._pan_offset_start = None
        self._space_down = False
        self._selected = -1
        self._bg = QColor(10, 11, 14)


    def set_image(self, img: QImage):
        self._img = img if img is not None and not img.isNull() else None
        self._boxes = []
        self._selected = -1
        self._fit()
        self.update()

    def set_boxes(self, boxes):
        self._boxes = boxes
        self._selected = -1
        self.update()

    def boxes(self):
        return self._boxes

    def set_default_cls(self, c: int):
        self._default_cls = c

    def selected_index(self) -> int:
        return self._selected

    def set_selected(self, i: int):
        self._selected = i
        self.selectionChanged.emit(i)
        self.update()

    def set_box_class(self, i: int, c: int):
        if 0 <= i < len(self._boxes):
            self._boxes[i][0] = c
            self.update()
            self.boxChanged.emit()

    def delete_selected(self):
        if 0 <= self._selected < len(self._boxes):
            del self._boxes[self._selected]
            self._selected = -1
            self.selectionChanged.emit(-1)
            self.update()
            self.boxChanged.emit()

    def clear_boxes(self):
        self._boxes = []
        self._selected = -1
        self.selectionChanged.emit(-1)
        self.update()
        self.boxChanged.emit()


    def _fit(self):
        if self._img is None:
            self._zoom = 1.0
            self._offset = QPointF(0, 0)
            return
        iw, ih = self._img.width(), self._img.height()
        self._zoom = min(self.width() / iw, self.height() / ih)
        self._offset = QPointF(
            (self.width() - iw * self._zoom) / 2.0,
            (self.height() - ih * self._zoom) / 2.0,
        )

    def reset_zoom(self):
        self._fit()
        self.update()

    def _img_rect(self) -> QRectF:
        iw = self._img.width()
        ih = self._img.height()
        return QRectF(self._offset.x(), self._offset.y(), iw * self._zoom, ih * self._zoom)

    def _w2n(self, pos: QPointF):

        iw, ih = self._img.width(), self._img.height()
        nx = (pos.x() - self._offset.x()) / (iw * self._zoom)
        ny = (pos.y() - self._offset.y()) / (ih * self._zoom)
        return nx, ny

    def _box_rect_widget(self, box):

        _, x, y, w, h = box
        iw, ih = self._img.width(), self._img.height()
        return QRectF(
            self._offset.x() + (x - w / 2) * iw * self._zoom,
            self._offset.y() + (y - h / 2) * ih * self._zoom,
            w * iw * self._zoom,
            h * ih * self._zoom,
        )

    def _box_at(self, pos: QPointF) -> int:

        for i in range(len(self._boxes) - 1, -1, -1):
            r = self._box_rect_widget(self._boxes[i])
            if r.adjusted(-4, -4, 4, 4).contains(pos):
                return i
        return -1


    def mousePressEvent(self, ev):
        if self._img is None:
            return
        if ev.button() == Qt.MiddleButton or (ev.button() == Qt.LeftButton and self._space_down):

            self._panning = True
            self._pan_start = ev.pos()
            self._pan_offset_start = QPointF(self._offset)
            self.setCursor(Qt.ClosedHandCursor)
            return
        if ev.button() == Qt.LeftButton:
            nx, ny = self._w2n(ev.pos())
            self._drag_start = (_clamp(nx), _clamp(ny))
            self._drag_cur = self._drag_start
            self._dragging = True

    def mouseMoveEvent(self, ev):
        if self._img is None:
            return
        if self._panning and self._pan_start is not None:
            delta = ev.pos() - self._pan_start
            self._offset = QPointF(self._pan_offset_start.x() + delta.x(),
                                   self._pan_offset_start.y() + delta.y())
            self.update()
            return
        if self._dragging:
            nx, ny = self._w2n(ev.pos())
            self._drag_cur = (_clamp(nx), _clamp(ny))
            self.update()

    def mouseReleaseEvent(self, ev):
        if self._panning:
            self._stop_pan()
            return
        if ev.button() != Qt.LeftButton or not self._dragging:
            return
        self._dragging = False
        x0, y0 = self._drag_start
        x1, y1 = self._drag_cur
        self._drag_start = self._drag_cur = None
        w, h = abs(x1 - x0), abs(y1 - y0)
        if w > 0.004 and h > 0.004:

            box = [self._default_cls, (x0 + x1) / 2.0, (y0 + y1) / 2.0, w, h]
            self._boxes.append(box)
            self._selected = len(self._boxes) - 1
            self.selectionChanged.emit(self._selected)
            self.boxChanged.emit()
        else:

            self._selected = self._box_at(ev.pos())
            self.selectionChanged.emit(self._selected)
        self.update()

    def _stop_pan(self):
        self._panning = False
        self._pan_start = None
        self._pan_offset_start = None
        self.unsetCursor()

    def wheelEvent(self, ev):
        if self._img is None:
            return
        old_zoom = self._zoom
        factor = 1.15 if ev.angleDelta().y() > 0 else 1 / 1.15
        new_zoom = max(0.05, min(20.0, old_zoom * factor))
        if new_zoom == old_zoom:
            return

        mx, my = ev.pos().x(), ev.pos().y()
        self._offset = QPointF(
            mx - (mx - self._offset.x()) * (new_zoom / old_zoom),
            my - (my - self._offset.y()) * (new_zoom / old_zoom),
        )
        self._zoom = new_zoom
        self.update()

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key_Space:
            self._space_down = True
            self.setCursor(Qt.OpenHandCursor)
            return
        if ev.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            self.delete_selected()
        elif ev.key() == Qt.Key_Escape:
            self._selected = -1
            self.selectionChanged.emit(-1)
            self.update()
        else:
            super().keyPressEvent(ev)

    def keyReleaseEvent(self, ev):
        if ev.key() == Qt.Key_Space:
            self._space_down = False
            if not self._panning:
                self.unsetCursor()
        else:
            super().keyReleaseEvent(ev)


    def paintEvent(self, _ev):
        p = QPainter(self)
        p.fillRect(self.rect(), self._bg)
        if self._img is None:
            p.setPen(QColor(139, 147, 165))
            p.drawText(self.rect(), Qt.AlignCenter, "请打开图片目录开始标注")
            p.end()
            return


        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        p.drawImage(self._img_rect(), self._img)


        for i, box in enumerate(self._boxes):
            r = self._box_rect_widget(box)
            col = _PALETTE[box[0] % len(_PALETTE)]
            selected = (i == self._selected)
            pen = QPen(col, 3 if selected else 2)
            if selected:
                pen.setStyle(Qt.SolidLine)
            else:
                pen.setStyle(Qt.SolidLine)
            p.setPen(pen)
            p.setBrush(QBrush(QColor(col.red(), col.green(), col.blue(), 32)))
            p.drawRect(r)


        if self._dragging and self._drag_start and self._drag_cur:
            x0, y0 = self._drag_start
            x1, y1 = self._drag_cur
            iw, ih = self._img.width(), self._img.height()
            r = QRectF(
                self._offset.x() + min(x0, x1) * iw * self._zoom,
                self._offset.y() + min(y0, y1) * ih * self._zoom,
                abs(x1 - x0) * iw * self._zoom,
                abs(y1 - y0) * ih * self._zoom,
            )
            p.setPen(QPen(QColor(255, 255, 255), 1, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawRect(r)

        p.end()

    def resizeEvent(self, _ev):

        if self._img is not None and self._zoom < 0.05:
            self._fit()
        super().resizeEvent(_ev)


class AnnotatorWindow(QDialog):


    def __init__(self, images_dir: str, classes, parent=None, labels_dir=None):
        super().__init__(parent)
        self.setWindowTitle("内嵌标注器 — YOLO 标签")
        self.resize(1080, 700)
        self._classes = list(classes)
        self._images_dir = ""
        self._labels_dir = labels_dir
        self._images = []
        self._index = -1
        self._audio_map = {}

        self._build_ui()
        if images_dir and os.path.isdir(images_dir):
            self.open_dir(images_dir)


    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        self.canvas = CanvasWidget()
        self.canvas.setToolTip("左键拖拽画框 · 滚轮缩放 · 按住空格+左键 或 中键拖拽 = 平移图片")
        self.canvas.boxChanged.connect(self._refresh_list)
        self.canvas.selectionChanged.connect(self._on_selection_changed)


        bar = QHBoxLayout()
        self.btn_open = QPushButton("📂 打开目录")
        self.btn_open.clicked.connect(self._choose_dir)
        self.btn_prev = QPushButton("◀ 上一张")
        self.btn_prev.clicked.connect(lambda: self._goto(self._index - 1))
        self.lbl_pos = QLabel("0 / 0")
        self.lbl_pos.setObjectName("value")
        self.lbl_progress = QLabel("已标注 0 / 0")
        self.lbl_progress.setObjectName("value")
        self.btn_next = QPushButton("下一张 ▶")
        self.btn_next.clicked.connect(lambda: self._goto(self._index + 1))
        self.btn_next_unlabeled = QPushButton("⏭ 下一张未标注")
        self.btn_next_unlabeled.clicked.connect(self._goto_unannotated)

        self.btn_play = QPushButton("🔊 播放")
        self.btn_play.setObjectName("cyan")
        self.btn_play.setToolTip("播放当前图片对应的音频片段（判断是否有咀嚼）")
        self.btn_play.clicked.connect(self._play_current)

        self.cmb_cls = QComboBox()
        self.cmb_cls.addItems(self._classes or ["object"])
        self.cmb_cls.currentIndexChanged.connect(self._on_cls_changed)
        self.cmb_cls.setMinimumWidth(150)

        self.btn_del = QPushButton("🗑 删除选中")
        self.btn_del.setObjectName("danger")
        self.btn_del.clicked.connect(self._on_delete)
        self.btn_clear = QPushButton("🧹 清空")
        self.btn_clear.clicked.connect(self._on_clear)
        self.btn_zoom = QPushButton("🔍 适应")
        self.btn_zoom.clicked.connect(self.canvas.reset_zoom)
        self.btn_save = QPushButton("💾 保存")
        self.btn_save.setObjectName("primary")
        self.btn_save.clicked.connect(self._save_current)

        bar.addWidget(self.btn_open)
        bar.addWidget(self.btn_prev)
        bar.addWidget(self.lbl_pos)
        bar.addWidget(self.lbl_progress)
        bar.addWidget(self.btn_next)
        bar.addWidget(self.btn_next_unlabeled)
        bar.addWidget(self.btn_play)
        bar.addWidget(self.cmb_cls)
        bar.addWidget(self.btn_del)
        bar.addWidget(self.btn_clear)
        bar.addWidget(self.btn_zoom)
        bar.addWidget(self.btn_save)
        root.addLayout(bar)


        play_bar = QHBoxLayout()
        play_bar.addWidget(QLabel("增益"))
        self.s_gain = QSlider(Qt.Horizontal)
        self.s_gain.setRange(0, 30)
        self.s_gain.setValue(15)
        self.s_gain.setFixedWidth(140)
        self.s_gain.setToolTip("播放时放大音量（0~30dB），听不清咀嚼时调大")
        self.s_gain.valueChanged.connect(self._on_gain_changed)
        play_bar.addWidget(self.s_gain)
        self.lbl_gain = QLabel("×5.6")
        self.lbl_gain.setObjectName("value")
        play_bar.addWidget(self.lbl_gain)
        self.btn_stop_play = QPushButton("⏹ 停止")
        self.btn_stop_play.setObjectName("danger")
        self.btn_stop_play.clicked.connect(self._stop_play)
        play_bar.addWidget(self.btn_stop_play)
        play_bar.addStretch(1)
        root.addLayout(play_bar)


        split = QSplitter(Qt.Horizontal)

        panel = QFrame()
        pv = QVBoxLayout(panel)
        pv.setContentsMargins(4, 4, 4, 4)
        lbl = QLabel("标注框")
        lbl.setObjectName("hint")
        pv.addWidget(lbl)
        self.lst = QListWidget()
        self.lst.currentRowChanged.connect(self._on_list_selected)
        pv.addWidget(self.lst)
        panel.setMinimumWidth(230)

        split.addWidget(self.canvas)
        split.addWidget(panel)
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 1)
        root.addWidget(split, 1)


        self.lbl_status = QLabel("就绪")
        self.lbl_status.setObjectName("hint")
        root.addWidget(self.lbl_status)


        self._on_selection_changed(-1)


    def _choose_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择图片目录", self._images_dir or "")
        if d:
            self.open_dir(d)

    def open_dir(self, d: str):
        self._images_dir = d
        files = sorted(
            (os.path.join(d, f) for f in os.listdir(d)
             if f.lower().endswith(_IMG_EXTS)),
            key=lambda p: _natural_key(os.path.basename(p)),
        )
        self._images = files

        self._audio_map = {}
        map_path = os.path.join(d, "_audio_map.json")
        if os.path.exists(map_path):
            try:
                import json
                with open(map_path, "r", encoding="utf-8") as f:
                    self._audio_map = json.load(f)
            except Exception:
                self._audio_map = {}
        if not files:
            QMessageBox.warning(self, "提示", f"目录下没有找到图片文件：\n{d}")
            self._index = -1
            self.lbl_pos.setText("0 / 0")
            self._update_progress()
            return

        self._index = self._first_unannotated()
        self._load_current()
        self._update_progress()

    def _goto(self, i: int):
        if not self._images:
            return
        self._save_current()
        self._index = max(0, min(i, len(self._images) - 1))
        self._load_current()

    def _is_annotated(self, img_path: str) -> bool:
        return os.path.exists(self._label_path(img_path))

    def _first_unannotated(self) -> int:
        for i, p in enumerate(self._images):
            if not self._is_annotated(p):
                return i
        return 0

    def _goto_unannotated(self):
        if not self._images:
            return
        self._save_current()
        n = len(self._images)
        for step in range(1, n + 1):
            j = (self._index + step) % n
            if not self._is_annotated(self._images[j]):
                self._index = j
                self._load_current()
                return
        QMessageBox.information(self, "提示", "所有图片均已标注 ✓")

    def _update_progress(self):
        if not self._images:
            self.lbl_progress.setText("已标注 0 / 0")
            return
        done = sum(1 for p in self._images if self._is_annotated(p))
        self.lbl_progress.setText(f"已标注 {done} / {len(self._images)}")

    def _play_current(self):

        if not (0 <= self._index < len(self._images)):
            return
        fname = os.path.basename(self._images[self._index])
        info = self._audio_map.get(fname)
        if not info:
            QMessageBox.information(self, "提示", "找不到该图对应的音频（旧图片或手动复制的图片无此映射）")
            return
        audio_path = info.get("audio", "")
        offset = float(info.get("offset", 0))
        duration = float(info.get("duration", 10))
        if not audio_path or not os.path.exists(audio_path):
            QMessageBox.warning(self, "提示", f"源音频不存在：\n{audio_path}")
            return
        try:
            import numpy as np
            import sounddevice as sd
            import audio_io
            x, sr = audio_io.load_audio(audio_path)
            x = np.asarray(x, dtype=np.float32)
            if x.ndim > 1:
                x = x.mean(axis=1)
            a = int(offset * sr)
            b = int((offset + duration) * sr)
            seg = x[a:b]
            if seg.size == 0:
                QMessageBox.warning(self, "提示", "音频片段为空")
                return
            gain = 10 ** (self.s_gain.value() / 20.0)
            seg = np.clip(seg * gain, -1.0, 1.0)
            sd.stop()
            sd.play(np.ascontiguousarray(seg), sr)
            self.lbl_status.setText(
                f"🔊 播放中：{os.path.basename(audio_path)} [{offset:.0f}s - {offset + duration:.0f}s] ×{gain:.1f}")
        except Exception as e:
            QMessageBox.warning(self, "播放失败", f"无法播放：\n{e}")

    def _on_gain_changed(self, v):
        gain = 10 ** (v / 20.0)
        self.lbl_gain.setText(f"×{gain:.1f}")

    def _stop_play(self):
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:
            pass

    def _load_current(self):
        if not (0 <= self._index < len(self._images)):
            return
        path = self._images[self._index]
        img = QImage(path)
        if img.isNull():
            QMessageBox.warning(self, "提示", f"无法读取图片：\n{path}")
            return
        self.canvas.set_image(img)
        self.canvas.set_boxes(self._load_labels(path))
        self._refresh_list()
        self._on_selection_changed(-1)
        self.lbl_pos.setText(f"{self._index + 1} / {len(self._images)}")
        self.lbl_status.setText(os.path.basename(path))


    def _label_dir(self) -> str:

        if self._labels_dir:
            return self._labels_dir
        return os.path.join(os.path.dirname(os.path.abspath(self._images_dir)), "labels")

    def _label_path(self, img_path: str) -> str:
        base = os.path.splitext(os.path.basename(img_path))[0]
        return os.path.join(self._label_dir(), base + ".txt")

    def _load_labels(self, img_path: str):
        lp = self._label_path(img_path)
        boxes = []
        if os.path.exists(lp):
            try:
                with open(lp, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.split()
                        if len(parts) < 5:
                            continue
                        try:
                            cls = int(float(parts[0]))
                            vals = [float(v) for v in parts[1:5]]
                            boxes.append([cls, *vals])
                        except ValueError:
                            continue
            except OSError:
                pass
        return boxes

    def _save_current(self):
        if not (0 <= self._index < len(self._images)):
            return
        path = self._images[self._index]
        ld = self._label_dir()
        try:
            os.makedirs(ld, exist_ok=True)
        except OSError as e:
            QMessageBox.critical(self, "保存失败", f"无法创建标签目录：\n{e}")
            return
        lp = self._label_path(path)
        lines = []
        for box in self.canvas.boxes():
            cls, x, y, w, h = box
            lines.append(f"{int(cls)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
        try:
            with open(lp, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
        except OSError as e:
            QMessageBox.critical(self, "保存失败", f"写入标签失败：\n{e}")
            return
        self.lbl_status.setText(f"已保存 {len(lines)} 个框 → {os.path.basename(lp)}")
        self._refresh_list()
        self._update_progress()


    def _refresh_list(self):
        self.lst.blockSignals(True)
        self.lst.clear()
        for box in self.canvas.boxes():
            cls = int(box[0])
            name = self._classes[cls] if 0 <= cls < len(self._classes) else f"class{cls}"
            _, x, y, w, h = box
            self.lst.addItem(QListWidgetItem(f"{name}  ({x:.2f},{y:.2f} {w:.2f}x{h:.2f})"))
        if 0 <= self.canvas.selected_index() < self.lst.count():
            self.lst.setCurrentRow(self.canvas.selected_index())
        self.lst.blockSignals(False)
        self.lbl_status.setText(
            f"{os.path.basename(self._images[self._index]) if 0 <= self._index < len(self._images) else ''} — {len(self.canvas.boxes())} 个框")

    def _on_cls_changed(self, idx: int):
        if idx < 0:
            return
        self.canvas.set_default_cls(idx)
        sel = self.canvas.selected_index()
        if sel >= 0:
            self.canvas.set_box_class(sel, idx)

    def _on_selection_changed(self, i: int):
        boxes = self.canvas.boxes()
        if 0 <= i < len(boxes):
            cls = int(boxes[i][0])
            if cls < self.cmb_cls.count():
                self.cmb_cls.blockSignals(True)
                self.cmb_cls.setCurrentIndex(cls)
                self.cmb_cls.blockSignals(False)
        if 0 <= i < self.lst.count():
            self.lst.blockSignals(True)
            self.lst.setCurrentRow(i)
            self.lst.blockSignals(False)

    def _on_list_selected(self, row: int):
        if row >= 0:
            self.canvas.set_selected(row)

    def _on_delete(self):
        self.canvas.delete_selected()

    def _on_clear(self):
        if QMessageBox.question(self, "确认", "清空当前图片的所有标注框？") == QMessageBox.Yes:
            self.canvas.clear_boxes()

    def closeEvent(self, ev):

        self._save_current()
        super().closeEvent(ev)
