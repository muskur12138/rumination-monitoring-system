
from __future__ import annotations

import os
import re
import numpy as np

from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QFormLayout,
    QPushButton, QLabel, QCheckBox, QSlider, QSpinBox, QDoubleSpinBox,
    QFileDialog, QGroupBox, QSplitter, QScrollArea, QMessageBox, QStatusBar,
    QFrame, QLineEdit, QComboBox, QTabWidget, QTextEdit, QProgressBar,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView, QListWidget,
    QDialog, QDialogButtonBox, QStackedWidget, QInputDialog, QDockWidget,
)

import sounddevice as sd

import audio_io
import dsp
import denoise_core
from dsp import DEFAULT_PARAMS
from rules import EventRule
from viz import WaveformWidget, SpectrogramWidget, ProfileWidget, SpectrumBarsWidget, LossCurveWidget
import workers
import annotator



EQ_BANDS = [31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
EQ_BAND_LABELS = ["31", "63", "125", "250", "500", "1k", "2k", "4k", "8k", "16k"]






class ParamSlider(QWidget):
    valueChanged = pyqtSignal(float)

    def __init__(self, title, vmin, vmax, default, log=False, fmt="{:.0f}", unit="",
                 steps=500, parent=None):
        super().__init__(parent)
        self.setObjectName("paramSlider")
        self.vmin = float(vmin)
        self.vmax = float(vmax)
        self.log = log
        self.fmt = fmt
        self.unit = unit
        self._updating = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setSpacing(2)
        row = QHBoxLayout()
        t = QLabel(title)
        self.val = QLabel("")
        self.val.setObjectName("value")
        row.addWidget(t)
        row.addStretch(1)
        row.addWidget(self.val)
        lay.addLayout(row)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, steps)
        lay.addWidget(self.slider)
        self.slider.valueChanged.connect(self._on_slider)
        self.set_value(default)

    def _to_norm(self, v):
        if self.log:
            return (np.log10(v) - np.log10(self.vmin)) / (np.log10(self.vmax) - np.log10(self.vmin))
        return (v - self.vmin) / (self.vmax - self.vmin)

    def _from_norm(self, t):
        t = min(max(t, 0.0), 1.0)
        if self.log:
            return 10.0 ** (np.log10(self.vmin) + (np.log10(self.vmax) - np.log10(self.vmin)) * t)
        return self.vmin + (self.vmax - self.vmin) * t

    def set_value(self, v):
        self._updating = True
        self.slider.setValue(int(round(self._to_norm(v) * self.slider.maximum())))
        self._updating = False
        self._show(v)

    def value(self):
        return self._from_norm(self.slider.value() / self.slider.maximum())

    def set_enabled(self, on):
        self.slider.setEnabled(on)

    def _on_slider(self, _):
        v = self.value()
        self._show(v)
        if not self._updating:
            self.valueChanged.emit(v)

    def _show(self, v):
        self.val.setText(self.fmt.format(v) + self.unit)






class CollectAudioDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("📦 收集音频到目录（复制 + 排序重命名）")
        self.setMinimumWidth(540)
        lay = QVBoxLayout(self)

        row_out = QHBoxLayout()
        row_out.addWidget(QLabel("输出目录 A"))
        self.txt_out = QLineEdit()
        self.txt_out.setPlaceholderText("复制+重命名后的音频放这里（可新建空文件夹）")
        btn_out = QPushButton("浏览")
        btn_out.clicked.connect(self._pick_out)
        row_out.addWidget(self.txt_out, 1)
        row_out.addWidget(btn_out)
        lay.addLayout(row_out)

        lay.addWidget(QLabel("输入文件夹（可多个，递归搜索音频）"))
        self.lst = QListWidget()
        self.lst.setMinimumHeight(130)
        lay.addWidget(self.lst)

        row_in = QHBoxLayout()
        btn_add = QPushButton("＋ 添加文件夹")
        btn_add.clicked.connect(self._add_dir)
        btn_del = QPushButton("－ 移除选中")
        btn_del.clicked.connect(self._del_dir)
        row_in.addWidget(btn_add)
        row_in.addWidget(btn_del)
        row_in.addStretch(1)
        lay.addLayout(row_in)

        tip = QLabel("只复制不移动原文件；按文件名自然排序后重命名为 0001、0002…（解决重名问题）")
        tip.setObjectName("hint")
        tip.setWordWrap(True)
        lay.addWidget(tip)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

    def _pick_out(self):
        d = QFileDialog.getExistingDirectory(self, "选择输出目录 A")
        if d:
            self.txt_out.setText(d)

    def _add_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择要收集的文件夹")
        if d:
            self.lst.addItem(d)

    def _del_dir(self):
        if self.lst.currentRow() >= 0:
            self.lst.takeItem(self.lst.currentRow())

    def result(self):
        out = self.txt_out.text().strip()
        dirs = [self.lst.item(i).text() for i in range(self.lst.count())]
        return out, dirs






class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("音频事件判定流水线系统 · 基于 YOLO")
        self.resize(1400, 900)
        self.setMinimumSize(1000, 700)


        self.audio = None
        self.sr = 0
        self.params = dict(DEFAULT_PARAMS)
        self.params["eq_centers"] = EQ_BANDS
        self.params["eq_gains"] = [0] * len(EQ_BANDS)
        self.profile = None
        self.model = None
        self.neural_model = None

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self._auto_preview)

        self._eq_refresh_timer = QTimer(self)
        self._eq_refresh_timer.setSingleShot(True)
        self._eq_refresh_timer.timeout.connect(self._refresh_eq_visual)

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(30)
        self._play_timer.timeout.connect(self._on_play_tick)
        self._play_elapsed = 0.0
        self._play_duration = 0.0
        self._play_start_sec = 0.0
        self._spectro_worker = None
        self._noise_worker = None
        self.noise_seconds = 0.0
        self._train_audio_files = []
        self._pipe_audio_files = []


        self._neural_noise_files = []
        self._neural_worker = None
        self._neural_eval_worker = None
        self._neural_batch_worker = None


        self.cmp_audio = None
        self.cmp_sr = 0
        self.cmp_out = None
        self._cmp_worker = None
        self._cmp_play_timer = QTimer(self)
        self._cmp_play_timer.setInterval(30)
        self._cmp_play_timer.timeout.connect(self._on_cmp_play_tick)
        self._cmp_play_elapsed = 0.0
        self._cmp_play_duration = 0.0
        self._cmp_playing_after = False

        self._build_ui()
        self._connect()
        self.statusBar().showMessage("就绪 · 请先载入音频或设置流水线")


    def _build_ui(self):
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        self.tab_pipe = QWidget()
        self.tab_train = QWidget()
        self.tab_audio = QWidget()
        self.tabs.addTab(self.tab_pipe, "🚀 流水线")
        self.tabs.addTab(self.tab_train, "🛠️ YOLO 训练")
        self.tabs.addTab(self.tab_audio, "🎵 音频处理")

        self._setup_pipeline_tab()
        self._setup_train_tab()
        self._setup_audio_tab()


        self.logger = QTextEdit()
        self.logger.setReadOnly(True)
        self.logger.setMinimumWidth(320)

        root.addWidget(self.tabs)
        self.setCentralWidget(central)

        self.log_dock = QDockWidget("运行日志", self)
        self.log_dock.setObjectName("logDock")
        self.log_dock.setWidget(self.logger)
        self.addDockWidget(Qt.RightDockWidgetArea, self.log_dock)


    def _setup_pipeline_tab(self):
        lay = QVBoxLayout(self.tab_pipe)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        grp = QGroupBox("流水线设置")
        form = QGridLayout(grp)
        form.setVerticalSpacing(8)


        form.addWidget(QLabel("原始音频（可多选）"), 0, 0)
        h_audio = QHBoxLayout()
        btn_pf = QPushButton("＋ 添加音频文件")
        btn_pf.clicked.connect(self._add_pipe_files)
        btn_pd = QPushButton("＋ 添加文件夹")
        btn_pd.clicked.connect(self._add_pipe_dir)
        btn_pc = QPushButton("－ 清空")
        btn_pc.clicked.connect(self._clear_pipe_files)
        h_audio.addWidget(btn_pf)
        h_audio.addWidget(btn_pd)
        h_audio.addWidget(btn_pc)
        h_audio.addStretch(1)
        form.addLayout(h_audio, 0, 1)
        self.lst_pipe_audio = QListWidget()
        self.lst_pipe_audio.setMaximumHeight(64)
        form.addWidget(self.lst_pipe_audio, 1, 0, 1, 2)

        self.txt_noise = self._file_row(form, 2, "降噪模型", "降噪模型 (*.pkl)")
        self.txt_yolo = self._file_row(form, 3, "YOLO 模型", "YOLO 模型 (*.pt)")
        self.txt_out = self._dir_row(form, 4, "结果目录")


        form.addWidget(QLabel("⏱️ 切割间隔"), 5, 0)
        h_dur = QHBoxLayout()
        self.cb_dur = QComboBox()
        self.cb_dur.addItems(["10 秒", "30 秒", "1 分钟", "5 分钟", "10 分钟"])
        self.cb_dur.setCurrentIndex(0)
        h_dur.addWidget(self.cb_dur)
        h_dur.addStretch(1)
        form.addLayout(h_dur, 5, 1)
        self.lbl_dur_warn = QLabel("⚠ 切割间隔越长，1 秒的咀嚼目标在图里越小（1 分钟≈10px，接近 YOLO 检测下限）。建议 ≤30 秒，且与训练时转图间隔一致。")
        self.lbl_dur_warn.setObjectName("warn")
        self.lbl_dur_warn.setWordWrap(True)
        form.addWidget(self.lbl_dur_warn, 8, 0, 1, 2)


        form.addWidget(QLabel("🔗 窗口重叠"), 6, 0)
        h_ov = QHBoxLayout()
        self.cb_overlap = QComboBox()
        self.cb_overlap.addItems(["0 秒", "1 秒", "2 秒", "3 秒"])
        self.cb_overlap.setCurrentIndex(2)
        self.cb_overlap.setToolTip("相邻切图窗口重叠的秒数；被边界切开的咀嚼波峰会在重叠窗口里完整出现，避免漏检（重复检出会自动合并，不重复计数）")
        h_ov.addWidget(self.cb_overlap)
        h_ov.addStretch(1)
        form.addLayout(h_ov, 6, 1)


        form.addWidget(QLabel("🎯 置信度阈值"), 7, 0)
        self.sp_conf = QDoubleSpinBox()
        self.sp_conf.setRange(0.1, 0.95)
        self.sp_conf.setSingleStep(0.05)
        self.sp_conf.setValue(0.25)
        self.sp_conf.setToolTip("越高越严格（筛掉更多误检框）；误把空白框成咀嚼时调高")
        h_conf = QHBoxLayout()
        h_conf.addWidget(self.sp_conf)
        h_conf.addStretch(1)
        form.addLayout(h_conf, 7, 1)

        lay.addWidget(grp)


        grp_rule = QGroupBox("自定义事件规则（例如：咀嚼间隔 > 3 秒 → 记为一次[吞咽]）")
        vr = QVBoxLayout(grp_rule)
        self.tbl_rules = QTableWidget(0, 3)
        self.tbl_rules.setHorizontalHeaderLabels(["源类别", "间隔阈值(秒)", "事件名"])
        self.tbl_rules.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_rules.verticalHeader().setVisible(False)
        self.tbl_rules.setSelectionBehavior(QAbstractItemView.SelectRows)
        vr.addWidget(self.tbl_rules)

        h_rule = QHBoxLayout()
        btn_add = QPushButton("＋ 添加规则")
        btn_add.clicked.connect(self._add_rule_row)
        btn_del = QPushButton("－ 删除选中")
        btn_del.clicked.connect(self._del_rule_row)
        hint = QLabel("源类别须与训练时定义的类别名一致")
        hint.setObjectName("hint")
        h_rule.addWidget(btn_add)
        h_rule.addWidget(btn_del)
        h_rule.addStretch(1)
        h_rule.addWidget(hint)
        vr.addLayout(h_rule)

        self._add_rule_row("咀嚼", "3", "吞咽")
        lay.addWidget(grp_rule)


        self.btn_run = QPushButton("▶ 启动全自动流水线")
        self.btn_run.setObjectName("primary")
        self.btn_run.clicked.connect(self._run_pipeline)
        self.pbar = QProgressBar()
        self.pbar.setValue(0)
        lay.addWidget(self.btn_run)
        lay.addWidget(self.pbar)
        lay.addStretch(1)


    def _setup_train_tab(self):
        outer = QVBoxLayout(self.tab_train)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)


        grp_anno = QGroupBox("① 声转图（音频 → 梅尔图）")
        va = QVBoxLayout(grp_anno)

        h_src = QHBoxLayout()
        btn_add_files = QPushButton("＋ 添加音频文件")
        btn_add_files.clicked.connect(self._add_audio_files)
        btn_add_dir = QPushButton("＋ 添加文件夹")
        btn_add_dir.clicked.connect(self._add_audio_dir)
        btn_collect = QPushButton("📦 收集到目录")
        btn_collect.setToolTip("从多个文件夹复制音频到目录并重命名（解决重名）")
        btn_collect.clicked.connect(lambda: self._collect_audio('train'))
        btn_clr_src = QPushButton("－ 清空")
        btn_clr_src.clicked.connect(self._clear_audio_src)
        h_src.addWidget(btn_add_files)
        h_src.addWidget(btn_add_dir)
        h_src.addWidget(btn_collect)
        h_src.addWidget(btn_clr_src)
        h_src.addStretch(1)
        self.lbl_src_count = QLabel("已添加 0 个音频文件")
        self.lbl_src_count.setObjectName("hint")
        h_src.addWidget(self.lbl_src_count)
        va.addLayout(h_src)
        self.lst_audio_src = QListWidget()
        self.lst_audio_src.setMaximumHeight(70)
        va.addWidget(self.lst_audio_src)

        row_dur = QHBoxLayout()
        row_dur.addWidget(QLabel("每张图时长"))
        self.cb_train_dur = QComboBox()
        self.cb_train_dur.addItems(["10 秒", "30 秒", "1 分钟"])
        self.cb_train_dur.setCurrentIndex(0)
        self.cb_train_dur.setToolTip("每张梅尔图覆盖多少秒音频；须与「流水线」页的「切割间隔」保持一致。间隔越长咀嚼目标越小，建议 10 秒（1 分钟时咀嚼仅约 10px，难检测）")
        row_dur.addWidget(self.cb_train_dur)
        row_dur.addStretch(1)
        va.addLayout(row_dur)

        row_a = QHBoxLayout()
        row_a.addWidget(QLabel("工作目录 A"))
        self.txt_work_dir = QLineEdit()
        self.txt_work_dir.setPlaceholderText("转图时自动创建 images/ 与 labels/；续标时选此目录")
        btn_pick_a = QPushButton("浏览")
        btn_pick_a.clicked.connect(lambda: self._pick_dir(self.txt_work_dir))
        row_a.addWidget(self.txt_work_dir, 1)
        row_a.addWidget(btn_pick_a)
        va.addLayout(row_a)

        self.btn_mel = QPushButton("🎨 声转图（音频 → 梅尔图）")
        self.btn_mel.setObjectName("primary")
        self.btn_mel.clicked.connect(self._gen_training_images)
        va.addWidget(self.btn_mel)

        hint = QLabel("流程：① 添加音频（文件/文件夹/收集）→ ② 选每张图时长与工作目录 → ③ 点「声转图」自动建 images/labels 并打开标注器")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        va.addWidget(hint)
        lay.addWidget(grp_anno)


        grp_label = QGroupBox("② 标注")
        vl = QVBoxLayout(grp_label)
        self.btn_label = QPushButton("🏷️ 开始标注（续标）")
        self.btn_label.setObjectName("violet")
        self.btn_label.clicked.connect(self._open_annotator)
        vl.addWidget(self.btn_label)

        pa_hint = QLabel("自动预标注：用已训练模型先框一遍，你只改错 / 补漏")
        pa_hint.setObjectName("hint")
        pa_hint.setWordWrap(True)
        vl.addWidget(pa_hint)
        h_pa = QHBoxLayout()
        h_pa.addWidget(QLabel("模型"))
        self.txt_pa_model = QLineEdit()
        self.txt_pa_model.setPlaceholderText("选择 best.pt")
        self.txt_pa_model.setText(self._latest_best_pt())
        btn_pick_pa = QPushButton("浏览")
        btn_pick_pa.clicked.connect(lambda: self._pick_file(self.txt_pa_model, "YOLO 模型 (*.pt)"))
        h_pa.addWidget(self.txt_pa_model, 1)
        h_pa.addWidget(btn_pick_pa)
        vl.addLayout(h_pa)
        h_pa2 = QHBoxLayout()
        h_pa2.addWidget(QLabel("置信度"))
        self.sp_pa_conf = QDoubleSpinBox()
        self.sp_pa_conf.setRange(0.05, 0.95)
        self.sp_pa_conf.setSingleStep(0.05)
        self.sp_pa_conf.setValue(0.2)
        self.sp_pa_conf.setToolTip("宁低勿高：多框出来可以删，漏了要补")
        h_pa2.addWidget(self.sp_pa_conf)
        self.btn_pa = QPushButton("🧠 自动预标注")
        self.btn_pa.setObjectName("amber")
        self.btn_pa.clicked.connect(self._preannotate)
        h_pa2.addWidget(self.btn_pa)
        h_pa2.addStretch(1)
        vl.addLayout(h_pa2)
        lay.addWidget(grp_label)


        grp_d = QGroupBox("③ 数据集划分与类别")
        fd = QGridLayout(grp_d)
        self.txt_train_dir = self._dir_row(fd, 0, "训练集 (images)")
        self.txt_val_dir = self._dir_row(fd, 1, "验证集 (images)")
        fd.addWidget(QLabel("类别名 (逗号分隔)"), 2, 0)
        self.txt_cls = QLineEdit("咀嚼")
        fd.addWidget(self.txt_cls, 2, 1)
        fd.addWidget(QLabel("验证集比例"), 3, 0)
        self.cb_val_ratio = QComboBox()
        self.cb_val_ratio.addItems(["10%", "15%", "20%", "25%", "30%"])
        self.cb_val_ratio.setCurrentIndex(2)
        self.btn_split = QPushButton("✂️ 划分数据集（训练/验证）")
        self.btn_split.setObjectName("amber")
        self.btn_split.setToolTip("按等距抽样划分：每隔 N 张抽 1 张进验证集，均匀覆盖不同特色的音频")
        self.btn_split.clicked.connect(self._split_dataset)
        h_split = QHBoxLayout()
        h_split.addWidget(self.cb_val_ratio)
        h_split.addWidget(self.btn_split)
        h_split.addStretch(1)
        fd.addLayout(h_split, 3, 1)
        lay.addWidget(grp_d)


        grp_p = QGroupBox("④ 训练参数")
        fp = QGridLayout(grp_p)
        fp.addWidget(QLabel("基础模型"), 0, 0)
        self.txt_base = QLineEdit("yolo11s.pt")
        fp.addWidget(self.txt_base, 0, 1)
        fp.addWidget(QLabel("Epochs"), 1, 0)
        self.sp_ep = QSpinBox(); self.sp_ep.setRange(1, 5000); self.sp_ep.setValue(100)
        fp.addWidget(self.sp_ep, 1, 1)
        fp.addWidget(QLabel("Batch"), 2, 0)
        self.sp_ba = QSpinBox(); self.sp_ba.setRange(1, 128); self.sp_ba.setValue(8)
        fp.addWidget(self.sp_ba, 2, 1)
        fp.addWidget(QLabel("Image Size"), 3, 0)
        self.sp_sz = QSpinBox(); self.sp_sz.setRange(256, 1280); self.sp_sz.setSingleStep(32); self.sp_sz.setValue(640)
        fp.addWidget(self.sp_sz, 3, 1)
        fp.addWidget(QLabel("模型保存目录"), 4, 0)
        self.txt_save_dir = QLineEdit()
        self.txt_save_dir.setPlaceholderText("默认 runs/train（可选）")
        btn_pick_save = QPushButton("浏览")
        btn_pick_save.clicked.connect(lambda: self._pick_dir(self.txt_save_dir))
        h_save = QHBoxLayout()
        h_save.addWidget(self.txt_save_dir, 1)
        h_save.addWidget(btn_pick_save)
        fp.addLayout(h_save, 4, 1)
        lay.addWidget(grp_p)

        self.btn_tr = QPushButton("🔥 开始训练")
        self.btn_tr.setObjectName("primary")
        self.btn_tr.clicked.connect(self._run_train)
        self.pbar_train = QProgressBar()
        lay.addWidget(self.btn_tr)
        lay.addWidget(self.pbar_train)
        lay.addStretch(1)

        scroll.setWidget(w)
        outer.addWidget(scroll)


    def _setup_audio_tab(self):
        lay = QVBoxLayout(self.tab_audio)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)

        self.cb_audio_mode = QComboBox()
        self.cb_audio_mode.addItems(["🔍 实时调试", "🧠 训练降噪模型", "⚙️ 处理与评估"])
        self.cb_audio_mode.currentIndexChanged.connect(self._on_audio_mode_changed)
        lay.addWidget(self.cb_audio_mode)

        self.audio_stack = QStackedWidget()
        self.audio_stack.addWidget(self._mode_debug())
        self.audio_stack.addWidget(self._mode_train())
        self.audio_stack.addWidget(self._mode_process())
        lay.addWidget(self.audio_stack, 1)

    def _on_audio_mode_changed(self, idx):
        self.audio_stack.setCurrentIndex(idx)

    @staticmethod
    def _scroll_panel(widget):

        outer = QWidget()
        o = QVBoxLayout(outer)
        o.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(widget)
        o.addWidget(scroll)
        return outer


    def _mode_debug(self):
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._debug_left())
        splitter.addWidget(self._debug_center())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([320, 900])
        root.addWidget(splitter, 1)
        root.addWidget(self._audio_eq_panel())
        return w

    def _debug_left(self):
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)

        lbl = QLabel("文件")
        lbl.setObjectName("section")
        lay.addWidget(lbl)
        btn_load = QPushButton("载入目标音频…")
        btn_load.clicked.connect(self._load_audio)
        lay.addWidget(btn_load)
        self.lbl_audio = QLabel("未载入")
        self.lbl_audio.setObjectName("hint")
        self.lbl_audio.setWordWrap(True)
        lay.addWidget(self.lbl_audio)

        g_gain = QGroupBox("增益")
        gg = QVBoxLayout(g_gain)
        self.s_pre = ParamSlider("输入增益", -20, 40, 0, fmt="{:+.0f}", unit=" dB")
        self.s_post = ParamSlider("输出音量", -40, 20, 0, fmt="{:+.0f}", unit=" dB")
        gg.addWidget(self.s_pre)
        gg.addWidget(self.s_post)
        lay.addWidget(g_gain)

        g_filt = QGroupBox("滤波")
        gf = QVBoxLayout(g_filt)
        self.c_hp = QCheckBox("高通（去低频隆隆声）")
        self.s_hp = ParamSlider("截止频率", 5, 500, 30, log=True, unit=" Hz")
        self.c_lp = QCheckBox("低通（去高频嘶声）")
        self.s_lp = ParamSlider("截止频率", 500, 20000, 5000, log=True, unit=" Hz")
        for cb, sl in ((self.c_hp, self.s_hp), (self.c_lp, self.s_lp)):
            gf.addWidget(cb)
            gf.addWidget(sl)
            sl.set_enabled(False)
            cb.toggled.connect(sl.set_enabled)
        lay.addWidget(g_filt)

        g_den = QGroupBox("降噪（谱减法）")
        gd = QVBoxLayout(g_den)
        self.c_den = QCheckBox("启用降噪")
        self.s_beta = ParamSlider("降噪强度", 1, 6, 2.0, fmt="{:.1f}")
        self.s_scale = ParamSlider("噪声倍率", 0.1, 10, 1.0, log=True, fmt="{:.2f}")
        self.s_smooth = ParamSlider("平滑度", 0, 0.9, 0.5, fmt="{:.2f}")
        self.s_floor = ParamSlider("残差底噪", 0, 0.5, 0.08, fmt="{:.2f}")
        gd.addWidget(self.c_den)
        gd.addWidget(self.s_beta)
        gd.addWidget(self.s_scale)
        gd.addWidget(self.s_smooth)
        gd.addWidget(self.s_floor)
        lay.addWidget(g_den)

        g_range = QGroupBox("频谱频率范围")
        gr = QGridLayout(g_range)
        gr.addWidget(QLabel("下限"), 0, 0)
        self.sp_fmin = QSpinBox(); self.sp_fmin.setRange(0, 20000); self.sp_fmin.setValue(0); self.sp_fmin.setSuffix(" Hz")
        gr.addWidget(self.sp_fmin, 0, 1)
        gr.addWidget(QLabel("上限"), 1, 0)
        self.sp_fmax = QSpinBox(); self.sp_fmax.setRange(0, 20000); self.sp_fmax.setValue(4096); self.sp_fmax.setSuffix(" Hz")
        gr.addWidget(self.sp_fmax, 1, 1)
        hint = QLabel("提示：缩小上限可放大低频、裁掉空白高频")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        gr.addWidget(hint, 2, 0, 1, 2)
        lay.addWidget(g_range)

        g_play = QGroupBox("试听")
        gp = QVBoxLayout(g_play)
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("预览时长"))
        self.spin_len = QSpinBox()
        self.spin_len.setRange(2, 20)
        self.spin_len.setValue(6)
        self.spin_len.setSuffix(" 秒")
        row1.addWidget(self.spin_len)
        row1.addStretch(1)
        gp.addLayout(row1)
        self.btn_orig = QPushButton("▶ 试听原声")
        self.btn_proc = QPushButton("▶ 试听处理")
        self.btn_proc.setObjectName("primary")
        self.btn_stop = QPushButton("⏹ 停止")
        self.btn_stop.setObjectName("danger")
        self.c_auto = QCheckBox("调参后自动试听")
        self.c_auto.setChecked(True)
        gp.addWidget(self.btn_orig)
        gp.addWidget(self.btn_proc)
        gp.addWidget(self.btn_stop)
        gp.addWidget(self.c_auto)
        lay.addWidget(g_play)

        lay.addStretch(1)
        return self._scroll_panel(panel)

    def _debug_center(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)
        self.wave = WaveformWidget()
        self.wave.startChanged.connect(self._on_start_changed)
        bar = QHBoxLayout()
        self.btn_reset_view = QPushButton("⟲ 复位视图")
        self.btn_reset_view.setObjectName("cyan")
        self.btn_reset_view.clicked.connect(self.wave.reset_view)
        bar.addWidget(self.btn_reset_view)
        bar.addStretch(1)
        lay.addLayout(bar)
        lay.addWidget(self.wave, 2)
        self.spectro = SpectrogramWidget()
        lay.addWidget(self.spectro, 3)
        return w


    def _mode_train(self):
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._train_left())
        splitter.addWidget(self._train_center())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([360, 860])
        root.addWidget(splitter, 1)
        return w

    def _train_left(self):
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)

        lbl2b = QLabel("降噪模型 · 谱减法（传统）")
        lbl2b.setObjectName("section")
        lay.addWidget(lbl2b)
        btn_noise = QPushButton("载入纯底噪文件（可多选）…")
        btn_noise.clicked.connect(self._load_noise)
        lay.addWidget(btn_noise)
        btn_noise_collect = QPushButton("📦 收集底噪到目录…")
        btn_noise_collect.setToolTip("从多个文件夹复制底噪到目录并重命名（解决重名）")
        btn_noise_collect.clicked.connect(lambda: self._collect_audio('spectral'))
        lay.addWidget(btn_noise_collect)
        self.lbl_noise = QLabel("未载入")
        self.lbl_noise.setObjectName("hint")
        self.lbl_noise.setWordWrap(True)
        lay.addWidget(self.lbl_noise)
        self.txt_model_name = QLineEdit()
        self.txt_model_name.setPlaceholderText("模型名称（自命名）")
        lay.addWidget(self.txt_model_name)
        btn_save = QPushButton("💾 保存当前底噪为模型")
        btn_save.setObjectName("cyan")
        btn_save.clicked.connect(self._save_model)
        lay.addWidget(btn_save)

        lay.addSpacing(10)
        lbl4 = QLabel("神经网络降噪 · 深度学习")
        lbl4.setObjectName("section")
        lay.addWidget(lbl4)
        btn_nn_noise = QPushButton("🧠 载入纯底噪文件（可多选）…")
        btn_nn_noise.clicked.connect(self._load_neural_noise)
        lay.addWidget(btn_nn_noise)
        btn_nn_collect = QPushButton("📦 收集底噪到目录…")
        btn_nn_collect.setToolTip("从多个文件夹复制底噪到目录并重命名（解决重名）")
        btn_nn_collect.clicked.connect(lambda: self._collect_audio('neural'))
        lay.addWidget(btn_nn_collect)
        self.lbl_nn_noise = QLabel("未载入")
        self.lbl_nn_noise.setObjectName("hint")
        self.lbl_nn_noise.setWordWrap(True)
        lay.addWidget(self.lbl_nn_noise)
        self.txt_nn_name = QLineEdit()
        self.txt_nn_name.setPlaceholderText("神经网络模型名称（自命名）")
        lay.addWidget(self.txt_nn_name)

        row_nn = QHBoxLayout()
        row_nn.addWidget(QLabel("轮数"))
        self.spin_nn_epochs = QSpinBox()
        self.spin_nn_epochs.setRange(1, 200)
        self.spin_nn_epochs.setValue(30)
        row_nn.addWidget(self.spin_nn_epochs)
        lbl_samples = QLabel("训练窗口")
        lbl_samples.setToolTip("从底噪里随机截取的训练窗口数（非文件数）；每窗口约 0.27 秒，可重复采样，数十个文件也能设成千上万")
        row_nn.addWidget(lbl_samples)
        self.spin_nn_samples = QSpinBox()
        self.spin_nn_samples.setRange(100, 100000)
        self.spin_nn_samples.setSingleStep(100)
        self.spin_nn_samples.setValue(1000)
        row_nn.addWidget(self.spin_nn_samples)
        row_nn.addWidget(QLabel("验证"))
        self.cb_nn_val = QComboBox()
        self.cb_nn_val.addItems(["不划分", "10%", "20%", "30%", "40%", "50%"])
        self.cb_nn_val.setCurrentIndex(0)
        self.cb_nn_val.setToolTip("可选：按文件划分验证集占比，看 held-out 底噪上的损失、判断是否过拟合")
        row_nn.addWidget(self.cb_nn_val)
        row_nn.addStretch(1)
        lay.addLayout(row_nn)

        self.btn_nn_train = QPushButton("🧠 开始训练神经网络")
        self.btn_nn_train.setObjectName("primary")
        self.btn_nn_train.clicked.connect(self._train_neural)
        lay.addWidget(self.btn_nn_train)
        self.lbl_nn_status = QLabel("")
        self.lbl_nn_status.setObjectName("nnStatus")
        self.lbl_nn_status.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.lbl_nn_status)
        btn_nn_save = QPushButton("💾 保存神经网络模型")
        btn_nn_save.setObjectName("cyan")
        btn_nn_save.clicked.connect(self._save_neural_model)
        lay.addWidget(btn_nn_save)

        lay.addStretch(1)
        tip = QLabel("提示：底噪文件应录「只有环境噪声、没有目标声音」的片段")
        tip.setWordWrap(True)
        tip.setObjectName("hint")
        lay.addWidget(tip)
        return self._scroll_panel(panel)

    def _train_center(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(6)
        lay.addWidget(QLabel("训练损失曲线（train / val）"))
        self.loss_curve = LossCurveWidget()
        lay.addWidget(self.loss_curve, 1)
        g_noise = QGroupBox("底噪频谱（谱减法学习结果）")
        gl = QVBoxLayout(g_noise)
        self.profile_widget = ProfileWidget()
        gl.addWidget(self.profile_widget)
        lay.addWidget(g_noise)
        return w


    def _mode_process(self):
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        splitter = QSplitter(Qt.Horizontal)

        left = QWidget()
        left.setMinimumWidth(220)
        ll = QVBoxLayout(left)
        ll.setContentsMargins(4, 4, 4, 4)
        ll.setSpacing(6)

        lbl2 = QLabel("降噪引擎")
        lbl2.setObjectName("section")
        ll.addWidget(lbl2)
        self.cb_engine = QComboBox()
        self.cb_engine.addItems(["谱减法（传统）", "神经网络（深度学习）"])
        self.cb_engine.setToolTip("选择用于试听/测评/批量降噪的降噪引擎")
        ll.addWidget(self.cb_engine)

        lbl_m = QLabel("选定模型")
        lbl_m.setObjectName("section")
        ll.addWidget(lbl_m)
        btn_load_model = QPushButton("📂 加载谱减法模型…")
        btn_load_model.clicked.connect(self._load_model)
        ll.addWidget(btn_load_model)
        self.lbl_model = QLabel("未加载谱减法模型")
        self.lbl_model.setObjectName("hint")
        self.lbl_model.setWordWrap(True)
        ll.addWidget(self.lbl_model)
        btn_nn_load = QPushButton("📂 加载神经网络模型…")
        btn_nn_load.clicked.connect(self._load_neural_model)
        ll.addWidget(btn_nn_load)
        self.lbl_nn_model = QLabel("未加载神经网络模型")
        self.lbl_nn_model.setObjectName("hint")
        self.lbl_nn_model.setWordWrap(True)
        ll.addWidget(self.lbl_nn_model)

        btn_eval = QPushButton("📊 测评当前模型")
        btn_eval.setObjectName("amber")
        btn_eval.clicked.connect(self._evaluate_model)
        ll.addWidget(btn_eval)

        lbl_b = QLabel("批量降噪")
        lbl_b.setObjectName("section")
        ll.addWidget(lbl_b)
        btn_batch_sel = QPushButton("选择多个音频…")
        btn_batch_sel.clicked.connect(self._sel_batch_files)
        ll.addWidget(btn_batch_sel)
        btn_batch = QPushButton("⚙️ 批量降噪到目录…")
        btn_batch.setObjectName("cyan")
        btn_batch.clicked.connect(self._batch_denoise)
        ll.addWidget(btn_batch)

        lbl_in = QLabel("待处理音频")
        lbl_in.setObjectName("section")
        ll.addWidget(lbl_in)
        self.lst_batch_input = QListWidget()
        self.lst_batch_input.itemSelectionChanged.connect(self._on_batch_input_clicked)
        ll.addWidget(self.lst_batch_input, 1)

        splitter.addWidget(left)
        splitter.addWidget(self._compare_center())

        right = QWidget()
        right.setMinimumWidth(220)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(4, 4, 4, 4)
        rl.setSpacing(6)
        lbl_out = QLabel("处理后音频")
        lbl_out.setObjectName("section")
        rl.addWidget(lbl_out)
        self.lst_batch_output = QListWidget()
        self.lst_batch_output.itemSelectionChanged.connect(self._on_batch_output_clicked)
        rl.addWidget(self.lst_batch_output, 1)
        hint = QLabel("点列表中的音频：中间看降噪前后频谱，试听前后对比。")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        rl.addWidget(hint)

        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([240, 640, 240])
        root.addWidget(splitter, 1)
        return w

    def _compare_center(self):

        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)

        bar = QHBoxLayout()
        self.c_cmp_before = QCheckBox("降噪前")
        self.c_cmp_before.setChecked(True)
        self.c_cmp_before.toggled.connect(self._cmp_toggle)
        bar.addWidget(self.c_cmp_before)
        self.c_cmp_after = QCheckBox("降噪后")
        self.c_cmp_after.setChecked(True)
        self.c_cmp_after.toggled.connect(self._cmp_toggle)
        bar.addWidget(self.c_cmp_after)
        bar.addSpacing(12)
        btn_play_before = QPushButton("▶ 试听降噪前")
        btn_play_before.clicked.connect(lambda: self._cmp_play(False))
        bar.addWidget(btn_play_before)
        btn_play_after = QPushButton("▶ 试听降噪后")
        btn_play_after.setObjectName("cyan")
        btn_play_after.clicked.connect(lambda: self._cmp_play(True))
        bar.addWidget(btn_play_after)
        btn_stop = QPushButton("⏹ 停止")
        btn_stop.setObjectName("danger")
        btn_stop.clicked.connect(self._cmp_stop)
        bar.addWidget(btn_stop)
        bar.addStretch(1)
        lay.addLayout(bar)

        row = QHBoxLayout()
        row.setSpacing(6)
        left = QVBoxLayout()
        lb_before = QLabel("降噪前（viridis）")
        lb_before.setObjectName("section")
        left.addWidget(lb_before)
        self.cmp_before = SpectrogramWidget()
        self.cmp_before.setMinimumHeight(100)
        self.cmp_before.clicked.connect(self._cmp_seek_to)
        left.addWidget(self.cmp_before, 1)
        right = QVBoxLayout()
        lb_after = QLabel("降噪后（magma）")
        lb_after.setObjectName("section")
        right.addWidget(lb_after)
        self.cmp_after = SpectrogramWidget()
        self.cmp_after.set_colormap("magma")
        self.cmp_after.setMinimumHeight(100)
        self.cmp_after.clicked.connect(self._cmp_seek_to)
        right.addWidget(self.cmp_after, 1)
        row.addLayout(left, 1)
        row.addLayout(right, 1)
        lay.addLayout(row, 1)


        seek_row = QHBoxLayout()
        self.lbl_cmp_time = QLabel("0.0s / 0.0s")
        self.lbl_cmp_time.setObjectName("hint")
        self.lbl_cmp_time.setMinimumWidth(110)
        seek_row.addWidget(self.lbl_cmp_time)
        self.cmp_seek = QSlider(Qt.Horizontal)
        self.cmp_seek.setRange(0, 1000)
        self.cmp_seek.sliderReleased.connect(self._cmp_seek)
        seek_row.addWidget(self.cmp_seek, 1)
        lay.addLayout(seek_row)
        return w


    def _on_batch_input_clicked(self):
        rows = self.lst_batch_input.selectedItems()
        if rows:
            self._cmp_show_pair(self.lst_batch_input.row(rows[0]))

    def _on_batch_output_clicked(self):
        rows = self.lst_batch_output.selectedItems()
        if rows:
            self._cmp_show_pair(self.lst_batch_output.row(rows[0]))

    def _cmp_show_pair(self, idx):
        files = getattr(self, "batch_files", [])
        outs = getattr(self, "batch_outputs", [])
        if idx >= len(files):
            return
        try:
            x_b, sr = audio_io.load_audio(files[idx])
            self.cmp_audio = np.ascontiguousarray(dsp.to_mono(x_b), dtype=np.float32)
            self.cmp_sr = int(sr)
            self.cmp_out = None
            if idx < len(outs):
                x_a, _ = audio_io.load_audio(outs[idx])
                self.cmp_out = np.ascontiguousarray(dsp.to_mono(x_a), dtype=np.float32)
        except Exception as e:
            self._show_error("加载失败", str(e))
            return
        try:
            S_b, f_b, t_b = dsp.compute_spectrogram(self.cmp_audio, self.cmp_sr)
            self.cmp_before.set_spectrogram(S_b, f_b, t_b)
            if self.cmp_out is not None:
                S_a, f_a, t_a = dsp.compute_spectrogram(self.cmp_out, self.cmp_sr)
                self.cmp_after.set_spectrogram(S_a, f_a, t_a)
        except Exception as e:
            self._show_error("计算频谱失败", str(e))
            return
        self._cmp_toggle()
        self.statusBar().showMessage(f"已载入对比：{os.path.basename(files[idx])}")

    def _cmp_toggle(self):
        self.cmp_before.setVisible(self.c_cmp_before.isChecked())
        self.cmp_after.setVisible(self.c_cmp_after.isChecked())

    def _cmp_play(self, after):
        buf = self.cmp_out if after else self.cmp_audio
        if buf is None:
            QMessageBox.warning(self, "提示", "请先在列表中选择音频")
            return
        if self.cmp_sr <= 0:
            QMessageBox.warning(self, "提示", "采样率无效，请重新选择音频")
            return
        dur = len(buf) / self.cmp_sr
        try:
            sd.stop()
            sd.play(np.ascontiguousarray(buf, dtype=np.float32), self.cmp_sr)
        except Exception as e:
            QMessageBox.warning(self, "播放失败", f"无法播放：\n{e}")
            return
        self._cmp_playing_after = after
        self._cmp_play_elapsed = 0.0
        self._cmp_play_duration = dur
        self.cmp_before.set_playhead(0.0)
        self.cmp_after.set_playhead(0.0)
        self.cmp_seek.setValue(0)
        self.lbl_cmp_time.setText(f"0.0s / {dur:.1f}s")
        self._cmp_play_timer.start()

    def _on_cmp_play_tick(self):
        self._cmp_play_elapsed += 0.03
        if self._cmp_play_elapsed >= self._cmp_play_duration:
            self._cmp_play_timer.stop()
            self.cmp_before.clear_playhead()
            self.cmp_after.clear_playhead()
            self.cmp_seek.setValue(1000)
            self.lbl_cmp_time.setText(f"{self._cmp_play_duration:.1f}s / {self._cmp_play_duration:.1f}s")
            return
        self.cmp_before.set_playhead(self._cmp_play_elapsed)
        self.cmp_after.set_playhead(self._cmp_play_elapsed)
        self.cmp_seek.setValue(int(self._cmp_play_elapsed / self._cmp_play_duration * 1000))
        self.lbl_cmp_time.setText(f"{self._cmp_play_elapsed:.1f}s / {self._cmp_play_duration:.1f}s")

    def _cmp_seek_to(self, sec):

        if self._cmp_play_duration <= 0:
            return
        sec = min(max(sec, 0.0), self._cmp_play_duration)
        self.cmp_seek.setValue(int(sec / self._cmp_play_duration * 1000))
        self._cmp_seek()

    def _cmp_seek(self):
        if self._cmp_play_duration <= 0:
            return
        buf = self.cmp_out if self._cmp_playing_after else self.cmp_audio
        if buf is None:
            return
        frac = self.cmp_seek.value() / 1000.0
        offset = int(frac * len(buf))
        try:
            sd.stop()
            sd.play(np.ascontiguousarray(buf[offset:], dtype=np.float32), self.cmp_sr)
        except Exception:
            return
        self._cmp_play_elapsed = frac * self._cmp_play_duration
        if not self._cmp_play_timer.isActive():
            self._cmp_play_timer.start()

    def _cmp_stop(self):
        self._cmp_play_timer.stop()
        self.cmp_before.clear_playhead()
        self.cmp_after.clear_playhead()
        self.cmp_seek.setValue(0)
        try:
            sd.stop()
        except Exception:
            pass

    def _on_batch_done(self, outs):
        self.batch_outputs = list(outs)
        self.lst_batch_output.clear()
        for p in outs:
            self.lst_batch_output.addItem(os.path.basename(p))
        d = os.path.dirname(outs[0]) if outs else ""
        self.log(f"✅ 批量降噪完成：{len(outs)} 个文件 → {d}")
        self.statusBar().showMessage(f"已处理 {len(outs)} 个文件")
        QMessageBox.information(self, "完成", f"已处理 {len(outs)} 个文件到：\n{d}")


    def _audio_eq_panel(self):

        grp = QGroupBox("频谱均衡器（播放时柱状图越高=能量越强；勾选频段拖动滑块压制/提升）")
        v = QVBoxLayout(grp)
        v.setSpacing(6)

        self.eq_bars = SpectrumBarsWidget()
        self.eq_bars.set_centers(EQ_BANDS)
        self.eq_bars.setMinimumHeight(110)
        v.addWidget(self.eq_bars, 1)

        row = QHBoxLayout()
        row.setSpacing(4)
        self.eq_sliders = []
        self.eq_checks = []
        self.eq_vals = []
        for fc, label in zip(EQ_BANDS, EQ_BAND_LABELS):
            col = QVBoxLayout()
            col.setSpacing(2)
            val = QLabel("0dB")
            val.setObjectName("value")
            val.setAlignment(Qt.AlignHCenter)
            sl = QSlider(Qt.Vertical)
            sl.setRange(-20, 20)
            sl.setValue(0)
            sl.setFixedHeight(70)
            sl.setToolTip(f"{fc:g} Hz")
            cb = QCheckBox(label)
            cb.setToolTip(f"启用 {fc:g} Hz 频段增益")
            col.addWidget(val)
            col.addWidget(sl, 0, Qt.AlignHCenter)
            col.addWidget(cb, 0, Qt.AlignHCenter)
            row.addLayout(col)
            self.eq_vals.append(val)
            self.eq_sliders.append(sl)
            self.eq_checks.append(cb)
        row.addStretch(1)
        v.addLayout(row)

        btn_row = QHBoxLayout()
        self.btn_save_eq = QPushButton("💾 保存均衡预设")
        self.btn_save_eq.setObjectName("cyan")
        self.btn_save_eq.clicked.connect(self._save_eq_preset)
        self.btn_load_eq = QPushButton("📂 加载均衡预设")
        self.btn_load_eq.clicked.connect(self._load_eq_preset)
        btn_row.addWidget(self.btn_save_eq)
        btn_row.addWidget(self.btn_load_eq)
        btn_row.addStretch(1)
        v.addLayout(btn_row)

        hint = QLabel("提示：勾选某频段后拖动滑块即可增/减该频段增益；改完可保存预设，批量处理时自动沿用")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        v.addWidget(hint)
        return grp


    def _file_row(self, form, row, label, filt):
        form.addWidget(QLabel(label), row, 0)
        w = QLineEdit()
        b = QPushButton("浏览")
        b.clicked.connect(lambda: self._pick_file(w, filt))
        h = QHBoxLayout()
        h.addWidget(w)
        h.addWidget(b)
        form.addLayout(h, row, 1)
        return w

    def _dir_row(self, form, row, label):
        form.addWidget(QLabel(label), row, 0)
        w = QLineEdit()
        b = QPushButton("浏览")
        b.clicked.connect(lambda: self._pick_dir(w))
        h = QHBoxLayout()
        h.addWidget(w)
        h.addWidget(b)
        form.addLayout(h, row, 1)
        return w

    def _pick_file(self, w, filt):
        x, _ = QFileDialog.getOpenFileName(self, "选择文件", "", filt)
        if x:
            w.setText(x)

    def _pick_dir(self, w):
        x = QFileDialog.getExistingDirectory(self, "选择目录")
        if x:
            w.setText(x)

    def log(self, text):
        self.logger.append(text)


    def _connect(self):

        self.s_pre.valueChanged.connect(lambda v: self._set_param("pre_gain", v))
        self.s_post.valueChanged.connect(lambda v: self._set_param("post_gain", v))

        self.c_hp.toggled.connect(lambda on: self._set_param("hp_enabled", on))
        self.s_hp.valueChanged.connect(lambda v: self._set_param("hp_cutoff", v))
        self.c_lp.toggled.connect(lambda on: self._set_param("lp_enabled", on))
        self.s_lp.valueChanged.connect(lambda v: self._set_param("lp_cutoff", v))

        for cb, sl in zip(self.eq_checks, self.eq_sliders):
            cb.toggled.connect(self._on_eq_changed)
            sl.valueChanged.connect(self._on_eq_changed)

        self.c_den.toggled.connect(self._on_denoise_toggled)
        self.s_beta.valueChanged.connect(lambda v: self._set_param("denoise_beta", v))
        self.s_scale.valueChanged.connect(lambda v: self._set_param("denoise_scale", v))
        self.s_smooth.valueChanged.connect(lambda v: self._set_param("denoise_smoothing", v))
        self.s_floor.valueChanged.connect(lambda v: self._set_param("denoise_floor", v))

        self.sp_fmin.valueChanged.connect(self._on_freq_range)
        self.sp_fmax.valueChanged.connect(self._on_freq_range)

        self.btn_orig.clicked.connect(lambda: self._preview(False))
        self.btn_proc.clicked.connect(lambda: self._preview(True))
        self.btn_stop.clicked.connect(self._stop)

    def _set_param(self, key, value):
        self.params[key] = value
        if self.c_auto.isChecked() and self.audio is not None:
            self._preview_timer.start(450)

    def _on_denoise_toggled(self, on):
        self.params["denoise_enabled"] = on
        if on and self.profile is None and self.model is None:
            self.statusBar().showMessage("提示：尚未载入底噪/模型，降噪不会生效")
        if self.c_auto.isChecked() and self.audio is not None:
            self._preview_timer.start(450)

    def _on_freq_range(self):
        fmin = self.sp_fmin.value()
        fmax = self.sp_fmax.value()
        if fmax <= fmin:
            return
        self.spectro.set_freq_range(fmin, fmax)

    def _on_eq_changed(self, *_):

        gains = []
        for i, (cb, sl) in enumerate(zip(self.eq_checks, self.eq_sliders)):
            g = sl.value() if cb.isChecked() else 0
            gains.append(g)
            self.eq_vals[i].setText(f"{g:+d}dB")
        self.params["eq_centers"] = EQ_BANDS
        self.params["eq_gains"] = gains

        if self.audio is not None:
            if self.c_auto.isChecked():
                self._preview_timer.start(450)
            else:
                self._eq_refresh_timer.start(300)

    def _refresh_eq_visual(self):

        if self.audio is None:
            return
        sr = self.sr
        start = int(self.wave.get_start() * sr)
        length = int(self.spin_len.value() * sr)
        start = max(0, min(start, len(self.audio) - 1))
        seg = self.audio[start:start + length]
        if seg.size == 0:
            return
        out = np.ascontiguousarray(dsp.process(seg, sr, self.params, self.profile), dtype=np.float32)
        self._update_spectrogram(out, sr)
        self.wave.set_processed(out, self.wave.get_start(), sr)

    def _save_eq_preset(self):
        import json
        data = {
            "centers": EQ_BANDS,
            "enabled": [cb.isChecked() for cb in self.eq_checks],
            "gains": [int(sl.value()) for sl in self.eq_sliders],
        }
        path, _ = QFileDialog.getSaveFileName(self, "保存均衡预设", "eq_preset.json", "JSON (*.json)")
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            self.statusBar().showMessage(f"均衡预设已保存：{path}")
            self.log(f"💾 均衡预设已保存：{path}")
        except Exception as e:
            self._show_error("保存失败", str(e))

    def _load_eq_preset(self):
        import json
        path, _ = QFileDialog.getOpenFileName(self, "加载均衡预设", "", "JSON (*.json)")
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            gains = data.get("gains", [])
            enabled = data.get("enabled", [])
            if not gains or len(gains) != len(self.eq_sliders):
                raise ValueError("预设频段数与当前不一致")
            for i, (cb, sl) in enumerate(zip(self.eq_checks, self.eq_sliders)):
                sl.blockSignals(True)
                cb.blockSignals(True)
                on = bool(enabled[i]) if i < len(enabled) else (gains[i] != 0)
                cb.setChecked(on)
                sl.setValue(int(gains[i]))
                sl.blockSignals(False)
                cb.blockSignals(False)
            self._on_eq_changed()
            self.statusBar().showMessage(f"已加载均衡预设：{path}")
            self.log(f"📂 均衡预设已加载：{path}")
        except Exception as e:
            self._show_error("加载失败", str(e))

    def _on_start_changed(self, _sec):
        if self.c_auto.isChecked() and self.audio is not None:
            self._preview_timer.start(450)

    def _auto_preview(self):
        if self.audio is not None:
            self._preview(True)


    def _load_audio(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择目标音频", "",
            "音频文件 (*.wav *.flac *.ogg *.mp3 *.aif *.aiff);;所有文件 (*.*)")
        if not path:
            return
        self.statusBar().showMessage("正在加载音频并计算频谱…")
        if self._spectro_worker is not None and self._spectro_worker.isRunning():
            self._spectro_worker.requestInterruption()
        self._spectro_worker = workers.AudioLoadWorker(path, self)
        self._spectro_worker.done.connect(self._on_audio_loaded)
        self._spectro_worker.error.connect(lambda e: self._show_error("载入失败", e))
        self._spectro_worker.start()

    def _on_audio_loaded(self, x, sr, spec):
        self.audio = np.ascontiguousarray(x, dtype=np.float32)
        self.sr = int(sr)
        nch = 1 if self.audio.ndim == 1 else self.audio.shape[1]
        dur = len(self.audio) / self.sr
        self.lbl_audio.setText(f"{dur:.1f} 秒 · {self.sr} Hz · {nch} 声道")
        self.wave.set_waveform(self.audio, self.sr)
        S, f, t = spec
        self.spectro.set_spectrogram(S, f, t)
        self.statusBar().showMessage("就绪")

    def _load_noise(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "选择纯底噪文件（可多选，用于学习底噪特征）", "",
            "音频文件 (*.wav *.flac *.ogg *.mp3 *.aif *.aiff);;所有文件 (*.*)")
        if not paths:
            return
        if self._noise_worker is not None and self._noise_worker.isRunning():
            self.statusBar().showMessage("正在学习底噪，请稍候…")
            return
        self._noise_files = paths
        self.statusBar().showMessage(f"正在学习 {len(paths)} 个底噪文件…")
        name = self.txt_model_name.text().strip() or "当前底噪"
        self._noise_worker = workers.TrainDenoiseWorker(paths, name, self)
        self._noise_worker.log.connect(self.log)
        self._noise_worker.progress.connect(self.pbar.setValue)
        self._noise_worker.done.connect(self._on_noise_trained)
        self._noise_worker.error.connect(lambda e: self._show_error("学习失败", e))
        self._noise_worker.start()

    def _on_noise_trained(self, model):
        self.model = model
        self.profile = model.profile
        self.noise_seconds = model.sample_seconds
        n = len(getattr(self, "_noise_files", []))
        self.lbl_noise.setText(
            f"已学习 {n} 个底噪文件\n共 {model.sample_seconds:.1f} 秒 · {model.sample_sr} Hz")
        self.profile_widget.set_profile(model.profile.freqs, model.profile.psd_db())
        self.statusBar().showMessage(f"已学习底噪特征：{n} 个文件 · 共 {model.sample_seconds:.1f} 秒")

    def _collect_audio(self, target):

        dlg = CollectAudioDialog(self)
        if dlg.exec_() != QDialog.Accepted:
            return
        out_dir, input_dirs = dlg.result()
        if not out_dir or not input_dirs:
            QMessageBox.warning(self, "提示", "请选择输出目录 A 和至少一个输入文件夹")
            return
        self._collect_target = target
        self._collect_worker = workers.CollectAudioWorker(input_dirs, out_dir, self)
        self._collect_worker.log.connect(self.log)
        self._collect_worker.progress.connect(self.pbar.setValue)
        self._collect_worker.done.connect(self._on_collect_done)
        self._collect_worker.error.connect(lambda e: self._show_error("收集失败", e))
        self._collect_worker.start()

    def _on_collect_done(self, outs):
        target = getattr(self, "_collect_target", "train")
        n = len(outs)
        if target == "train":
            self._train_audio_files.extend(outs)
            self._refresh_audio_src()
        elif target == "spectral":
            self._noise_files = outs
            self.statusBar().showMessage(f"正在学习 {n} 个底噪文件…")
            name = self.txt_model_name.text().strip() or "当前底噪"
            self._noise_worker = workers.TrainDenoiseWorker(outs, name, self)
            self._noise_worker.log.connect(self.log)
            self._noise_worker.progress.connect(self.pbar.setValue)
            self._noise_worker.done.connect(self._on_noise_trained)
            self._noise_worker.error.connect(lambda e: self._show_error("学习失败", e))
            self._noise_worker.start()
        elif target == "neural":
            self._neural_noise_files = list(outs)
            self.lbl_nn_noise.setText(f"底噪 {n} 个")
        self.log(f"📦 已收集 {n} 个音频（复制+重命名，原文件未改动）")
        self.statusBar().showMessage(f"已收集 {n} 个音频")
        QMessageBox.information(self, "完成",
                                f"已收集 {n} 个音频文件到目录（复制+重命名，原文件未改动）")


    def _save_model(self):
        if self.profile is None:
            self.statusBar().showMessage("请先载入纯底噪文件（学习底噪特征）")
            return
        name = self.txt_model_name.text().strip() or "未命名模型"
        path, _ = QFileDialog.getSaveFileName(self, "保存降噪模型", f"{name}.pkl", "降噪模型 (*.pkl)")
        if not path:
            return
        model = denoise_core.DenoiseModel(self.profile, name=name,
                                          sample_sr=self.profile.sr,
                                          sample_seconds=self.noise_seconds)
        model.save(path)
        self.model = model
        self.lbl_model.setText(f"已保存：{name}")
        self.statusBar().showMessage(f"模型已保存：{path}")
        self.log(f"💾 降噪模型已保存：{name} -> {path}（底噪 {self.noise_seconds:.1f}s）")

    def _load_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "加载降噪模型", "", "降噪模型 (*.pkl)")
        if not path:
            return
        try:
            model = denoise_core.DenoiseModel.load(path)
        except Exception as e:
            self._show_error("加载失败", f"无法加载模型：\n{e}")
            return
        self.model = model
        self.profile = model.profile
        self.lbl_model.setText(f"模型：{model.name}\n底噪 {model.sample_seconds:.1f}s")
        self.profile_widget.set_profile(model.profile.freqs, model.profile.psd_db())
        self.statusBar().showMessage(f"已加载模型：{model.name}")

    def _get_test_audio(self):

        if getattr(self, "cmp_audio", None) is not None and getattr(self, "cmp_sr", 0) > 0:
            return self.cmp_audio, self.cmp_sr
        if self.audio is not None and self.sr > 0:
            return self.audio, self.sr
        return None, 0

    def _evaluate_model(self):
        if self.cb_engine.currentIndex() == 1:
            self._evaluate_neural()
            return
        model = self.model
        if model is None:
            if self.profile is not None:
                model = denoise_core.DenoiseModel(self.profile, name="当前底噪")
            else:
                self.statusBar().showMessage("请先加载或保存一个降噪模型")
                return
        test_audio, test_sr = self._get_test_audio()
        if test_audio is None:
            self.statusBar().showMessage("请先在「实时调试」载入目标音频，或在本页列表中点选一个音频")
            return

        test = test_audio[: min(len(test_audio), int(test_sr * 10))]
        self.statusBar().showMessage("正在测评模型…")
        self._eval_worker = workers.EvaluateWorker(model, test, test_sr, self.params, self)
        self._eval_worker.done.connect(self._on_eval_done)
        self._eval_worker.error.connect(lambda e: self._show_error("测评失败", e))
        self._eval_worker.start()

    def _on_eval_done(self, ev):
        text = denoise_core.format_evaluation(ev)
        self.log("\n📊 模型测评结果\n" + text + "\n")
        QMessageBox.information(self, "测评结果", text)


    def _sel_batch_files(self):
        fs, _ = QFileDialog.getOpenFileNames(
            self, "选择多个音频", "", "音频文件 (*.wav *.flac *.ogg *.mp3);;所有文件 (*.*)")
        if fs:
            self.batch_files = fs
            self.batch_outputs = []
            self.lst_batch_input.clear()
            for p in fs:
                self.lst_batch_input.addItem(os.path.basename(p))
            self.lst_batch_output.clear()
            self.statusBar().showMessage(f"已选 {len(fs)} 个待处理音频")

    def _batch_denoise(self):
        if self.cb_engine.currentIndex() == 1:
            self._batch_denoise_neural()
            return
        model = self.model
        if model is None and self.profile is not None:
            model = denoise_core.DenoiseModel(self.profile, name="当前底噪")
        if model is None:
            self.statusBar().showMessage("请先加载/保存降噪模型")
            return
        if not hasattr(self, "batch_files") or not self.batch_files:
            self.statusBar().showMessage("请先选择要批量处理的音频")
            return
        out_dir = QFileDialog.getExistingDirectory(self, "选择输出目录")
        if not out_dir:
            return
        self._batch_worker = workers.BatchDenoiseWorker(
            model, self.batch_files, out_dir, self.params, self)
        self._batch_worker.log.connect(self.log)
        self._batch_worker.progress.connect(self.pbar.setValue)
        self._batch_worker.done.connect(self._on_batch_done)
        self._batch_worker.error.connect(lambda e: self._show_error("批量处理失败", e))
        self._batch_worker.start()


    def _denoise(self, x, sr):

        if self.cb_engine.currentIndex() == 1 and self.neural_model is not None:
            return self.neural_model.process(x, sr)
        return dsp.process(x, sr, self.params, self.profile)

    def _load_neural_noise(self):
        fs, _ = QFileDialog.getOpenFileNames(
            self, "选择纯底噪文件（可多选，只有环境噪声）", "",
            "音频文件 (*.wav *.flac *.ogg *.mp3 *.aif *.aiff);;所有文件 (*.*)")
        if fs:
            self._neural_noise_files = fs
            self.lbl_nn_noise.setText(f"底噪 {len(fs)} 个")

    def _train_neural(self):
        if not self._neural_noise_files:
            self.statusBar().showMessage("请先载入纯底噪文件")
            return
        if self._neural_worker is not None and self._neural_worker.isRunning():
            self.statusBar().showMessage("正在训练神经网络，请稍候…")
            return
        name = self.txt_nn_name.text().strip() or "神经网络模型"
        self.loss_curve.clear()
        self.lbl_nn_status.setText("🧠 准备训练…")
        self.btn_nn_train.setEnabled(False)
        self.statusBar().showMessage("正在训练神经网络模型…")
        val_txt = self.cb_nn_val.currentText()
        val_ratio = 0.0 if val_txt == "不划分" else int(val_txt.rstrip("%")) / 100.0
        self._neural_worker = workers.TrainNeuralDenoiseWorker(
            self._neural_noise_files, name,
            self.spin_nn_epochs.value(), self.spin_nn_samples.value(),
            32, 16000, val_ratio=val_ratio, parent=self)
        self._neural_worker.log.connect(self.log)
        self._neural_worker.progress.connect(self.pbar.setValue)
        self._neural_worker.loss.connect(self.loss_curve.add_point)
        self._neural_worker.loss.connect(self._on_nn_loss)
        self._neural_worker.done.connect(self._on_neural_trained)
        self._neural_worker.error.connect(self._on_neural_error)
        self._neural_worker.finished.connect(lambda: self.btn_nn_train.setEnabled(True))
        self._neural_worker.start()

    def _on_nn_loss(self, epoch, train_loss, val_loss=None):

        total = max(1, self.spin_nn_epochs.value())
        pct = int(round(epoch / total * 100))
        if val_loss is None:
            self.lbl_nn_status.setText(
                f"🧠 训练中  Epoch {epoch}/{total}  ·  {pct}%  ·  loss {train_loss:.5f}")
        else:
            self.lbl_nn_status.setText(
                f"🧠 训练中  Epoch {epoch}/{total}  ·  {pct}%  ·  train {train_loss:.5f} / val {val_loss:.5f}")

    def _on_neural_trained(self, model):
        self.neural_model = model
        self.cb_engine.setCurrentIndex(1)
        self.loss_curve.stop_anim()
        self.lbl_nn_status.setText("✅ 训练完成")
        self.lbl_nn_model.setText(
            f"已训练：{model.name}\n样本 {model.n_samples} · 轮数 {model.epochs}\n底噪时长 {model.sample_seconds:.1f}s")
        self.statusBar().showMessage(f"神经网络模型训练完成：{model.name}")
        self.log(f"🧠 神经网络模型训练完成：{model.name}（样本 {model.n_samples}，轮数 {model.epochs}）")

    def _on_neural_error(self, e):
        self.btn_nn_train.setEnabled(True)
        self.loss_curve.stop_anim()
        self.lbl_nn_status.setText("")
        self._show_error("训练失败", e)

    def _save_neural_model(self):
        if self.neural_model is None:
            self.statusBar().showMessage("请先训练一个神经网络模型")
            return
        name = self.txt_nn_name.text().strip() or self.neural_model.name
        path, _ = QFileDialog.getSaveFileName(self, "保存神经网络模型", f"{name}.pkl", "神经网络模型 (*.pkl)")
        if not path:
            return
        self.neural_model.name = name
        self.neural_model.save(path)
        self.statusBar().showMessage(f"神经网络模型已保存：{path}")
        self.log(f"💾 神经网络模型已保存：{name} -> {path}")

    def _load_neural_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "加载神经网络模型", "", "神经网络模型 (*.pkl)")
        if not path:
            return
        try:
            model = denoise_core.NeuralDenoiseModel.load(path)
        except Exception as e:
            self._show_error("加载失败", f"无法加载神经网络模型：\n{e}")
            return
        self.neural_model = model
        self.cb_engine.setCurrentIndex(1)
        self.lbl_nn_model.setText(
            f"已加载：{model.name}\n样本 {model.n_samples} · 轮数 {model.epochs}")
        self.statusBar().showMessage(f"已加载神经网络模型：{model.name}")

    def _evaluate_neural(self):
        if self.neural_model is None:
            self.statusBar().showMessage("请先训练/加载神经网络模型")
            return
        test_audio, test_sr = self._get_test_audio()
        if test_audio is None:
            self.statusBar().showMessage("请先在「实时调试」载入目标音频，或在本页列表中点选一个音频")
            return
        test = test_audio[: min(len(test_audio), int(test_sr * 10))]
        self.statusBar().showMessage("正在测评神经网络模型…")
        self._neural_eval_worker = workers.EvaluateNeuralWorker(
            self.neural_model, test, test_sr, None, self)
        self._neural_eval_worker.done.connect(self._on_neural_eval_done)
        self._neural_eval_worker.error.connect(lambda e: self._show_error("测评失败", e))
        self._neural_eval_worker.start()

    def _on_neural_eval_done(self, ev):
        text = denoise_core.format_neural_evaluation(ev)
        self.log("\n📊 神经网络模型测评结果\n" + text + "\n")
        QMessageBox.information(self, "神经网络模型测评", text)

    def _batch_denoise_neural(self):
        if self.neural_model is None:
            self.statusBar().showMessage("请先训练/加载神经网络模型")
            return
        if not hasattr(self, "batch_files") or not self.batch_files:
            self.statusBar().showMessage("请先选择要批量处理的音频")
            return
        out_dir = QFileDialog.getExistingDirectory(self, "选择输出目录")
        if not out_dir:
            return
        self._neural_batch_worker = workers.BatchDenoiseNeuralWorker(
            self.neural_model, self.batch_files, out_dir, self)
        self._neural_batch_worker.log.connect(self.log)
        self._neural_batch_worker.progress.connect(self.pbar.setValue)
        self._neural_batch_worker.done.connect(self._on_batch_done)
        self._neural_batch_worker.error.connect(lambda e: self._show_error("批量处理失败", e))
        self._neural_batch_worker.start()


    def _preview(self, processed: bool):
        if self.audio is None:
            self.statusBar().showMessage("请先载入目标音频")
            return
        sr = self.sr
        start = int(self.wave.get_start() * sr)
        length = int(self.spin_len.value() * sr)
        start = max(0, min(start, len(self.audio) - 1))
        seg = self.audio[start:start + length]
        if seg.size == 0:
            return
        if processed:
            out = self._denoise(seg, sr)
        else:
            out = seg
        out = np.ascontiguousarray(out, dtype=np.float32)

        self._update_spectrogram(out, sr)

        if processed:
            self.wave.set_processed(out, self.wave.get_start(), sr)
        else:
            self.wave.clear_processed()
        try:
            sd.stop()
            sd.play(out, sr)
            self._start_playhead(self.wave.get_start(), len(out) / sr)
        except Exception as e:
            QMessageBox.warning(self, "播放失败", f"无法播放音频（请检查声卡/输出设备）：\n{e}")

    def _update_spectrogram(self, seg, sr):

        try:
            S, f, t = dsp.compute_spectrogram(seg, sr)
            self.spectro.set_spectrogram(S, f, t)
        except Exception:
            pass

    def _start_playhead(self, start_sec, duration):

        self._play_start_sec = start_sec
        self._play_duration = duration
        self._play_elapsed = 0.0
        self._play_timer.start()
        self.spectro.set_playhead(0.0)
        self._update_eq_bars(start_sec)

    def _update_eq_bars(self, pos_sec: float):

        if self.audio is None or self.sr <= 0:
            return
        sr = self.sr
        half = int(0.1 * sr)
        pos = int(pos_sec * sr)
        lo = max(0, pos - half)
        hi = min(len(self.audio), pos + half)
        if hi <= lo + 64:
            return
        seg = self.audio[lo:hi]
        if seg.ndim > 1:
            seg = seg.mean(axis=1)
        levels = self._band_levels(seg, sr)
        if levels is not None:
            self.eq_bars.set_levels(levels)

    def _band_levels(self, seg, sr):

        try:
            n = len(seg)
            if n < 16:
                return None
            win = seg * np.hanning(n)
            spec = np.abs(np.fft.rfft(win))
            freqs = np.fft.rfftfreq(n, 1.0 / sr)

            centers = EQ_BANDS
            edges = [0.0]
            for k in range(len(centers) - 1):
                edges.append(float(np.sqrt(centers[k] * centers[k + 1])))
            edges.append(sr / 2.0)
            db = np.empty(len(centers), dtype=np.float64)
            for k in range(len(centers)):
                mask = (freqs >= edges[k]) & (freqs < edges[k + 1])
                if mask.any():
                    rms = float(np.sqrt(np.mean(spec[mask] ** 2)))
                    db[k] = 20.0 * np.log10(rms + 1e-12)
                else:
                    db[k] = -120.0

            ref = float(db.max())
            levels = np.clip((db - (ref - 60.0)) / 60.0, 0.0, 1.0)
            return levels
        except Exception:
            return None

    def _on_play_tick(self):
        self._play_elapsed += 0.03
        if self._play_elapsed >= self._play_duration:
            self._play_timer.stop()
            self.wave.clear_playhead()
            self.spectro.clear_playhead()
            self.eq_bars.clear()
            return
        pos_sec = self._play_start_sec + self._play_elapsed
        self.wave.set_playhead(pos_sec)

        self.spectro.set_playhead(self._play_elapsed)
        self._update_eq_bars(pos_sec)

    def _stop(self):
        try:
            sd.stop()
        except Exception:
            pass
        self._play_timer.stop()
        self.wave.clear_playhead()
        self.spectro.clear_playhead()
        self.eq_bars.clear()


    def _dur_seconds(self):
        labels = {"10 秒": 10, "30 秒": 30, "1 分钟": 60, "5 分钟": 300, "10 分钟": 600}
        return labels.get(self.cb_dur.currentText(), 300)

    def _collect_rules(self):
        out = []
        for r in range(self.tbl_rules.rowCount()):
            src = self.tbl_rules.item(r, 0).text().strip() if self.tbl_rules.item(r, 0) else ""
            gap = self.tbl_rules.item(r, 1).text().strip() if self.tbl_rules.item(r, 1) else ""
            lbl = self.tbl_rules.item(r, 2).text().strip() if self.tbl_rules.item(r, 2) else ""
            if src and gap:
                try:
                    out.append(EventRule(src, float(gap), lbl or src))
                except ValueError:
                    continue
        return out

    def _add_rule_row(self, src="", gap="", lbl=""):
        r = self.tbl_rules.rowCount()
        self.tbl_rules.insertRow(r)
        self.tbl_rules.setItem(r, 0, QTableWidgetItem(src))
        self.tbl_rules.setItem(r, 1, QTableWidgetItem(gap))
        self.tbl_rules.setItem(r, 2, QTableWidgetItem(lbl))

    def _del_rule_row(self):
        r = self.tbl_rules.currentRow()
        if r >= 0:
            self.tbl_rules.removeRow(r)

    def _run_pipeline(self):
        audio_paths = list(self._pipe_audio_files)
        yolo_pt = self.txt_yolo.text().strip()
        out_dir = self.txt_out.text().strip()
        if not audio_paths or any(not os.path.exists(p) for p in audio_paths):
            QMessageBox.warning(self, "提示", "请先添加原始音频（可多选）")
            return
        if not yolo_pt or not os.path.exists(yolo_pt):
            QMessageBox.warning(self, "提示", "请选择有效的 YOLO 模型 (.pt)")
            return
        if not out_dir:
            QMessageBox.warning(self, "提示", "请选择结果目录")
            return

        cfg = {
            "audio_paths": audio_paths,
            "noise_model": self.txt_noise.text().strip() or None,
            "yolo_pt": yolo_pt,
            "out_dir": out_dir,
            "duration": self._dur_seconds(),
            "low_f": 20,
            "high_f": 5000,
            "params": dict(self.params),
            "rules": self._collect_rules(),
            "conf": self.sp_conf.value(),
            "overlap": int(self.cb_overlap.currentText().split()[0]),
        }
        self.pbar.setValue(0)
        self.log("=" * 46)
        self.log(f"🚀 启动流水线 · {len(audio_paths)} 个音频 · 切割间隔 {cfg['duration']} 秒 · 重叠 {cfg['overlap']} 秒 · 规则 {len(cfg['rules'])} 条")
        self._pipe_worker = workers.PipelineWorker(cfg, self)
        self._pipe_worker.log.connect(self.log)
        self._pipe_worker.progress.connect(self.pbar.setValue)
        self._pipe_worker.done.connect(lambda d: QMessageBox.information(
            self, "完成", f"流水线完成！\n报告：{d['txt_path']}"))
        self._pipe_worker.error.connect(lambda e: self._show_error("流水线出错", e))
        self._pipe_worker.start()

    def _add_pipe_files(self):
        fs, _ = QFileDialog.getOpenFileNames(
            self, "选择原始音频（可多选）", "",
            "音频文件 (*.wav *.flac *.ogg *.mp3 *.aif *.aiff);;所有文件 (*.*)")
        if fs:
            self._pipe_audio_files.extend(fs)
            self._refresh_pipe_files()

    def _add_pipe_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择文件夹（递归搜索音频）")
        if not d:
            return
        exts = set(audio_io.SUPPORTED_EXTS)
        found = []
        for root, _, files in os.walk(d):
            for fn in files:
                if fn.lower().rsplit(".", 1)[-1] in exts:
                    found.append(os.path.join(root, fn))
        if not found:
            QMessageBox.information(self, "提示", f"该文件夹下未找到音频文件：\n{d}")
            return
        self._pipe_audio_files.extend(found)
        self._refresh_pipe_files()

    def _clear_pipe_files(self):
        self._pipe_audio_files = []
        self._refresh_pipe_files()

    @staticmethod
    def _natkey(p):
        base = os.path.basename(p).lower()
        return [t.zfill(8) if t.isdigit() else t for t in re.split(r"(\d+)", base)]

    def _refresh_pipe_files(self):

        seen, uniq = set(), []
        for p in self._pipe_audio_files:
            if p not in seen:
                seen.add(p)
                uniq.append(p)
        uniq.sort(key=self._natkey)
        self._pipe_audio_files = uniq
        self.lst_pipe_audio.clear()
        for p in uniq:
            self.lst_pipe_audio.addItem(os.path.basename(p))


    def _add_audio_files(self):
        fs, _ = QFileDialog.getOpenFileNames(
            self, "选择音频文件（可多选）", "",
            "音频文件 (*.wav *.flac *.ogg *.mp3 *.aif *.aiff);;所有文件 (*.*)")
        if fs:
            self._train_audio_files.extend(fs)
            self._refresh_audio_src()

    def _add_audio_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择文件夹（递归搜索音频）")
        if not d:
            return
        exts = set(audio_io.SUPPORTED_EXTS)
        found = []
        for root, _, files in os.walk(d):
            for fn in files:
                if fn.lower().rsplit(".", 1)[-1] in exts:
                    found.append(os.path.join(root, fn))
        if not found:
            QMessageBox.information(self, "提示", f"该文件夹下未找到音频文件：\n{d}")
            return
        self._train_audio_files.extend(found)
        self._refresh_audio_src()

    def _clear_audio_src(self):
        self._train_audio_files = []
        self._refresh_audio_src()

    def _refresh_audio_src(self):
        seen, uniq = set(), []
        for p in self._train_audio_files:
            if p not in seen:
                seen.add(p)
                uniq.append(p)
        self._train_audio_files = uniq
        self.lst_audio_src.clear()
        for p in uniq:
            self.lst_audio_src.addItem(os.path.basename(p))
        self.lbl_src_count.setText(f"已添加 {len(uniq)} 个音频文件")

    def _resolve_work_dirs(self):

        a = self.txt_work_dir.text().strip()
        if a and os.path.isdir(a):
            img = os.path.join(a, "images")
            if os.path.isdir(img):
                return img, os.path.join(a, "labels")
            return a, os.path.join(os.path.dirname(os.path.abspath(a)), "labels")
        d = self.txt_train_dir.text().strip()
        if d and os.path.isdir(d):
            return d, os.path.join(os.path.dirname(os.path.abspath(d)), "labels")
        return None, None

    def _gen_training_images(self):
        if not self._train_audio_files:
            QMessageBox.warning(self, "提示", "请先添加要转换的音频文件（可多选 / 添加文件夹）")
            return
        a = QFileDialog.getExistingDirectory(self, "选择转图保存路径（工作目录 A，将自动创建 images/ 与 labels/）")
        if not a:
            return
        images_dir = os.path.join(a, "images")
        labels_dir = os.path.join(a, "labels")
        try:
            os.makedirs(images_dir, exist_ok=True)
            os.makedirs(labels_dir, exist_ok=True)
        except OSError as e:
            self._show_error("创建目录失败", str(e))
            return
        self.txt_work_dir.setText(a)
        self.txt_train_dir.setText(images_dir)
        dur = {"10 秒": 10, "30 秒": 30, "1 分钟": 60}.get(self.cb_train_dur.currentText(), 10)
        self.log(f"🎨 批量转图：{len(self._train_audio_files)} 个音频 → {images_dir}（每张图 {dur} 秒）")
        self.statusBar().showMessage(f"正在从 {len(self._train_audio_files)} 个音频生成梅尔图…")
        self._mel_worker = workers.BatchGenMelWorker(list(self._train_audio_files), images_dir, dur, self)
        self._mel_worker.log.connect(self.log)
        self._mel_worker.progress.connect(self.pbar_train.setValue)
        self._mel_worker.done.connect(self._on_mel_done_auto_annotate)
        self._mel_worker.error.connect(lambda e: self._show_error("生成失败", e))
        self._mel_worker.start()

    def _on_mel_done_auto_annotate(self, msg):
        self.statusBar().showMessage(msg)
        self.log(msg)
        self.log("🏷️ 转图完成，自动打开标注器（续标）…")
        self._open_annotator()

    def _open_annotator(self):
        images_dir, labels_dir = self._resolve_work_dirs()
        if not images_dir:
            a = QFileDialog.getExistingDirectory(self, "选择工作目录（文件夹 A）或 images 目录")
            if not a:
                return
            if os.path.isdir(os.path.join(a, "images")):
                self.txt_work_dir.setText(a)
            else:
                self.txt_work_dir.setText("")
                self.txt_train_dir.setText(a)
            images_dir, labels_dir = self._resolve_work_dirs()
            if not images_dir:
                QMessageBox.warning(self, "提示", "无法定位图片目录（images）")
                return
        classes = annotator.parse_classes(self.txt_cls.text())
        win = annotator.AnnotatorWindow(images_dir, classes, self, labels_dir=labels_dir)
        self.log(f"🏷️ 打开内嵌标注器：{images_dir}（标签 → {labels_dir}）")
        win.exec_()

    def _latest_best_pt(self):

        import glob
        base = os.path.dirname(os.path.abspath(__file__))
        cands = glob.glob(os.path.join(base, "runs", "**", "best.pt"), recursive=True)
        if not cands:
            return ""
        return max(cands, key=os.path.getmtime)

    def _preannotate(self):
        images_dir, labels_dir = self._resolve_work_dirs()
        if not images_dir or not os.path.isdir(images_dir):
            QMessageBox.warning(self, "提示", "请先选择工作目录（或 images 目录）")
            return
        model_path = self.txt_pa_model.text().strip()
        if not model_path or not os.path.exists(model_path):
            QMessageBox.warning(self, "提示", "请先选择预标注模型（best.pt）")
            return
        conf = self.sp_pa_conf.value()
        self.pbar_train.setValue(0)
        self.log(f"🧠 自动预标注：模型 {os.path.basename(model_path)}，置信度 {conf:g}")
        self._pa_worker = workers.PreAnnotateWorker(model_path, images_dir, labels_dir, conf, self)
        self._pa_worker.log.connect(self.log)
        self._pa_worker.progress.connect(self.pbar_train.setValue)
        self._pa_worker.done.connect(self._on_pa_done)
        self._pa_worker.error.connect(lambda e: self._show_error("预标注失败", e))
        self._pa_worker.start()

    def _on_pa_done(self, res):
        written, total_boxes, no_det, skipped = res
        msg = (f"自动预标注完成：写入 {written} 张（共 {total_boxes} 框），"
               f"无检出 {no_det} 张（保留未标注）")
        if skipped:
            msg += f"，跳过 {skipped} 张（已有标签）"
        self.log(msg)
        self.statusBar().showMessage(msg)
        self.log("🏷️ 打开标注器，检查 / 修正预标注框…")
        self._open_annotator()

    def _split_dataset(self):
        images_dir, labels_dir = self._resolve_work_dirs()
        if not images_dir or not os.path.isdir(images_dir):
            QMessageBox.warning(self, "提示", "请先选择已标注的数据集（工作目录 A 或 images 目录）")
            return
        if not labels_dir or not os.path.isdir(labels_dir):
            QMessageBox.warning(self, "提示", f"未找到标签目录：{labels_dir}\n请先完成标注")
            return
        ratio = int(self.cb_val_ratio.currentText().rstrip("%")) / 100.0
        out_root = os.path.dirname(os.path.abspath(images_dir))
        if QMessageBox.question(
                self, "确认划分数据集",
                f"将按 {ratio:.0%} 验证集比例、等距抽样（每隔 N 张抽 1 张）划分已标注数据集。\n\n"
                f"源图片：{images_dir}\n源标签：{labels_dir}\n"
                f"输出：{out_root}\\train 与 {out_root}\\val\n\n"
                f"（仅纳入已标注图片；复制方式，原数据保留）\n\n是否继续？") != QMessageBox.Yes:
            return
        self.pbar_train.setValue(0)
        self.log(f"✂️ 划分数据集：{images_dir}（验证集 {ratio:.0%}）")
        self._split_worker = workers.SplitDatasetWorker(images_dir, labels_dir, out_root, ratio, self)
        self._split_worker.log.connect(self.log)
        self._split_worker.progress.connect(self.pbar_train.setValue)
        self._split_worker.done.connect(self._on_split_done)
        self._split_worker.error.connect(lambda e: self._show_error("划分失败", e))
        self._split_worker.start()

    def _on_split_done(self, res):
        train_n, val_n, skipped = res
        images_dir, _ = self._resolve_work_dirs()
        out_root = os.path.dirname(os.path.abspath(images_dir))
        train_imgs = os.path.join(out_root, "train", "images")
        val_imgs = os.path.join(out_root, "val", "images")
        self.txt_train_dir.setText(train_imgs)
        self.txt_val_dir.setText(val_imgs)
        msg = f"划分完成：训练集 {train_n} 张、验证集 {val_n} 张"
        if skipped:
            msg += f"（跳过 {skipped} 张未标注图片）"
        self.log(msg)
        self.statusBar().showMessage(msg)
        QMessageBox.information(self, "完成",
                                f"{msg}\n\n训练集：{train_imgs}\n验证集：{val_imgs}")

    def _run_train(self):
        t = self.txt_train_dir.text().strip()
        v = self.txt_val_dir.text().strip()
        c = self.txt_cls.text().strip()
        m = self.txt_base.text().strip() or "yolo11s.pt"
        if not t or not os.path.exists(t):
            QMessageBox.warning(self, "提示", "请选择有效的训练集目录")
            return
        self.pbar_train.setValue(0)
        self.log("🔥 开始 YOLO 训练…")
        self._train_worker = workers.TrainYoloWorker(
            t, v, c, m, self.sp_ep.value(), self.sp_ba.value(), self.sp_sz.value(),
            self.txt_save_dir.text().strip(), self)
        self._train_worker.log.connect(self.log)
        self._train_worker.progress.connect(self.pbar_train.setValue)
        self._train_worker.done.connect(lambda p: QMessageBox.information(
            self, "训练完成", f"最佳模型：\n{p}"))
        self._train_worker.error.connect(lambda e: self._show_error("训练出错", e))
        self._train_worker.start()


    def _show_error(self, title, msg):
        self.log(f"❌ {title}: {msg}")
        QMessageBox.critical(self, title, msg)

    def closeEvent(self, ev):
        self._stop()
        super().closeEvent(ev)
