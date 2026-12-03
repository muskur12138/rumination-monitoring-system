

BG = "#0f1117"
CARD = "#1c1e26"
CARD_BORDER = "#2a2d3a"
TEXT = "#e6e8ee"
TEXT_DIM = "#8b93a5"
BRAND = "#6366f1"
BRAND_HI = "#8b5cf6"
MONO = "Consolas"


CYAN = "#22d3ee"
AMBER = "#f59e0b"
VIOLET = "#a78bfa"
GREEN = "#34d399"
RED = "#f87171"

DARK_QSS = f"""
QWidget {{
    background: {BG};
    color: {TEXT};
    font-size: 13px;
    font-family: "Microsoft YaHei", "PingFang SC", sans-serif;
}}
QMainWindow, QDialog {{ background: {BG}; }}

/* ---- 透明文字控件（避免在卡片上出现深色背景块） ---- */
QLabel, QCheckBox, QRadioButton {{ background: transparent; }}
QWidget#paramSlider {{ background: transparent; }}
QSlider {{ background: transparent; }}

/* ---- 卡片容器 ---- */
QGroupBox {{
    border: 1px solid {CARD_BORDER};
    border-radius: 8px;
    margin-top: 14px;
    padding-top: 8px;
    background: {CARD};
    font-weight: bold;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: {TEXT_DIM};
}}

/* ---- 页签 ---- */
QTabWidget::pane {{ border: 1px solid {CARD_BORDER}; border-radius: 8px; background: {CARD}; }}
QTabBar::tab {{
    background: transparent;
    color: {TEXT_DIM};
    padding: 9px 22px;
    margin-right: 4px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    border: 1px solid transparent;
}}
QTabBar::tab:selected {{
    color: #ffffff;
    background: {CARD};
    border: 1px solid {CARD_BORDER};
    border-bottom: 2px solid {BRAND};
}}
QTabBar::tab:hover {{ color: #ffffff; }}

/* ---- 按钮 ---- */
QPushButton {{
    background: #262a36;
    border: 1px solid #3a3f50;
    border-radius: 6px;
    padding: 7px 14px;
    color: {TEXT};
}}
QPushButton:hover {{ background: #2f3444; border-color: {BRAND}; }}
QPushButton:pressed {{ background: #1e2129; }}
QPushButton:disabled {{ color: #555a66; background: #1c1e26; }}

QPushButton#primary {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {BRAND}, stop:1 {BRAND_HI});
    border: none;
    color: white;
    font-weight: bold;
    padding: 9px 18px;
}}
QPushButton#primary:hover {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #7678f5, stop:1 #a78bfa); }}
QPushButton#primary:pressed {{ background: {BRAND}; }}

QPushButton#danger {{ background: #3a1f26; border: 1px solid #7f3a44; color: {RED}; }}
QPushButton#danger:hover {{ background: #4a2730; }}
QPushButton#cyan {{ background: #0e2a33; border: 1px solid #1d4a58; color: {CYAN}; }}
QPushButton#cyan:hover {{ background: #123a47; }}
QPushButton#amber {{ background: #332a0e; border: 1px solid #59491a; color: {AMBER}; }}
QPushButton#amber:hover {{ background: #45380f; }}
QPushButton#violet {{ background: #241d3d; border: 1px solid #45356f; color: {VIOLET}; }}
QPushButton#violet:hover {{ background: #2f2650; }}

/* ---- 输入框 ---- */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: #14161c;
    border: 1px solid #3a3f50;
    border-radius: 6px;
    padding: 5px 8px;
    color: {TEXT};
    selection-background-color: {BRAND};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border: 1px solid {BRAND};
}}
QLineEdit:disabled, QSpinBox:disabled, QComboBox:disabled {{ color: #555a66; }}

QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{
    background: {CARD};
    border: 1px solid {CARD_BORDER};
    selection-background-color: {BRAND};
    color: {TEXT};
}}

/* ---- 滑杆 ---- */
QSlider::groove:horizontal {{ height: 6px; background: #2a2d3a; border-radius: 3px; }}
QSlider::handle:horizontal {{
    background: {BRAND};
    width: 16px;
    margin: -6px 0;
    border-radius: 8px;
    border: 2px solid #ffffff;
}}
QSlider::sub-page:horizontal {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {BRAND}, stop:1 {BRAND_HI}); border-radius: 3px; }}
QSlider::groove:vertical {{ width: 6px; background: #2a2d3a; border-radius: 3px; }}
QSlider::handle:vertical {{ background: {BRAND}; height: 16px; margin: 0 -6px; border-radius: 8px; border: 2px solid #ffffff; }}

/* ---- 进度条 ---- */
QProgressBar {{
    background: #14161c;
    border: 1px solid #3a3f50;
    border-radius: 6px;
    text-align: center;
    color: #ffffff;
    height: 18px;
    font-size: 11px;
}}
QProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {BRAND}, stop:1 {BRAND_HI});
    border-radius: 5px;
}}

/* ---- 复选框 ---- */
QCheckBox {{ spacing: 7px; }}
QCheckBox::indicator {{
    width: 16px; height: 16px;
    border: 1px solid #3a3f50; border-radius: 4px; background: #14161c;
}}
QCheckBox::indicator:checked {{ background: {BRAND}; border-color: {BRAND}; }}

/* ---- 日志 / 只读文本框 ---- */
QTextEdit, QPlainTextEdit {{
    background: #0b0d12;
    border: 1px solid {CARD_BORDER};
    border-radius: 8px;
    color: #9ef0a0;
    font-family: {MONO};
    font-size: 12px;
}}

/* ---- 表格 ---- */
QTableWidget {{
    background: #14161c;
    border: 1px solid {CARD_BORDER};
    border-radius: 6px;
    gridline-color: #262a36;
}}
QHeaderView::section {{
    background: #1c1e26;
    color: {TEXT_DIM};
    border: none;
    border-bottom: 1px solid {CARD_BORDER};
    padding: 5px;
}}

/* ---- 列表（标注器框列表等） ---- */
QListWidget, QListView {{
    background: #14161c;
    border: 1px solid {CARD_BORDER};
    border-radius: 6px;
    color: {TEXT};
    outline: none;
}}
QListWidget::item, QListView::item {{ padding: 5px 6px; border-radius: 4px; }}
QListWidget::item:hover, QListView::item:hover {{ background: #232636; }}
QListWidget::item:selected, QListView::item:selected {{
    background: {BRAND};
    color: #ffffff;
}}

/* ---- 数值读值标签（等宽、品牌色高亮） ---- */
QLabel#value {{
    color: {BRAND_HI};
    font-family: {MONO};
    font-size: 13px;
    font-weight: bold;
}}
QLabel#hint {{ color: {TEXT_DIM}; font-size: 11px; }}
QLabel#warn {{ color: {AMBER}; font-size: 11px; }}
QLabel#section {{ color: {TEXT_DIM}; font-weight: bold; }}
QLabel#nnStatus {{ color: {CYAN}; font-family: {MONO}; font-size: 12px; font-weight: bold; }}

/* ---- 滚动条 ---- */
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #2f3340; border-radius: 5px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {BRAND}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; }}
QScrollBar::handle:horizontal {{ background: #2f3340; border-radius: 5px; min-width: 30px; }}

QSplitter::handle {{ background: {CARD_BORDER}; }}
QToolTip {{ background: #262a36; color: {TEXT}; border: 1px solid {CARD_BORDER}; padding: 4px; }}
"""
