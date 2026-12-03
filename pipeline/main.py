
import sys

from PyQt5.QtCore import QObject, QEvent
from PyQt5.QtWidgets import (QApplication, QSlider, QSpinBox, QDoubleSpinBox,
                             QComboBox, QAbstractScrollArea)

from theme import DARK_QSS
from ui_main import MainWindow


class _WheelGuard(QObject):


    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Wheel and isinstance(obj, (QSlider, QSpinBox,
                                                          QDoubleSpinBox, QComboBox)):
            if obj.hasFocus():
                return False

            p = obj.parent()
            while p is not None:
                if isinstance(p, QAbstractScrollArea):
                    bar = p.verticalScrollBar()
                    bar.setValue(bar.value() - ev.angleDelta().y())
                    return True
                p = p.parent()
            return True
        return False


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_QSS)
    app.installEventFilter(_WheelGuard())

    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
