from PyQt5.QtWidgets import QApplication, QLabel, QWidget, QVBoxLayout
from PyQt5.QtCore import QTimer, Qt

class LEDIndicator(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(30, 30)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("border-radius: 15px; background-color: grey; border: 1px solid black;")

        self.visible = True
        self.status = None

        self.blink_timer = QTimer(self)
        self.blink_timer.timeout.connect(self._toggle_visibility)

    def set_status(self, is_healthy: bool):
        self.status = is_healthy
        if is_healthy:
            self.blink_timer.stop()
            self.setStyleSheet("border-radius: 15px; background-color: green; border: 1px solid black;")
            self.setVisible(True)
        else:
            self.blink_timer.start(1000)
            self.setStyleSheet("border-radius: 15px; background-color: red; border: 1px solid black;")
            self.setVisible(True)

    def _toggle_visibility(self):
        if self.status is False:
            if self.visible:
                self.setStyleSheet("border-radius: 15px; background-color: grey; border: 1px solid black;")
            else:
                self.setStyleSheet("border-radius: 15px; background-color: red; border: 1px solid black;")
            self.visible = not self.visible

class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("30x30 LED Status")

        self.led1 = LEDIndicator()
        self.led2 = LEDIndicator()

        layout = QVBoxLayout()
        layout.addWidget(self.led1)
        layout.addWidget(self.led2)
        self.setLayout(layout)

        # Example use
        self.led1.set_status(True)   # healthy (green)
        self.led2.set_status(False)  # faulty (blinking red)

if __name__ == "__main__":
    import sys
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
