import sys
import os
import json
from PyQt5.QtWidgets import (QApplication, QDialog, QVBoxLayout, QHBoxLayout,
                             QLabel, QCheckBox, QComboBox, QLineEdit, QPushButton,
                             QGroupBox, QFileDialog, QMessageBox, QSpinBox, QDoubleSpinBox,
                             QScrollArea, QWidget)
from PyQt5.QtCore import Qt, QEvent
from PyQt5.QtGui import QFont, QPalette, QColor


class NoWheelSpinBox(QSpinBox):
    """SpinBox that ignores mouse wheel events"""

    def wheelEvent(self, event):
        event.ignore()


class NoWheelDoubleSpinBox(QDoubleSpinBox):
    """DoubleSpinBox that ignores mouse wheel events"""

    def wheelEvent(self, event):
        event.ignore()


class NoWheelComboBox(QComboBox):
    """ComboBox that ignores mouse wheel events"""

    def wheelEvent(self, event):
        event.ignore()


class RuntimeConfig:
    def __init__(self, config_file='./runtime_config.json'):
        self.config_file = config_file

        # Load configuration from the JSON file
        if os.path.exists(config_file):
            try:
                with open(config_file, 'r') as file:
                    self.config = json.load(file)
            except json.JSONDecodeError:
                raise ValueError(f"Invalid JSON format in '{config_file}'.")
        else:
            self.config = {}

        # Set attributes dynamically based on JSON keys
        for key, value in self.config.items():
            setattr(self, key, value)

    def get(self, key, default=None):
        """Retrieve a configuration value with an optional default."""
        return self.config.get(key, default)

    def set(self, key, value):
        """Set a configuration parameter and update the JSON file."""
        self.config[key] = value
        setattr(self, key, value)
        self._save()

    def update(self, new_data: dict):
        """Update multiple configuration parameters and save to file."""
        self.config.update(new_data)
        for key, value in new_data.items():
            setattr(self, key, value)
        self._save()

    def _save(self):
        """Save the current config to the JSON file."""
        with open(self.config_file, 'w') as file:
            json.dump(self.config, file, indent=4)


class SystemSettingsDialog(QDialog):
    def __init__(self, config_file='./runtime_config.json', parent=None):
        super().__init__(parent)
        self.config = RuntimeConfig(config_file)
        self.controls = {}
        self.init_ui()
        self.load_settings()
        self.apply_dark_theme()

    def init_ui(self):
        self.setWindowTitle("System Settings")
        self.setFixedSize(900, 700)

        # Create scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        # Main widget inside scroll area
        main_widget = QWidget()
        main_layout = QVBoxLayout()
        main_layout.setSpacing(20)
        main_layout.setContentsMargins(20, 20, 20, 20)

        # Title
        title_label = QLabel("System Settings")
        title_label.setFont(QFont("Arial", 18, QFont.Bold))
        title_label.setStyleSheet("color: #FFA500; margin-bottom: 10px;")
        main_layout.addWidget(title_label)

        # Network Settings Group
        network_group = self.create_group("Network Settings")
        network_layout = QVBoxLayout()

        # PLC IP Address
        self.controls['PLC_IP_ADDRESS'] = self.create_line_edit("PLC IP Address:", "192.168.82.30")
        network_layout.addLayout(self.controls['PLC_IP_ADDRESS'][0])

        # Default Camera IP
        self.controls['DEFAULT_CAMERA_IP'] = self.create_line_edit("Default Camera IP:", "192.168.82.41")
        network_layout.addLayout(self.controls['DEFAULT_CAMERA_IP'][0])

        # Camera Subnet Mask
        self.controls['CAMERA_SUBNET_MASK'] = self.create_line_edit("Camera Subnet Mask:", "255.255.255.0")
        network_layout.addLayout(self.controls['CAMERA_SUBNET_MASK'][0])

        network_group.setLayout(network_layout)
        main_layout.addWidget(network_group)

        # Application Settings Group
        app_group = self.create_group("Application Settings")
        app_layout = QVBoxLayout()

        # Software Title
        self.controls['SOFTWARE_TITLE'] = self.create_line_edit("Software Title:", "LINE 5 OVEN Counter")
        app_layout.addLayout(self.controls['SOFTWARE_TITLE'][0])

        # Debug Mode
        self.controls['DEBUG'] = self.create_checkbox("Debug Mode")
        app_layout.addWidget(self.controls['DEBUG'])

        # Use Video
        self.controls['USE_VIDEO'] = self.create_checkbox("Use Video")
        app_layout.addWidget(self.controls['USE_VIDEO'])

        app_group.setLayout(app_layout)
        main_layout.addWidget(app_group)

        # File Paths Group
        files_group = self.create_group("File Paths")
        files_layout = QVBoxLayout()

        # Test Video Path
        self.controls['TEST_VIDEO'] = self.create_file_path("Test Video Path:", "Select Video File",
                                                            "Video Files (*.mov *.mp4 *.avi)")
        files_layout.addLayout(self.controls['TEST_VIDEO'][0])

        # Weights Path
        self.controls['WEIGHTS'] = self.create_file_path("Weights Path:", "Select Weights File",
                                                         "Weights Files (*.pt *.pth)")
        files_layout.addLayout(self.controls['WEIGHTS'][0])

        files_group.setLayout(files_layout)
        main_layout.addWidget(files_group)

        # YOLO Settings Group
        yolo_group = self.create_group("YOLO Settings")
        yolo_layout = QVBoxLayout()

        # YOLO Version
        self.controls['YOLO_VERSION'] = self.create_combo("YOLO Version:", ["5", "11"])
        yolo_layout.addLayout(self.controls['YOLO_VERSION'][0])

        yolo_group.setLayout(yolo_layout)
        main_layout.addWidget(yolo_group)

        # Camera Settings Group
        camera_group = self.create_group("Camera Settings")
        camera_layout = QVBoxLayout()

        # Camera Width
        self.controls['CAMERA_WIDTH'] = self.create_spinbox("Camera Width:", 320, 4096, 1280)
        camera_layout.addLayout(self.controls['CAMERA_WIDTH'][0])

        # Camera Height
        self.controls['CAMERA_HEIGHT'] = self.create_spinbox("Camera Height:", 240, 2160, 720)
        camera_layout.addLayout(self.controls['CAMERA_HEIGHT'][0])

        # Camera Pixel Format
        self.controls['CAMERA_PIXEL_FORMAT'] = self.create_combo("Camera Pixel Format:",
                                                                 ["BGR8", "RGB8", "MONO8", "YUV422"])
        camera_layout.addLayout(self.controls['CAMERA_PIXEL_FORMAT'][0])

        # Camera Force IP
        self.controls['CAMERA_FORCE_IP'] = self.create_checkbox("Camera Force IP")
        camera_layout.addWidget(self.controls['CAMERA_FORCE_IP'])

        # Camera Exposure Auto
        self.controls['CAMERA_EXPOSURE_AUTO'] = self.create_combo("Camera Exposure Auto:", ["On", "Off", "Once"])
        camera_layout.addLayout(self.controls['CAMERA_EXPOSURE_AUTO'][0])

        # Camera Exposure Time
        self.controls['CAMERA_EXPOSURE_TIME'] = self.create_spinbox("Camera Exposure Time:", 1, 100000, 20000)
        camera_layout.addLayout(self.controls['CAMERA_EXPOSURE_TIME'][0])

        camera_group.setLayout(camera_layout)
        main_layout.addWidget(camera_group)

        # ------------------------------------------------------------------
        # NEW ―-- Measurement / Calibration settings
        # ------------------------------------------------------------------
        calib_group = self.create_group("Measurement Calibration")
        calib_layout = QVBoxLayout()

        # mm per pixel  (step 0.01)
        layout, spin = self.create_double_spinbox(
            "mm per pixel:", 0.01, 10.0, 0.24, 0.01)
        spin.setDecimals(3)  # ← allow up to 3 decimals
        self.controls['MM_PER_PIXEL'] = (layout, spin)
        calib_layout.addLayout(layout)

        # minimum acceptable diameter (mm)  (step 0.5 mm)
        self.controls['MIN_SIZE_MM'] = self.create_double_spinbox(
            "Min size (mm):", 1.0, 100.0, 19.0, 0.5
        )
        calib_layout.addLayout(self.controls['MIN_SIZE_MM'][0])

        # maximum acceptable diameter (mm)  (step 0.5 mm)
        self.controls['MAX_SIZE_MM'] = self.create_double_spinbox(
            "Max size (mm):", 1.0, 100.0, 25.0, 0.5
        )
        calib_layout.addLayout(self.controls['MAX_SIZE_MM'][0])

        calib_group.setLayout(calib_layout)
        main_layout.addWidget(calib_group)

        # ------------------------------------------------------------------
        # Buttons
        button_layout = QHBoxLayout()
        button_layout.addStretch()

        self.save_btn = QPushButton("Save Settings")
        self.save_btn.clicked.connect(self.save_settings)
        self.save_btn.setFixedSize(120, 35)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        self.cancel_btn.setFixedSize(120, 35)

        button_layout.addWidget(self.save_btn)
        button_layout.addWidget(self.cancel_btn)

        main_layout.addStretch()
        main_layout.addLayout(button_layout)

        main_widget.setLayout(main_layout)
        scroll.setWidget(main_widget)

        # Set scroll area as main layout
        dialog_layout = QVBoxLayout()
        dialog_layout.setContentsMargins(0, 0, 0, 0)
        dialog_layout.addWidget(scroll)
        self.setLayout(dialog_layout)

    def create_group(self, title):
        """Create a group box with title"""
        group = QGroupBox()
        return group

    def create_line_edit(self, label_text, placeholder=""):
        """Create a line edit with label"""
        layout = QHBoxLayout()
        label = QLabel(label_text)
        label.setStyleSheet("color: #87CEEB; font-size: 12px;")
        label.setFixedWidth(200)

        line_edit = QLineEdit()
        line_edit.setPlaceholderText(placeholder)

        layout.addWidget(label)
        layout.addWidget(line_edit)

        return (layout, line_edit)

    def create_checkbox(self, label_text):
        """Create a checkbox"""
        checkbox = QCheckBox(label_text)
        checkbox.setStyleSheet("color: #87CEEB; font-size: 12px;")
        return checkbox

    def create_combo(self, label_text, items):
        """Create a combo box with label"""
        layout = QHBoxLayout()
        label = QLabel(label_text)
        label.setStyleSheet("color: #87CEEB; font-size: 12px;")
        label.setFixedWidth(200)

        combo = NoWheelComboBox()
        combo.addItems(items)

        layout.addWidget(label)
        layout.addWidget(combo)

        return (layout, combo)

    def create_spinbox(self, label_text, min_val, max_val, default_val):
        """Create a spin box with label"""
        layout = QHBoxLayout()
        label = QLabel(label_text)
        label.setStyleSheet("color: #87CEEB; font-size: 12px;")
        label.setFixedWidth(200)

        spinbox = NoWheelSpinBox()
        spinbox.setMinimum(min_val)
        spinbox.setMaximum(max_val)
        spinbox.setValue(default_val)

        layout.addWidget(label)
        layout.addWidget(spinbox)

        return (layout, spinbox)

    def create_double_spinbox(self, label_text, min_val, max_val, default_val, step):
        """Create a double spin box with label"""
        layout = QHBoxLayout()
        label = QLabel(label_text)
        label.setStyleSheet("color: #87CEEB; font-size: 12px;")
        label.setFixedWidth(200)

        spinbox = NoWheelDoubleSpinBox()
        spinbox.setMinimum(min_val)
        spinbox.setMaximum(max_val)
        spinbox.setValue(default_val)
        spinbox.setSingleStep(step)
        spinbox.setDecimals(1)

        layout.addWidget(label)
        layout.addWidget(spinbox)

        return (layout, spinbox)

    def create_file_path(self, label_text, dialog_title, file_filter):
        """Create a file path selector with browse button"""
        layout = QHBoxLayout()
        label = QLabel(label_text)
        label.setStyleSheet("color: #87CEEB; font-size: 12px;")
        label.setFixedWidth(200)

        line_edit = QLineEdit()
        browse_btn = QPushButton("...")
        browse_btn.setFixedSize(30, 25)

        def browse_file():
            file_path, _ = QFileDialog.getOpenFileName(self, dialog_title, "", file_filter)
            if file_path:
                line_edit.setText(file_path)

        browse_btn.clicked.connect(browse_file)

        layout.addWidget(label)
        layout.addWidget(line_edit)
        layout.addWidget(browse_btn)

        return (layout, line_edit)

    def apply_dark_theme(self):
        """Apply dark theme to the dialog"""
        self.setStyleSheet("""
            QDialog {
                background-color: #1e1f29;
                color: white;
            }
            QScrollArea {
                background-color: #1e1f29;
                border: none;
            }
            QWidget {
                background-color: #1e1f29;
                color: white;
            }
            QGroupBox {
                border: 1px solid #444444;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
                background-color: #252632;
            }
            QLabel {
                color: white;
            }
            QCheckBox {
                color: #87CEEB;
                spacing: 5px;
                font-size: 12px;
            }
            QCheckBox::indicator {
                width: 13px;
                height: 13px;
            }
            QCheckBox::indicator:unchecked {
                border: 2px solid #cccccc;
                background-color: transparent;
            }
            QCheckBox::indicator:checked {
                border: 2px solid #4a9eff;
                background-color: #4a9eff;
            }
            QComboBox, NoWheelComboBox {
                background-color: #2d2f3f;
                border: 1px solid #555555;
                padding: 5px;
                color: white;
                border-radius: 3px;
                min-height: 20px;
            }
            QComboBox::drop-down, NoWheelComboBox::drop-down {
                border: none;
                width: 20px;
            }
            QComboBox::down-arrow, NoWheelComboBox::down-arrow {
                image: none;
                border-left: 4px solid transparent;
                border-right: 4px solid transparent;
                border-top: 4px solid white;
                margin-right: 5px;
            }
            QComboBox QAbstractItemView, NoWheelComboBox QAbstractItemView {
                background-color: #2d2f3f;
                color: white;
                selection-background-color: #4a9eff;
            }
            QLineEdit {
                background-color: #2d2f3f;
                border: 1px solid #555555;
                padding: 5px;
                color: white;
                border-radius: 3px;
                min-height: 20px;
            }
            QSpinBox, QDoubleSpinBox, NoWheelSpinBox, NoWheelDoubleSpinBox {
                background-color: #2d2f3f;
                border: 1px solid #555555;
                padding: 5px;
                color: white;
                border-radius: 3px;
                min-height: 20px;
            }
            QSpinBox::up-button, QDoubleSpinBox::up-button, NoWheelSpinBox::up-button, NoWheelDoubleSpinBox::up-button {
                background-color: #4a9eff;
                border: none;
                width: 16px;
            }
            QSpinBox::down-button, QDoubleSpinBox::down-button, NoWheelSpinBox::down-button, NoWheelDoubleSpinBox::down-button {
                background-color: #4a9eff;
                border: none;
                width: 16px;
            }
            QPushButton {
                background-color: #4a9eff;
                border: none;
                padding: 8px 16px;
                color: white;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #357abd;
            }
            QPushButton:pressed {
                background-color: #2461a0;
            }
            QScrollBar:vertical {
                background-color: #2d2f3f;
                width: 12px;
                border-radius: 6px;
            }
            QScrollBar::handle:vertical {
                background-color: #4a9eff;
                border-radius: 6px;
                min-height: 20px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
        """)

    def load_settings(self):
        """Load settings from config file"""
        try:
            # Load all settings
            for key, control in self.controls.items():
                value = self.config.get(key)
                if value is not None:
                    if isinstance(control, QCheckBox):
                        control.setChecked(value)
                    elif isinstance(control, tuple):  # Layout with control
                        actual_control = control[1]
                        if isinstance(actual_control, QLineEdit):
                            actual_control.setText(str(value))
                        elif isinstance(actual_control, QComboBox):
                            # Handle YOLO_VERSION specially - convert int to string
                            if key == 'YOLO_VERSION':
                                index = actual_control.findText(str(value))
                            else:
                                index = actual_control.findText(str(value))
                            if index >= 0:
                                actual_control.setCurrentIndex(index)
                        elif isinstance(actual_control,
                                        (QSpinBox, QDoubleSpinBox, NoWheelSpinBox, NoWheelDoubleSpinBox)):
                            actual_control.setValue(value)

        except Exception as e:
            QMessageBox.warning(self, "Warning", f"Error loading settings: {str(e)}")

    def save_settings(self):
        """Save current settings to config file"""
        try:
            # Prepare settings dictionary
            settings = {}

            # Get all values from controls
            for key, control in self.controls.items():
                if isinstance(control, QCheckBox):
                    settings[key] = control.isChecked()
                elif isinstance(control, tuple):  # Layout with control
                    actual_control = control[1]
                    if isinstance(actual_control, QLineEdit):
                        value = actual_control.text()

                        # Validate file paths
                        if key in ['TEST_VIDEO', 'WEIGHTS'] and value.strip():
                            if not os.path.exists(value):
                                QMessageBox.warning(self, "File Not Found",
                                                    f"The file path for {key} does not exist:\n{value}\n\nPlease select a valid file.")
                                return

                        settings[key] = value
                    elif isinstance(actual_control, QComboBox):
                        text_value = actual_control.currentText()

                        # Convert YOLO_VERSION back to integer
                        if key == 'YOLO_VERSION':
                            settings[key] = int(text_value)
                        else:
                            settings[key] = text_value
                    elif isinstance(actual_control, (QSpinBox, QDoubleSpinBox, NoWheelSpinBox, NoWheelDoubleSpinBox)):
                        settings[key] = actual_control.value()

            # Additional validation
            # Ensure YOLO version is valid
            if 'YOLO_VERSION' in settings and settings['YOLO_VERSION'] not in [5, 11]:
                QMessageBox.warning(self, "Invalid YOLO Version",
                                    "YOLO Version must be either 5 or 11.")
                return

            # Update config
            self.config.update(settings)

            QMessageBox.information(self, "Success", "Settings saved successfully!\n"
                                                     "Please restart the application to apply your changes")
            self.accept()

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error saving settings: {str(e)}")


def main():
    app = QApplication(sys.argv)

    # Create and show dialog
    dialog = SystemSettingsDialog()
    result = dialog.exec_()

    if result == QDialog.Accepted:
        print("Settings saved successfully!")
    else:
        print("Settings canceled.")

    sys.exit()


if __name__ == "__main__":
    main()