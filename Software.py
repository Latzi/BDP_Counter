# ─── FIRST lines of Software.py – absolutely nothing before this ────
import os, sys, ctypes, msvcrt, atexit, io, pathlib, logging, json, builtins
from logging.handlers import RotatingFileHandler

# --- tell Windows where Lucid’s DLLs live ---------------------------
if getattr(sys, "frozen", False):                         # EXE only
    dll_dir = pathlib.Path(sys.executable).with_name("ArenaRuntime")
    if dll_dir.exists():
        os.add_dll_directory(str(dll_dir))                # Win 10+ API
        os.environ["GENICAM_GENTL64_PATH"] = str(dll_dir) # optional, helps GenTL
# --------------------------------------------------------------------

# ---------- 1. keep Arena happy, even when the camera is missing -----
def _arena_safe_console():
    k32, u32 = ctypes.windll.kernel32, ctypes.windll.user32
    if k32.GetConsoleWindow():            # launched from cmd/PwSh → already safe
        return

    if not k32.AllocConsole():            # ① allocate a real console
        return

    hwnd = k32.GetConsoleWindow()         # ② hide it completely
    SW_HIDE, GWL_EXSTYLE = 0, -20
    WS_EX_APPWINDOW, WS_EX_TOOLWINDOW = 0x40000, 0x80
    u32.ShowWindow(hwnd, SW_HIDE)
    u32.SetWindowLongW(
        hwnd, GWL_EXSTYLE,
        (u32.GetWindowLongW(hwnd, GWL_EXSTYLE) & ~WS_EX_APPWINDOW) | WS_EX_TOOLWINDOW
    )

    nul_fd = os.open(os.devnull, os.O_WRONLY)   # ③ route stdout/stderr to NUL
    for fd in (1, 2):                 # 1 = stdout, 2 = stderr
        os.dup2(nul_fd, fd)
        msvcrt.setmode(fd, os.O_BINARY)
    atexit.register(os.close, nul_fd)

    class _Null(io.TextIOBase):       # Python-level black hole
        def write(self, *_): return 1
        def flush(self):     pass
    sys.stdout = sys.stderr = _Null()

_arena_safe_console()
# --------------------------------------------------------------------

# ---------- 2. rotating logfile (optional, user can disable) ---------
def _log_path(name: str = "software.log") -> pathlib.Path:
    """Return a writable path for the log file."""
    if getattr(sys, "frozen", False):              # running as frozen EXE
        return pathlib.Path(sys.executable).with_name(name)
    else:                                          # running from source
        return pathlib.Path(__file__).with_name(name)

CFG = pathlib.Path(__file__).with_name("runtime_config.json")
cfg = json.loads(CFG.read_text()) if CFG.exists() else {}

WRITE_FILE = bool(cfg.get("log_to_file", True))
if WRITE_FILE:
    log_path = _log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)8s  %(name)s – %(message)s",
        handlers=[RotatingFileHandler(log_path, maxBytes=2 << 20, backupCount=1)],
    )

# helper so       print("something")   never blocks
_orig_print = builtins.print
def safe_print(*args, **kw):
    text = " ".join(map(str, args))
    if sys.stdout and getattr(sys.stdout, "isatty", lambda: False)():
        _orig_print(*args, **kw)                 # running from cmd → show text
    elif WRITE_FILE:
        logging.info(text)                       # double-click → write to log
    # else: discard silently
builtins.print = safe_print
# --------------------------------------------------------------------

if getattr(sys, 'frozen', False):
    base_dir = os.path.dirname(sys.executable)
else:
    base_dir = os.path.dirname(__file__)
print("Listing EXE directory:", os.listdir(base_dir))
print("cwd:", os.getcwd())
print("sys.path:", sys.path)
try:
    import arena_camera
    print("arena_camera module loaded from:", getattr(arena_camera, "__file__", "<no __file__>"))
    print("Has ArenaCamera:", hasattr(arena_camera, "ArenaCamera"))
except Exception as e:
    print("arena_camera import ERROR:", e)

# after this you can safely import PyQt, Arena, etc.

import traceback
from PyQt5.Qt import *
from PyQt5 import QtCore, QtGui, QtWidgets
import shared
from shared import AppData
from templates.main import Ui_MainWindow as MainWindow
from XPainter import XPainter
from shared import Tools, CatchException, HistoricColumns, Enums, Cameras, GUI_CONFIG_FILE
import cv2
import threading
import numpy as np
import smtplib
from prediction_model import WrapBreadCounter as DetectionModel, CountingConfig, ModelType
from plc_interface import PLCInterface
import os
import json
import time
from video_cleaner import delete_old_files
from multi_webcam import WebCam
from dialog_terminal import LogClass
from runtime_config import RuntimeConfig
from config_gui import SystemSettingsDialog
import datetime
import PySpin
try:
    from arena_camera import ArenaCamera, ArenaSetup, ArenaDevice
except:
    pass


class PieWrapProduction(QMainWindow, MainWindow):
    _AUTORUN = True

    _CAMERA_TYPE = Cameras.arenaCamera
    _HIGH_TEMPERATURE_ACCEPTED = 55
    _LOW_CONVEYOR_SPEED = 5
    _TEST_VIDEO_STIME = 30
    _DELETE_OLD_FILES = True
    _CLEANING_PERIOD_HOURS = 10
    FRAME_TIME = 100  # in ms
    factor = 1.1
    runtime_config = RuntimeConfig()

    detectionFinished = pyqtSignal(tuple)
    printSignal = pyqtSignal(str, int)
    plcDataSignal = pyqtSignal(float, float, bool)

    def __init__(self, parent=None):
        super(PieWrapProduction, self).__init__(parent)
        #self._gif_refs = []  # NEW – keep QMovie objects alive

        self.setupUi(self)
        icon = QIcon()
        icon.addPixmap(QPixmap(AppData.AppLogo), QIcon.Selected, QIcon.On)
        self.setWindowIcon(icon)
        self.setWindowTitle(self.runtime_config.SOFTWARE_TITLE)

        # Initialize QSettings for storing application preferences
        self.settings = QSettings('9Brains', 'PieWrapProduction')

        # Setup screen-adaptive window sizing
        self.setup_adaptive_window_size()

        # Setup splitter state management
        self.setup_splitter_state_management()

        # Center scrollbars once automatcially
        self._gv_centered = False  # centre graphic_view only once
        self._scroll_centered = False  # has the screenshot just been centred?

        # Restore splitter states after UI is fully loaded
        QTimer.singleShot(100, self.restore_splitter_states)
        self.folder = ""
        self.system_status = 0
        # thread flags

        self.run_test_video = True
        self.run_detection = True
        self.run_camera = True

        #self.setup_gif_image = False
        # Configuration for horizontal wrap counting
        config = CountingConfig(
            iou_threshold=0.45,
            max_detections=500,
            line_thickness=2,
            roi_weight=0.07  # 7% margin from edges
        )

        self.model = DetectionModel(self.runtime_config.WEIGHTS,
                                    config=config,
                                    debug=self.runtime_config.DEBUG,
                                    model_type=self._number_to_version(self.runtime_config.YOLO_VERSION))
        self.model.MM_PER_PIXEL = self.runtime_config.MM_PER_PIXEL
        self.model.MIN_SIZE_MM = self.runtime_config.MIN_SIZE_MM
        self.model.MAX_SIZE_MM = self.runtime_config.MAX_SIZE_MM
        self._set_header(self.runtime_config.SOFTWARE_TITLE)
        self.detections = {}

        self.heart_beat = QTimer()
        self.heart_beat.timeout.connect(self.send_beat)

        self.one_sec_timer = QTimer()
        self.one_sec_timer.timeout.connect(self.one_sec_tasks)

        self.software_email = None
        self.software_pwd = None
        self.reporting_email = None
        self.email_sent = 0
        self.system_started = False

        self.isDetecting = False

        self._scene = QGraphicsScene(self)
        self.graphic_view.setScene(self._scene)
        self.graphic_view_scale = None
        self._painter = XPainter()
        self._painter.setTool(Tools.Rectangle)
        self._scene.addWidget(self._painter)

        self.video_frames = []

        self.camera = None
        self._project_loaded = False
        self._actual_index = 0
        self.terminal = None
        self.video_frame = None
        self._last_screenshot = None
        self.pies_count = 0

        #self._screenshot_label = QLabel()
        # make screenshot label a child of the thumbnails frame so it never pops up
        self._screenshot_label = QLabel(parent=self.thumbnails)
        self._screenshot_label.setWindowFlags(Qt.Widget)  # ← force it to stay embedded
        self.thumbnails_layout.addWidget(self._screenshot_label)
        self._last_screenshot_path = None  # Track last path shown
        #label to revert to

        self.conf_threshold_value = 0.25
        self.line_thickness_value = 4
        self.eval_duration = 0
        self.cleaning_timer = QTimer()

        self.release_predictor = True
        self._setup_table_settings()
        self._init_signals()
        self._load_log()
        self._show_labels = self.show_label.isChecked()  # NEW LINE
        self._prevent_wheel()
        self.camera_diagnose = Enums.cCameraOk

        self.get_email_data()

        self.control_interface = PLCInterface()
        #self._show_labels = True  # will be updated every time we leave Settings
        #  keyboard shortcut
        QShortcut(
            QKeySequence(QKeySequence.ZoomIn),
            self.graphic_view,
            context=Qt.WidgetShortcut,
            activated=self.zoom_in,
        )

        QShortcut(
            QKeySequence(QKeySequence.ZoomOut),
            self.graphic_view,
            context=Qt.WidgetShortcut,
            activated=self.zoom_out,
        )

        self.historic.setEditTriggers(QTableWidget.NoEditTriggers)
        if self._DELETE_OLD_FILES:
            self.delete_expired_files()
            self.cleaning_timer.start(1000*3600*self._CLEANING_PERIOD_HOURS)

        self._update_thread = threading.Thread(target=self._update_frame)
        self._update_thread.daemon = True
        self._update_thread.start()

        if self._AUTORUN:
            self._start_system()

    def setup_adaptive_window_size(self):
        """Setup window size based on screen dimensions"""
        # Get the screen the window is on (or primary screen if not shown yet)
        screen = QApplication.primaryScreen()

        # Get available geometry (excludes taskbar/dock)
        available_geometry = screen.availableGeometry()
        screen_width = available_geometry.width()
        screen_height = available_geometry.height()

        # Define size percentages based on screen resolution
        if screen_width <= 1366:  # Small screens (laptops, old monitors)
            width_percentage = 0.90  # Use 90% of screen width
            height_percentage = 0.85  # Use 85% of screen height
        elif screen_width <= 1920:  # Medium screens (Full HD)
            width_percentage = 0.80  # Use 80% of screen width
            height_percentage = 0.80  # Use 80% of screen height
        else:  # Large screens (2K, 4K, etc.)
            width_percentage = 0.70  # Use 70% of screen width
            height_percentage = 0.75  # Use 75% of screen height

        # Calculate window size
        window_width = int(screen_width * width_percentage)
        window_height = int(screen_height * height_percentage)

        # Set maximum size to prevent window from being larger than screen
        self.setMaximumSize(screen_width, screen_height)

        # Check if we have saved geometry
        saved_geometry = self.settings.value('geometry')
        if saved_geometry:
            # Validate saved geometry fits current screen
            saved_rect = QRect()
            saved_rect = self.geometry()  # Get current geometry
            self.restoreGeometry(saved_geometry)

            # Check if restored window fits in current screen
            if not available_geometry.contains(self.geometry()):
                # Window doesn't fit, resize and center it
                self.resize(window_width, window_height)
                self.center_window()
        else:
            # No saved geometry, set initial size
            self.resize(window_width, window_height)
            self.center_window()

        # Set minimum size to ensure usability
        min_width = min(800, int(screen_width * 0.5))
        min_height = min(600, int(screen_height * 0.5))
        self.setMinimumSize(min_width, min_height)

    def center_window(self):
        """Center the window on the current screen"""
        # Get the screen geometry
        screen = QApplication.primaryScreen()
        screen_geometry = screen.availableGeometry()

        # Calculate center position
        x = (screen_geometry.width() - self.width()) // 2 + screen_geometry.x()
        y = (screen_geometry.height() - self.height()) // 2 + screen_geometry.y()

        # Move window to center
        self.move(x, y)

    def _center_graphic_view(self):
        """Move both scroll-bars so the scene sits in the middle."""
        gv = self.graphic_view
        hbar, vbar = gv.horizontalScrollBar(), gv.verticalScrollBar()

        hbar.setValue((hbar.maximum() + hbar.minimum()) // 2)
        vbar.setValue((vbar.maximum() + vbar.minimum()) // 2)

    def handle_screen_change(self):
        """Handle when window is moved to different screen"""
        # Get current screen
        current_screen = self.screen()
        if current_screen:
            available_geometry = current_screen.availableGeometry()

            # Check if window is larger than new screen
            if (self.width() > available_geometry.width() or
                    self.height() > available_geometry.height()):
                # Resize to fit new screen
                new_width = min(self.width(), int(available_geometry.width() * 0.9))
                new_height = min(self.height(), int(available_geometry.height() * 0.9))
                self.resize(new_width, new_height)

                # Ensure window is visible
                self.ensure_window_visible()

    def ensure_window_visible(self):
        """Ensure window is fully visible on screen"""
        screen = self.screen()
        if screen:
            available_geometry = screen.availableGeometry()
            window_geometry = self.geometry()

            # Adjust position if window is outside screen bounds
            x = window_geometry.x()
            y = window_geometry.y()

            # Check right edge
            if x + window_geometry.width() > available_geometry.right():
                x = available_geometry.right() - window_geometry.width()

            # Check bottom edge
            if y + window_geometry.height() > available_geometry.bottom():
                y = available_geometry.bottom() - window_geometry.height()

            # Check left edge
            if x < available_geometry.left():
                x = available_geometry.left()

            # Check top edge
            if y < available_geometry.top():
                y = available_geometry.top()

            # Move window if needed
            if x != window_geometry.x() or y != window_geometry.y():
                self.move(x, y)

    def setup_splitter_state_management(self):
        """Connect splitter movement signals to save their states"""
        # Connect each splitter's splitterMoved signal to save state
        if hasattr(self, 'splitter_2'):
            self.splitter_2.splitterMoved.connect(lambda: self.save_splitter_state('splitter_2'))

        if hasattr(self, 'splitter_3'):
            self.splitter_3.splitterMoved.connect(lambda: self.save_splitter_state('splitter_3'))

        if hasattr(self, 'splitter'):
            self.splitter.splitterMoved.connect(lambda: self.save_splitter_state('splitter'))

    def save_splitter_state(self, splitter_name):
        """Save the state of a specific splitter"""
        splitter = getattr(self, splitter_name, None)
        if splitter:
            # Save the splitter state as bytes
            state = splitter.saveState()
            self.settings.setValue(f'splitters/{splitter_name}/state', state)

            # Also save the sizes as a list for debugging/backup
            sizes = splitter.sizes()
            self.settings.setValue(f'splitters/{splitter_name}/sizes', sizes)

    def restore_splitter_states(self):
        """Restore all splitter states from settings"""
        # List of splitter names to restore
        splitter_names = ['splitter_2', 'splitter_3', 'splitter']

        for splitter_name in splitter_names:
            splitter = getattr(self, splitter_name, None)
            if splitter:
                # Try to restore from saved state first
                state = self.settings.value(f'splitters/{splitter_name}/state')
                if state:
                    splitter.restoreState(state)
                else:
                    # If no state saved, try to restore from sizes
                    sizes = self.settings.value(f'splitters/{splitter_name}/sizes')
                    if sizes:
                        # Convert to list of integers
                        sizes = [int(s) for s in sizes]
                        splitter.setSizes(sizes)

    def save_all_splitter_states(self):
        """Save all splitter states - useful to call before closing"""
        self.save_splitter_state('splitter_2')
        self.save_splitter_state('splitter_3')
        self.save_splitter_state('splitter')

    def closeEvent(self, event):
        """Save splitter states when closing the application"""
        self.save_all_splitter_states()
        # Also save window geometry
        self.settings.setValue('geometry', self.saveGeometry())
        self.settings.setValue('windowState', self.saveState())
        super().closeEvent(event)

    def showEvent(self, event):
        """Restore window geometry when showing the application"""
        super().showEvent(event)
        # Restore window geometry if available
        geometry = self.settings.value('geometry')
        if geometry:
            self.restoreGeometry(geometry)

        window_state = self.settings.value('windowState')
        if window_state:
            self.restoreState(window_state)

    def open_settings_page(self):
        in_main = (self.stackedWidget.currentWidget() == self.MainPage)

        if in_main:  # → go to Settings
            self.stackedWidget.setCurrentWidget(self.SettingsPage)
            self.open_settings_btn.setText("Back")
        else:  # ← leaving Settings
            # remember the radio-button choice **once**
            self._show_labels = self.show_label.isChecked()

            self.stackedWidget.setCurrentWidget(self.MainPage)
            self.open_settings_btn.setText("Settings")

            # force an immediate repaint so the change is visible at once
            self.update_detections(self.detections)

    def _number_to_version(self, version_num: int) -> ModelType:
        """Convert version number to YOLOVersion enum."""
        version_map = {
            5: ModelType.YOLOV5,
            11: ModelType.YOLOV11,
        }
        return version_map.get(version_num, ModelType.YOLOV11)


    def _set_header(self, title):
        text = f"""
        <html>
            <head/>
            <body><p>
                <span style=" font-size:22pt; color:#f0c368;">
                {title}
                </span></p>
            </body>
        </html>
        """
        self.software_title.setText(text)

    def _reset_counters(self):
        res = QMessageBox.information(self, "Reset Counters", "Are you sure to proceed with the reset ?.",
                                      QMessageBox.Yes| QMessageBox.No, QMessageBox.No)
        if res == QMessageBox.Yes:
            self.pies_count = 0

    def _reset_counters_plc(self):
        self.pies_count = 0

    def path_double_clicked(self, row, col):
        if col == HistoricColumns.ScreenShot:
            item = self.historic.item(row, col)
            path = item.text()
            if os.path.exists(path):
                os.startfile(path)

    def _print(self, text, text_class):
        if text != "":
            pass

    def save_data(self):
        conf_threshold = self.conf_threshold.value()
        line_thickness = self.line_thickness.value()

        show_label = self.show_label.isChecked()
        save_image = self.save_image.isChecked()

        cleaning_days_threshold = self.cleaning_days_threshold.value()
        workspace = self.screenshot_path.text()

        send_email = self.send_email_config.isChecked()

        line_speed = self.line_speed_low_level.value()
        temperature_level = self.temperature_alert_level.value()

        self._save_log((conf_threshold, line_thickness, show_label, save_image, cleaning_days_threshold,
                        workspace, send_email, line_speed, temperature_level))

    def _save_log(self, data):
        try:
            conf_threshold, line_thickness, show_label, save_img, cleaning_days_threshold, workspace, send_email\
                , line_speed, temperature_level = data

            j_data = {
                "conf_threshold": conf_threshold,
                "line_thickness": line_thickness,
                "show_label": show_label,
                "save_img": save_img,
                "clean_days": cleaning_days_threshold,
                "workspace": workspace,
                "send_email": send_email,
                "pies_count": self.pies_count,
                "line_speed": line_speed,
                "temperature_level": temperature_level,
                "scale": self.graphic_view_scale
            }

            with open(GUI_CONFIG_FILE, 'w') as file:
                json.dump(j_data, file)
        except:
            pass

    def _get_actual_folder(self):
        folder = self.screenshot_path.text()
        if os.path.exists(folder):
            return folder
        else:
            folder = os.getcwd()
            return folder

    def _load_log(self):
        if os.path.exists(GUI_CONFIG_FILE):
            try:
                with open(GUI_CONFIG_FILE, 'r') as file:
                    data = json.load(file)
                    if data["show_label"] is True:
                        self.show_label.setChecked(True)
                    else:
                        self.hide_label.setChecked(True)

                    self.cleaning_days_threshold.setValue(data["clean_days"])
                    if os.path.exists(data["workspace"]):
                        self.screenshot_path.setText(data["workspace"])
                        self.folder = data['workspace']
                    else:
                        self.folder = shared.SCREENSHOT_FOLDER
                        self.screenshot_path.setText(self.folder)

                    self._init_val_sliders(thick=data["line_thickness"], init_threshold=data["conf_threshold"])
                    self.send_email_config.setChecked(True if data['send_email'] else False)
                    self.pies_count = data["pies_count"]
                    self.line_speed_low_level.setValue(data["line_speed"])
                    self.temperature_alert_level.setValue(data["temperature_level"])
                    self.save_image.setChecked(data["save_img"])
                    self.graphic_view_scale = data["scale"]
                    self._load_scale()
            except:
                self._init_params()
        else:
            self._init_params()

    def _load_scale(self):
        if self.graphic_view_scale is not None and isinstance(self.graphic_view_scale, float):
            tr = QTransform()
            tr.scale(self.graphic_view_scale, self.graphic_view_scale)
            self.graphic_view.setTransform(tr)

    def _prevent_wheel(self):
        self.conf_threshold.installEventFilter(self)
        self.line_thickness.installEventFilter(self)
        self.cleaning_days_threshold.installEventFilter(self)
        self.temperature_alert_level.installEventFilter(self)
        self.line_speed_low_level.installEventFilter(self)

    def _temperature_alert_level_changed(self, value):
        self._HIGH_TEMPERATURE_ACCEPTED = value

    def _line_speed_low_level_changed(self, value):
        self._LOW_CONVEYOR_SPEED = value

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Wheel and (isinstance(obj, QSpinBox)
                                             or isinstance(obj, QSlider)
                                             or isinstance(obj, QDoubleSpinBox)):
            return True  # ignore the event
        return super().eventFilter(obj, event)

    def get_email_data(self):
        with open("./email_config.json") as fp:
            data = json.load(fp)

        self.reporting_email = data["reportingEmail"]
        self.software_email = data["softwareEmail"]
        self.software_pwd = data["softwarePwd"]

    def delete_expired_files(self):
        folder = self.screenshot_path.text()
        if os.path.exists(folder):
            path = os.path.realpath(folder)
            delete_old_files(path, self.cleaning_days_threshold.value())

    def start_periodic_file_deletion(self):
        thread = threading.Thread(target=self._async_delete_expired_files, args=
                                  [
                                      self.screenshot_path.text(),
                                      self.cleaning_days_threshold.value()
                                  ])
        thread.daemon = True
        thread.start()

    def _async_delete_expired_files(self, path, days):
        if os.path.exists(path):
            path = os.path.realpath(path)
            delete_old_files(path, days)

    def one_sec_tasks(self):
        if self._painter is not None:
            self._painter.one_sec_task()

        self.control_interface.manage_coming_heart_beat()
        self.report_system_status()

    def open_screenshots_folder(self):
        folder = self.screenshot_path.text()
        if os.path.exists(folder):
            path = os.path.realpath(folder)
            os.startfile(path)

    def report_system_status(self):
        system_text = "OK."
        has_error = False

        self.camera_status_led.set_status(True)
        self.plc_status_led.set_status(True)

        if (self.system_status & Enums.cSystemStatus_PlcError) != 0x00:
            system_text = "PLC NOT OK."
            self.plc_status_led.set_status(False)
            has_error = True
        if (self.system_status & Enums.cSystemStatus_CameraError) != 0x00:
            system_text = "CAMERA NOT OK."
            has_error = True
            self.camera_status_led.set_status(False)

        self.system_val.setText(self._plc_data_text("System", system_text, "", has_error))
        self.printSignal.emit(f"System Status : {system_text}", LogClass.systemStatus)

        self.Eval_time.setText(f"System Performance : {round(self.eval_duration * 1000, 2)} ms")
        self.products_count.setText(f"Total Pies : {self.pies_count} Unit")

    def send_beat(self):
        self._notify_plc(Enums.cNotifyCameraStatus, self.camera_diagnose)
        self.control_interface.heart_beat()

    def email_sender(self, content):
        if self.send_email_config.isChecked():
            if self.reporting_email and self.software_email and self.software_pwd:
                text = f"{self.runtime_config.SOFTWARE_TITLE} error message,\r\n\r\n" \
                       f"{content}\r\n\r\n" \
                       f"Cordially\r\n" \
                       f"9Brain Team.\r\n" \
                       f"Best Regards."

                self.printSignal.emit(f"sending : {text}", LogClass.emailStatus)
                try:
                    receiver_list = [reporting_email.strip().replace("\n", "").replace("\r", "")
                                     for reporting_email in self.reporting_email]

                    receiver = ", ".join(receiver_list)
                    sender = self.software_email.strip().replace("\n", "").replace("\r", "")
                    title = "Intelligent Report - Station Failure "
                    message = text
                    mail = smtplib.SMTP('smtp.gmail.com', 587)
                    mail.ehlo()
                    mail.starttls()
                    mail.login(sender, self.software_pwd)
                    header = "To: " + receiver + "\r\n" + "From: " \
                             + sender + '\r\n' + "Subject : " + title + "\r\n\r\n"
                    content = header + message
                    content = content.encode('utf8')
                    mail.sendmail(sender, receiver_list, content)
                    mail.close()
                    self.printSignal.emit("Email Sent Successfully !", LogClass.emailStatus)
                except:
                    self.printSignal.emit("Problem Email couldn't be sent", LogClass.emailStatus)
            else:
                self.printSignal.emit("Email not specified", LogClass.emailStatus)

            self.printSignal.emit("finishing process", LogClass.emailStatus)

    def _init_params(self):
        self.show_label.setChecked(True)
        self.save_image.setChecked(True)
        self.folder = os.getcwd()
        self.screenshot_path.setText(self.folder)
        self.send_email_config.setChecked(True)
        self.cleaning_days_threshold.setValue(14)
        self._init_val_sliders()

    def _init_val_sliders(self, init_threshold=50, thick=50):
        self.conf_threshold.setValue(init_threshold)
        self.line_thickness.setValue(thick)

    def _manage_threshold(self, value):
        max_th = 0.95
        min_th = 0.25

        rvalue = min_th + (value * (max_th - min_th) / 100)
        self.conf_threshold_disp.setText(str(round(rvalue, 2)))
        self.conf_threshold_value = rvalue

    def _manage_line_thickness(self, value):
        max_thick = 5
        min_thick = 1

        rvalue = min_thick + (value * (max_thick - min_thick) / 100)
        self.line_thickness_disp.setText(str(round(rvalue, 2)))
        self.line_thickness_value = rvalue

    def _notify_plc(self, notification, data):
        if self.control_interface is not None:
            if notification == Enums.cNotifyCameraStatus:
                self.control_interface.read_camera_status(data)

    def _init_signals(self):
        self.start_btn.clicked.connect(self._start_system)
        self.detectionFinished.connect(self._on_detection)
        self.conf_threshold.valueChanged.connect(self._manage_threshold)
        self.line_thickness.valueChanged.connect(self._manage_line_thickness)
        self.stop_btn.clicked.connect(self.close_system)
        self.select_screenshot_path.clicked.connect(self._define_screenshot_path)
        self.open_folder.clicked.connect(self.open_screenshots_folder)
        self.printSignal.connect(self._print)
        self.historic.cellDoubleClicked.connect(self.path_double_clicked)
        self.reset_counters.clicked.connect(self._reset_counters)
        self.reset_counters_2.clicked.connect(self._reset_counters)
        self.temperature_alert_level.valueChanged.connect(self._temperature_alert_level_changed)
        self.line_speed_low_level.valueChanged.connect(self._line_speed_low_level_changed)
        self.cleaning_timer.timeout.connect(self.start_periodic_file_deletion)
        self.plcDataSignal.connect(self.display_plc_data)
        self.open_settings_btn.clicked.connect(self.open_settings_page)
        self.open_runtime_config.clicked.connect(self.open_settings)

    def display_plc_data(self, temperature, speed, tray_available):
        self.speed_val.setText(
            self._plc_data_text("Speed", speed, "/Hr", speed < self._LOW_CONVEYOR_SPEED))
        self.temperature_val.setText(
            self._plc_data_text("Temperature", temperature, "°C", temperature > self._HIGH_TEMPERATURE_ACCEPTED))

        status = "Evaluating ..." if tray_available else "Idle"

        self.status_val.setText(self._plc_data_text("Status", status, "", not tray_available))

    def _plc_data_text(self, title, value, unit, is_bad):
        color = "red" if is_bad else "green"

        return (f'<html><head/>'
                f'<body><p><span style=" font-size:14pt;">'
                f'{title} : </span><span style=" font-size:14pt; color:{color};">{value} {unit}</span></p>'
                f'</body></html>')

    def open_settings(self):
        settings_dialog = SystemSettingsDialog('./runtime_config.json', self)
        result = settings_dialog.exec_()

        if result == SystemSettingsDialog.Accepted:
            # Settings were saved - reload your app settings
            self.reload_app_settings()

    def reload_app_settings(self):
        self.runtime_config = RuntimeConfig()

    def _predict(self):

        if self.video_frame is not None:
            img = self.video_frame

            hardware_trigger = self.control_interface.is_triggered()
            res, NewCount, counts, screenShot = self.model.count_wraps(img,
                                                           conf_threshold=self.conf_threshold_value,
                                                           take_screenshot=self.save_image.isChecked(),
                                                           screenshot_folder=self._get_actual_folder(),
                                                           hardware_trigger=hardware_trigger)
            self.detections = res
            if NewCount:
                self.release_predictor = True
                self.control_interface.reset_trigger()
                self._add_count(counts)
                self._add_to_archive(counts, screenShot)

                self.control_interface.update_count(self.pies_count)
                self.control_interface.toggle_count()
            else:
                self.control_interface.update_count(self.pies_count)
        else:
            self.detections = {}

    def _setup_table_settings(self):
        header = self.historic.horizontalHeader()

        # ── 1.  Let Qt auto-size columns ONCE ───────────────────────────────
        for col in range(self.historic.columnCount() - 1):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)

        header.setSectionResizeMode(self.historic.columnCount() - 1,
                                    QHeaderView.Stretch)

        # ── 2.  Give the user fine-grained column control afterwards ───────
        QTimer.singleShot(0, lambda h=header: [
            h.setSectionResizeMode(i, QHeaderView.Interactive)
            for i in range(self.historic.columnCount())
        ])
        header.setDefaultSectionSize(120)  # sensible default width

        # ── 3.  Make the table shrink to ONE row but never collapse ────────
        vheader = self.historic.verticalHeader()
        vheader.setSectionResizeMode(QHeaderView.Fixed)  # rows = fixed px
        vheader.setDefaultSectionSize(18)  # normal row height
        vheader.setMinimumSectionSize(12)  # when squeezed

        min_h = header.height() + vheader.defaultSectionSize() + 2  # ≈ 1 row
        self.historic.setMinimumHeight(min_h)

        # keep table from collapsing inside its vertical splitter
        #self.splitter_2.setCollapsible(self.splitter_2.indexOf(self.frame_2), False)

        # (anything you already had after that)
        self.display_plc_data(0, 0, False)

    def _add_to_archive(self, counts, path):
        self.historic.insertRow(0)
        date = datetime.datetime.now()
        self.historic.setItem(0, HistoricColumns.Time, QTableWidgetItem(str(date)))
        self.historic.setItem(0, HistoricColumns.Total, QTableWidgetItem(str(counts.total)))
        path_item = QTableWidgetItem(str(path) if path is not None else "-")
        path_item.setForeground(QColor(0, 0, 255))
        self.historic.setItem(0, HistoricColumns.ScreenShot, path_item)
        self._last_screenshot = path

    def set_image_to_label(self, label: QLabel, image_path: str):
        try:
            if os.path.exists(image_path):
                pixmap = QPixmap(image_path).scaledToHeight(int(self.frame_9.height() * 0.95))
                if not pixmap.isNull():
                    label.setPixmap(pixmap)
                else:
                    label.clear()
            else:
                label.clear()
        except Exception as e:
            label.clear()
            print(f"Error loading screenshot: {e}")

    def _add_count(self, counts):
        self.pies_count += counts.total

    def _start_system(self):
        self.control_interface.start_listening()

        self.heart_beat.start(1000)
        self.one_sec_timer.start(1000)

        if self.runtime_config.USE_VIDEO:
            self.video_thread = threading.Thread(target=self._read_video)
            self.video_thread.daemon = True
            self.video_thread.start()
        else:
            self.video_thread = threading.Thread(target=self._read_camera)
            self.video_thread.daemon = True
            self.video_thread.start()

        self.start_btn.setEnabled(False)
        self.start_btn.setText("Started")
        self.start_btn.setStyleSheet("background-color: green;" "color: orange;")
        self.system_started = True

    def close_system(self):
        self.save_data()
        if self.control_interface is not None:
            self.control_interface.terminate()

        self.run_camera = False
        self.run_detection = False
        self.run_test_video = False

        if self.camera is not None:
            self.camera.close()

        self.close()

    def get_max_confidence(self, detections):
        confidences = []
        for detection in detections.keys():
            confidences.append(detections[detection][0][1])

        if confidences:
            return max(confidences)
        else:
            return None

    def closeEvent(self, event):
        event.accept()
        self.close_system()

    @CatchException
    def _update_frame(self):

        while self.run_detection:

            # display data in panel.
            self.plcDataSignal.emit(
                round(self.control_interface.temperature_value, 2),
                round(self.control_interface.line_speed, 2),
                self.control_interface.tray_available)

            if self.control_interface.temperature_value > self._HIGH_TEMPERATURE_ACCEPTED:
                self.system_status |= Enums.cSystemStatus_HighTemperature
            else:
                self.system_status &= ~Enums.cSystemStatus_HighTemperature

            if self.control_interface.tray_available:
                self.system_status |= Enums.cSystemStatus_TriggerOn
            else:
                self.system_status &= ~Enums.cSystemStatus_TriggerOn

            if self.control_interface.system_ok():
                self.email_sent &= ~Enums.cSystemStatus_PlcError
                self.system_status &= ~Enums.cSystemStatus_PlcError

            else:
                self.system_status |= Enums.cSystemStatus_PlcError

                if (self.email_sent & Enums.cSystemStatus_PlcError) == 0x00:
                    self.email_sender("Your Controller is not responding, please check wiring or network.")

                self.email_sent |= Enums.cSystemStatus_PlcError

            if self.camera_diagnose == Enums.cCameraOk:
                self.system_status &= ~Enums.cSystemStatus_CameraError

                self.email_sent &= ~Enums.cSystemStatus_CameraError
            else:
                self.system_status |= Enums.cSystemStatus_CameraError

                if (self.email_sent & Enums.cSystemStatus_CameraError) == 0x00:
                    self.email_sender("Your Camera is not responding, please check wiring or network.")

                self.email_sent |= Enums.cSystemStatus_CameraError

            if self.control_interface.reset_counters:
                self._reset_counters_plc()
                self.control_interface.reset_counters = False

            if (self.video_frame is not None) and (self.camera_diagnose == Enums.cCameraOk):
                img = self.video_frame.copy()

                if self.control_interface.tray_available:
                    self.release_predictor = False

                if (self.control_interface.system_operating and not self.release_predictor) or self.runtime_config.DEBUG:
                    execution_time = time.time()

                    if self.camera_diagnose == Enums.cCameraOk:
                        self._predict()

                    finish_time = time.time()
                    eval_duration = finish_time - execution_time

                    self.eval_duration = eval_duration

                    self.control_interface.eval_time = round(self.eval_duration * 1000, 2)
                    self.detectionFinished.emit((img, self.detections))
                else:
                    self.detections = {}
                    self.detectionFinished.emit((img, {}))
                    time.sleep(.03)

            elif self.camera_diagnose != Enums.cCameraOk:
                self.detectionFinished.emit((self.video_frame, {}))
                time.sleep(.1)

    def _on_detection(self, data):
        #self._delete_all_thumbnails()
        #self._reset_thumbnail_counter()
        #self._idle_label = None
        #self._idle_movie = None
        image, detection = data
        if image is not None:
            self._update_detection_thumbnail(img=image, boxes=self._get_positive_detection(detection))
            self.update_image(image)
            self.update_detections(detection)
        else:
            self.set_camera_not_found_image()

    def _show_idle_gif(self):
        if getattr(self, "_idle_label", None):  # already running
            return

        gif_path = "assets/idle1.gif"
        if not QtCore.QFile.exists(gif_path):
            return

        self._idle_movie = QtGui.QMovie(gif_path, parent=self)
        target_h = int(self.frame_9.height() * 0.9)
        self._idle_movie.setScaledSize(QtCore.QSize(target_h, target_h))

        #self._idle_label = QtWidgets.QLabel()
        # parent to thumbnails frame
        self._idle_label = QtWidgets.QLabel(parent=self.thumbnails)
        self._idle_label.setWindowFlags(Qt.Widget)  # ← stay inside thumbnails
        self._idle_label.setMovie(self._idle_movie)
        self._idle_label.setFixedSize(target_h, target_h)
        self._idle_label.setScaledContents(True)
        self._idle_movie.start()

        self.thumbnails_layout.addWidget(self._idle_label)

    def _clear_thumbnail_widgets(self):
        """Remove every thumbnail widget except idle-GIF and screenshot label."""
        layout = self.thumbnails_layout
        idle_lbl = getattr(self, "_idle_label", None)

        for i in reversed(range(layout.count())):
            item = layout.itemAt(i)
            w = item.widget()
            if w is None or w in (idle_lbl, self._screenshot_label):
                continue

            layout.removeWidget(w)
            w.hide()  # <-- hide immediately
            w.deleteLater()  # <-- safe deferred delete
            #  <<< NO  setParent(None)  >>>

        self._thumbnail_count = 0

    def _hide_idle_gif(self):
        if getattr(self, "_idle_label", None):
            self.thumbnails_layout.removeWidget(self._idle_label)
            self._idle_label.deleteLater()
            self._idle_label = None
            self._idle_movie.stop()
            self._idle_movie = None

    def _update_detection_thumbnail(self, img, boxes):
        """
        Refresh the thumbnail panel:
          • detections  → blue-framed thumbs
          • last shot   → full screenshot
          • nothing     → idle GIF
        Scroll-bars are centred once for each new screenshot.
        """
        self.thumbnails.setUpdatesEnabled(False)  # ① freeze repaints
        try:
            # ───────────────────────────────────────────────────────── detections
            if boxes:
                self._scroll_centered = False  # new content → re-centre next time
                self._hide_idle_gif()
                self._clear_thumbnail_widgets()

                for (x0, y0, x1, y1) in boxes:
                    thumb = img[y0:y1, x0:x1].copy()
                    cv2.rectangle(thumb, (0, 0),
                                  (thumb.shape[1] - 1, thumb.shape[0] - 1),
                                  (255, 0, 0), 2)
                    qt_thumb = self.convert_cv_qt(thumb).scaledToHeight(75)
                    self._make_thumbnail(qt_thumb)

                self._screenshot_label.hide()
                self._last_screenshot_path = None

            # ─────────────────────────────────────────────────────── screenshot
            elif self._last_screenshot and os.path.exists(self._last_screenshot):
                self._hide_idle_gif()
                self._clear_thumbnail_widgets()

                # load pixmap only when path changes
                if self._last_screenshot != self._last_screenshot_path:
                    self.set_image_to_label(self._screenshot_label,
                                            self._last_screenshot)
                    self._last_screenshot_path = self._last_screenshot
                    self._scroll_centered = False  # need centring now

                self._screenshot_label.show()

                # centre scrollbars **once**
                if not self._scroll_centered:
                    QtCore.QTimer.singleShot(
                        0,
                        lambda: (
                            self.scrollArea_2.verticalScrollBar().setValue(
                                (self.scrollArea_2.verticalScrollBar().maximum() +
                                 self.scrollArea_2.verticalScrollBar().minimum()) // 2),
                            self.scrollArea_2.horizontalScrollBar().setValue(
                                (self.scrollArea_2.horizontalScrollBar().maximum() +
                                 self.scrollArea_2.horizontalScrollBar().minimum()) // 2)
                        )
                    )
                    self._scroll_centered = True

            # ─────────────────────────────────────────────────────────── idle GIF
            else:
                self._clear_thumbnail_widgets()
                if getattr(self, "_idle_label", None) is None:
                    self._show_idle_gif()
                self._screenshot_label.hide()

        finally:
            self.thumbnails.setUpdatesEnabled(True)  # ② un-freeze
            self.thumbnails.update()  # force repaint

    def _delete_all_thumbnails(self):
        self._hide_idle_gif()  # ← add this line
        layout = self.thumbnails_layout
        if layout is not None:
            while layout.count():
                item = layout.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.setVisible(False)
                    widget.setParent(None)
                    widget.deleteLater()

        self._thumbnail_count = 0  # ← NEW: reset counter

    def _make_thumbnail(self, pixmap):
        if not hasattr(self, '_thumbnail_count'):
            self._thumbnail_count = 0

        row = self._thumbnail_count // 4
        col = self._thumbnail_count % 4

        label = QLabel(parent=self.thumbnails)
        label.setWindowFlags(Qt.Widget)  # ← key: no floating window
        label.setPixmap(pixmap)
        self.thumbnails_layout.addWidget(label, row, col)

        self._thumbnail_count += 1

    def _reset_thumbnail_counter(self):
        self._thumbnail_count = 0  # Call this whenever you clear or reload the layout

    @pyqtSlot(np.ndarray)
    def update_image(self, cv_img):
        """Updates the image_label with a new opencv image"""
        qt_img = self.convert_cv_qt(cv_img)
        self._painter.setImage(qt_img)
        self._painter.update()
        # ───────── centre GV exactly once ─────────
        if not self._gv_centered:
            QtCore.QTimer.singleShot(  # wait one event-loop tick so Qt
                0, self._center_graphic_view  # has set the scroll-bar ranges
            )
            self._gv_centered = True

    def set_camera_not_found_image(self):
        qpixmap = QPixmap(":/bk/bk/camera_not_found.png").scaled(512, 512)
        self._painter.setImage(qpixmap)
        self._painter.update()

    def update_detections(self, detections):
        #self._painter.setPredBoxParam(int(self.line_thickness_value), self.show_label.isChecked())
        self._painter.setPredBoxParam(int(self.line_thickness_value), self._show_labels)
        self._painter.setDetections(detections)
        self._painter.update()

    def _get_positive_detection(self, detections):
        boxes = []
        for detection in detections.keys():
            if detection == "pie":
                predic_data = detections[detection]
                for sample_data in predic_data:
                    box = sample_data[0]
                    boxes.append(box)

        return boxes

    def convert_cv_qt(self, cv_img):
        """Convert from an opencv image to QPixmap"""
        display_height, display_width, _ = cv_img.shape

        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        p = convert_to_Qt_format.scaled(display_width, display_height, Qt.KeepAspectRatio)
        return QPixmap.fromImage(p)

    @pyqtSlot()
    def zoom_in(self, idx=0):
        scale_tr = QTransform()
        scale_tr.scale(self.factor, self.factor)
        if idx == 0:
            tr = self.graphic_view.transform() * scale_tr
            self.graphic_view.setTransform(tr)
            self.graphic_view_scale = tr.m11()
        else:
            tr = self.graphic_view_2.transform() * scale_tr
            self.graphic_view_2.setTransform(tr)

    @pyqtSlot()
    def zoom_out(self, idx=0):
        try:
            scale_tr = QTransform()
            scale_tr.scale(self.factor, self.factor)

            scale_inverted, invertible = scale_tr.inverted()

            if invertible:
                if idx == 0:
                    tr = self.graphic_view.transform() * scale_inverted
                    self.graphic_view.setTransform(tr)
                    self.graphic_view_scale = tr.m11()
                else:
                    tr = self.graphic_view_2.transform() * scale_inverted
                    self.graphic_view_2.setTransform(tr)

        except Exception as e:
            self.printSignal.emit("Zoom Out Error", LogClass.trapError)

    def _read_camera(self):
        if self._CAMERA_TYPE == Cameras.webCamera:
            self.camera = WebCam(
                cameras_data={
                    "Camera 1": 0,
                },
                manager=self
            )
            self.camera.execute()
        elif self._CAMERA_TYPE == Cameras.pySpinCamera:
            self._flyback_camera()
        elif self._CAMERA_TYPE == Cameras.arenaCamera:
            self.camera = ArenaCamera(
                manager=self,
                setup={
                    ArenaSetup.Width: self.runtime_config.CAMERA_WIDTH,
                    ArenaSetup.Height: self.runtime_config.CAMERA_HEIGHT,
                    ArenaSetup.PixelFormat: self.runtime_config.CAMERA_PIXEL_FORMAT,
                    ArenaSetup.ForceIp: self.runtime_config.CAMERA_FORCE_IP,
                    ArenaSetup.ExposureAuto: self.runtime_config.CAMERA_EXPOSURE_AUTO,
                    ArenaSetup.IP: self.runtime_config.DEFAULT_CAMERA_IP,
                    ArenaSetup.SubMask: self.runtime_config.CAMERA_SUBNET_MASK
                }
            )

            self.camera.execute()

    def _flyback_camera(self):
        while self.run_camera:
            try:

                system = PySpin.System.GetInstance()
                # Get current library version
                version = system.GetLibraryVersion()
                self.printSignal.emit(
                    'Library version: %d.%d.%d.%d' % (version.major, version.minor, version.type, version.build),
                    LogClass.trapError)
                # Retrieve list of cameras from the system
                cam_list = system.GetCameras()
                num_cameras = cam_list.GetSize()
                # conecting to the first available camera
                if num_cameras == 0:
                    # Clear camera list before releasing system
                    cam_list.Clear()

                    # Release system instance
                    system.ReleaseInstance()
                    self.camera_diagnose = Enums.cNoCameraFound
                    self.printSignal.emit('Not enough cameras!, The system Can\'t start.', LogClass.trapError)

                else:
                    cam = cam_list[0]

                    nodemap_tldevice = cam.GetTLDeviceNodeMap()
                    # Initialize camera
                    cam.Init()
                    # Retrieve GenICam nodemap
                    nodemap = cam.GetNodeMap()
                    system_ok = True
                    if cam.PixelFormat.GetAccessMode() == PySpin.RW:
                        cam.PixelFormat.SetValue(PySpin.PixelFormat_BayerBG8)
                        print('Pixel format set to %s...' % cam.PixelFormat.GetCurrentEntry().GetSymbolic())

                    else:
                        print('Pixel format not available...')
                        #result = False
                    node_acquisition_mode = PySpin.CEnumerationPtr(nodemap.GetNode('AcquisitionMode'))
                    if not PySpin.IsAvailable(node_acquisition_mode) or not PySpin.IsWritable(
                            node_acquisition_mode):
                        self.printSignal.emit(
                            'Unable to set acquisition mode to continuous (enum retrieval). Aborting...',
                            LogClass.trapError)
                        system_ok = False
                    node_acquisition_mode_continuous = node_acquisition_mode.GetEntryByName('Continuous')

                    if not PySpin.IsAvailable(node_acquisition_mode_continuous) or not PySpin.IsReadable(
                            node_acquisition_mode_continuous):
                        self.printSignal.emit(
                            'Unable to set acquisition mode to continuous (entry retrieval). Aborting...',
                            LogClass.trapError)
                        system_ok = False

                    # Retrieve integer value from entry node
                    acquisition_mode_continuous = node_acquisition_mode_continuous.GetValue()

                    # Set integer value from entry node as new value of enumeration node
                    node_acquisition_mode.SetIntValue(acquisition_mode_continuous)

                    cam.BeginAcquisition()

                    node_device_serial_number = PySpin.CStringPtr(nodemap_tldevice.GetNode('14467008'))
                    if PySpin.IsAvailable(node_device_serial_number) and PySpin.IsReadable(
                            node_device_serial_number):
                        device_serial_number = node_device_serial_number.GetValue()

                    incomplete_image_counter = 0
                    while system_ok and self.run_camera:
                        try:

                            image_result = cam.GetNextImage(1000)

                            if image_result.IsIncomplete():
                                self.printSignal.emit(
                                    'Image incomplete with image status %d ...' % image_result.GetImageStatus(),
                                    LogClass.trapError)
                                if incomplete_image_counter < 10:
                                    incomplete_image_counter += 1
                                else:
                                    self.camera_diagnose = Enums.cCameraNotWorking
                                    system_ok = False

                            else:

                                incomplete_image_counter = 0

                                width = image_result.GetWidth()
                                height = image_result.GetHeight()
                                channels = 3
                                self.printSignal.emit('Grabbed Image width = %d, height = %d' % (width, height),
                                                      LogClass.trapError)

                                image_converted = image_result.Convert(PySpin.PixelFormat_BGR8)

                                #  Save image
                                #
                                #  *** NOTES ***
                                #  The standard practice of the examples is to use device
                                #  serial numbers to keep images of one device from
                                #  overwriting those of another.

                                self.video_frame = image_converted.GetData().reshape(height, width, channels)
                                self.camera_diagnose = Enums.cCameraOk

                                image_result.Release()

                        except PySpin.SpinnakerException as ex:
                            self.camera_diagnose = Enums.cCameraNotWorking
                            system_ok = False
                            self.printSignal.emit('Error: %s' % ex, LogClass.trapError)

                    self.camera_diagnose = Enums.cCameraNotWorking
                    cam.DeInit()
                    cam.EndAcquisition()

                    # Releasing the resource
                    del cam
                    # Clear camera list before releasing system
                    cam_list.Clear()

                    # Release system instance
                    system.ReleaseInstance()
            except:
                self.camera_diagnose = Enums.cCameraNotWorking

    def _define_screenshot_path(self):
        try:
            folder = QFileDialog.getExistingDirectory(self, "Screenshots folder", os.getcwd())
            if folder:
                self.folder = folder
                self.screenshot_path.setText(folder)
        except:
            print(traceback.format_exc())

    def _read_video(self):

        # Create a VideoCapture object and read from input file
        # If the input is the camera, pass 0 instead of the video file name
        cap = cv2.VideoCapture(self.runtime_config.TEST_VIDEO)

        # Check if camera opened successfully
        if not cap.isOpened():
            self.printSignal.emit("Error opening video stream or file", LogClass.trapError)

        frame_counter = 0
        # Read until video is completed
        while self.run_test_video:
            # Capture frame-by-frame
            ret, frame = cap.read()
            frame_counter += 1
            # If the last frame is reached, reset the capture and the frame_counter
            if frame_counter == cap.get(cv2.CAP_PROP_FRAME_COUNT):
                frame_counter = 0  # Or whatever as long as it is the same as next line
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

            if ret:

                self.video_frame = frame
                # Press Q on keyboard to  exit
                cv2.waitKey(self._TEST_VIDEO_STIME)

            # Break the loop
            else:
                break

        # When everything done, release the video capture object
        cap.release()

    def _show_logger(self):
        if self.terminal is not None:
            if self.terminal.isHidden():
                self.terminal.show()
                self.show_logger.setText("Hide Terminal")
            else:
                self.show_logger.setText("Show Terminal")
                self.terminal.hide()

    def report_detection_status(self, mute, mute_time, cabin, detection, detection_type, detection_number, max_frames,
                                detection_rejected):
        if cabin:
            self._set_detection_text("ALARM - ON", "red")
        elif mute:
            self._set_detection_text(f"Muted ({round(mute_time * 60, 2)}s)", "orange")
        elif detection:
            if detection_type == 0:
                self._set_detection_text("multi-frames Detection ", "lightBlue")
            else:
                self._set_detection_text("Direct Detection", "green")
        elif detection_number:
            self._set_detection_text(f"({detection_number}/{max_frames}) Positive frames", "yellow")
        elif detection_rejected > 0:
            self._set_detection_text(f"Rejected, Low Confidence {detection_rejected}", "white")
        else:
            self._set_detection_text(f"-", "white")

    def _set_detection_text(self, text, color="#FFFFFF"):
        self.printSignal.emit(text, LogClass.detectionStatus)
        self.Detection_status.setText(f"Detection Status: {text}.")
        self.Detection_status.setStyleSheet(f"color: {color};")


if __name__ == "__main__":

    app = QApplication([])
    software = PieWrapProduction()
    software.showMaximized()
    app.exec()

