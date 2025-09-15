# setup.py  –  cx_Freeze ≥ 7.1   ·   builds GUI *and* console editions
import sys, pathlib, cx_Freeze
from PyQt5.QtCore import QLibraryInfo

BASE_DIR   = pathlib.Path(__file__).parent.resolve()
BUILD_DIR  = BASE_DIR / "Output"
ICON_ICO   = BASE_DIR / "app_icon.ico"
MODEL_PT   = BASE_DIR / "best.pt"

ASSETS_DIR      = BASE_DIR / "assets"
DEBUG_VIDEO_DIR = BASE_DIR / "DebugVideo"
ARENA_DLLS = pathlib.Path(r"C:\Program Files\Lucid Vision Labs\Arena SDK\x64Release")
SPIN_SRC = pathlib.Path(r"C:\Program Files\Spinnaker\bin64")

EXTRA_FILES = [
    "runtime_config.json",
    "email_config.json",
    "gui_config.json",
]

QT_PLUGINS = pathlib.Path(QLibraryInfo.location(QLibraryInfo.PluginsPath))
PLATFORMS  = QT_PLUGINS / "platforms"

PY_HOME = pathlib.Path(sys.base_prefix)
TCL_DLL = PY_HOME / "DLLs" / "tcl86t.dll"
TK_DLL  = PY_HOME / "DLLs" / "tk86t.dll"

include_files = [
    (str(PLATFORMS),   "platforms"),
    (str(MODEL_PT),    "best.pt"),
    (str(ICON_ICO),    "app_icon.ico"),
    (str(TCL_DLL),     "tcl86t.dll"),
    (str(TK_DLL),      "tk86t.dll"),
    (str(ARENA_DLLS),  "ArenaRuntime"),
    (str(BASE_DIR / "arena_camera.py"), "arena_camera.py"),
]

for src, dest in (
    (ASSETS_DIR,      "assets"),
    (DEBUG_VIDEO_DIR, "DebugVideo"),
    (SPIN_SRC,        "Spinnaker"),
):
    if src.exists():
        include_files.append((str(src), dest))

for fn in EXTRA_FILES:
    p = BASE_DIR / fn
    if p.exists():
        include_files.append(str(p))

options = {
    "build_exe": {
        "build_exe": str(BUILD_DIR),
        # "silent": True,
        "include_msvcr": True,
        "packages": [
            "ctypes", "numpy", "scipy",
            "torch", "torchvision", "ultralytics",
            "arena_api",
        ],
        "includes": [
            "arena_camera",   # <--- THIS IS IMPORTANT
            "numpy.core._multiarray_umath",
            "scipy.interpolate", "scipy.spatial.kdtree",
            "logging.config",
        ],
        "include_files": include_files,
    }
}

cx_Freeze.setup(
    name        = "AI Counter",
    version     = "3.0",
    description = "Industrial AI Counter",
    author      = "9 Brain",
    options     = options,
    executables = [
        cx_Freeze.Executable(
            "Software.py",
            target_name = "Software.exe",
            base        = "Win32GUI" if sys.platform == "win32" else None,
            icon        = str(ICON_ICO),
        ),
        cx_Freeze.Executable(
            "Software.py",
            target_name = "Software_debug.exe",
            base        = None,
            icon        = str(ICON_ICO),
        ),
    ],
)
