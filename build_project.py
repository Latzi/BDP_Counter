# --- build_project.py  (Nuitka) -----------------------------------------
import os, shutil, subprocess, sys
from distutils.dir_util import copy_tree

# single files you want to end up next to Software.exe
FILES = ["gui_config.json", "email_config.json",
         "best.pt", "runtime_config.json"]
# no recursive resource directory for now
FOLDERS = ["assets", "DebugVideo"]

PY   = sys.executable      # current venv’s python
SRC  = "Software.py"       # entry point
ICON = "app_icon.png"
OUT  = f"./{os.path.splitext(SRC)[0]}.dist"

OPTS = [
    "--standalone",
    "--follow-imports",
    "--windows-console-mode=force",        # show console only when started from an existing terminal
    #"--windows-console-mode=hide",
    f"--windows-icon-from-ico={ICON}",
    "--enable-plugin=pyqt5",
    "--nofollow-import-to=tkinter",

    # ---- *NEW* explicit inclusions ------------------------------------
    "--include-module=logging.config",          # fixes last crash
    "--include-package-data=ultralytics",       # pulls default.yaml etc.
    # -------------------------------------------------------------------

    "--python-flag=no_site",
    "--msvc=latest",                # use Visual C++ toolchain
    "--assume-yes-for-downloads"    # auto-fetch dependency-walker
]

def clean():
    for d in (OUT, "./Software.build", "./.nuitka-cache"):
        shutil.rmtree(d, ignore_errors=True)

def build():
    cmd = [PY, "-m", "nuitka", *OPTS, SRC]
    print("=== Nuitka CMD ===\n", " ".join(cmd), "\n==================")
    subprocess.check_call(cmd)

def copy_resources():
    os.makedirs(OUT, exist_ok=True)
    for f in FILES:
        shutil.copy2(f, OUT)
    for folder in FOLDERS:                     # none for now
        if os.path.isdir(folder):
            copy_tree(folder, os.path.join(OUT, folder))

if __name__ == "__main__":
    clean()
    build()                 # this can take a while first time
    copy_resources()
    exe_path = os.path.abspath(os.path.join(OUT, "Software.exe"))
    print("\nSUCCESS  →", exe_path)
