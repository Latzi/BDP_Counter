@echo off

:start_process
REM  --- CONFIGURATION ---

set SOFTWARE_NAME=software.py
set SOFTWARE_ICON=app_icon.png
set OUTPUT_FOLDER=software.dist
set FILES_TO_COPY=memo.json model_config.json config_file.json email_config.json yolov5m.pt yolov5s.pt
set FOLDERS_TO_COPY=dlls

REM  --- prepare process ---
set /A is_executed = 0

REM  --- start process ---

set /p debug= Do you want to enable debug ? (y/n/q) :

if /i "%debug%"=="y" goto run_dev

if /i "%debug%"=="n" goto run_prod

if /i "%debug%"=="q" goto exit_process

echo The input was not expected please try again.
goto start_process

:run_dev
echo  --- DEBUG OPTION ACTIVATED ---
REM python -m nuitka --standalone --follow-imports --windows-icon-from-ico=%SOFTWARE_ICON% --enable-plugin=pyqt5 --nofollow-import-to=tkinter --python-flag=no_site --mingw64 %SOFTWARE_NAME%
set /A is_executed = 1
goto exit_process

:run_prod
echo  --- DEBUG OPTION DEACTIVATED ---
REM python -m nuitka --standalone --follow-imports --windows-disable-console --windows-icon-from-ico=%SOFTWARE_ICON% --enable-plugin=pyqt5 --nofollow-import-to=tkinter --python-flag=no_site --mingw64 %SOFTWARE_NAME%
set /A is_executed = 1
goto exit_process

:exit_process

REM  --- finalize process ---

if %is_executed% == 1 (

for %%a in (%FILES_TO_COPY%) do (
   echo copy %%a
   copy %%a %OUTPUT_FOLDER%
)

for %%a in (%FOLDERS_TO_COPY%) do (
   echo copy %%a %OUTPUT_FOLDER%/%%a
   xcopy %%a %OUTPUT_FOLDER% /s/h/e/k/f/c/i
)

echo Done.
)

echo Process finished.