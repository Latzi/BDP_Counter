import traceback
import os


def CatchException(func):

    def wrapper(args):
        try:
            func(args)
        except:
            print(traceback.format_exc())

    return wrapper


CONFIG_FILE = "./config_file.json"
GUI_CONFIG_FILE = "./gui_config.json"
SYSTEM_MEMO_FILE = "./memo.json"
ENCRYPT_KEY = b'XkmdxeB1WjSaoh98XNwNzy-n8Eje4zLZZpjO3AbBTeg='
ENCRYPT_SEP = "2x12/@/_1"
ENCRYPT_SALT = 1234521
LICENCE_FILE_NAME = "Awsqoh98XNwNzy-n8Eje47656.ldll"

SCREENSHOT_FOLDER = "Screenshots"


class Tools:
    Pencil = 0
    Hand = 1
    Zoom = 2
    Ellipse = 3
    Rectangle = 4
    Eraser = 5


class Zone:
    DangerousZone = 0
    WarningZone = 1
    NullZone = 2


class HistoricColumns:
    Time = 0
    Total = 1
    ScreenShot = 2


ZONE_COLOR = {
    Zone.DangerousZone: (255, 102, 102),
    Zone.WarningZone: (255, 153, 51),
    Zone.NullZone: (0, 0, 0)
}

ZONE_OPACITY = 60
ZERO_OPACITY = 0


class Cameras:
    pySpinCamera = 0
    arenaCamera = 1
    webCamera = 2


class Enums:

    cNoCameraFound = 0
    cCameraNotWorking = 1
    cCamera1NotWorking = 5
    cCamera2NotWorking = 6
    cAllCamerasNotWorking = 4
    cCameraOk = 2
    cCameraIncompleteImage = 3

    cNotifyCameraStatus = 0
    cNotifyZoneCrossed = 1

    cPlcOk = 1
    cPlcNotResponding = 2
    cPlcHeartBeatError = 3

    cSystemStatus_TriggerOn = 1
    cSystemStatus_PlcError = 2
    cSystemStatus_CameraError = 4
    cSystemStatus_HighTemperature = 8


class ArenaSetup:
    Width = 'Width'
    Height = 'Height'
    PixelFormat = 'PixelFormat'
    ForceIp = 'ForceIp'
    ExposureAuto = "ExposureAuto"
    IP = 'Ip'
    SubMask = "SubMask"


import sys


class AppData:
    AppName = "BaguetteProductionLine"
    KeyData = sys.argv[0]
    AppTitle = "Baguette Production Line"
    AppLogo = ":/icons/icons/9brains.png"


def _create_local_folders():

    if not os.path.exists(SCREENSHOT_FOLDER):
        os.mkdir(SCREENSHOT_FOLDER)


_create_local_folders()