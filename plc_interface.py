from threading import Thread
from pycomm3 import LogixDriver
import time
from shared import Enums, Zone
from runtime_config import RuntimeConfig

class PLCInterface:

    _NO_CAMERA_DETECTED = "B3_0.9"
    _CAMERA_ERROR = "B3_0.10"

    _LISTENING_PERIOD = 0.01  # 10 ms
    _PLC_REINIT_TIME = 0.2
    _PLC_IP_ADDRESS = '10.10.10.31'

    _HEART_BEAT = "N17[0]"
    _COMING_HEART_BEAT = "N17[1]"

    _TOTAL_COUNT = "_Total_Count"

    _RESET_COUNTERS = "reset_Counter_PLC"

    _COUNT_DONE = "B17_2.0"

    _PROXIMITY_SENSOR = "B17_0.0"
    _TEMPERATURE = "CabinetTemp"
    _LINE_SPEED = "LineSpeedReal_Hr"

    def __init__(self):
        config = RuntimeConfig()

        self.setPLCADDRESS(config.PLC_IP_ADDRESS)
        self._allowListening = True
        self.plc_status = Enums.cPlcOk
        self.warning_zone_crossed = False
        self.danger_zone_crossed = False
        self.heart_beat_counter = 0
        self.eval_time = 0
        self.system_operating = False
        self.camera_diagnostic = Enums.cCameraOk
        self.send_heart_beat = True
        self.send_heart_beat_last = False
        self._coming_heart_beat_val = 0
        self.confidence = 0
        self._hear_beat_sec_counter = 0
        self._coming_heart_beat_lastval = -1
        self._plc_running = False
        self._listen_thread = Thread(target=self._listen)
        self._listen_thread.daemon = True
        self.reset_counters = False
        self.total_count = 0
        self.count_done = False
        self.count_done_last = False
        self.count_start = False
        self.tray_available = False
        self.last_sensor_level = False
        self.temperature_value = 0
        self.line_speed = 0

    def is_count_done(self):
        return self.count_done != self.count_done_last

    def toggle_count(self):
        self.count_done = not self.count_done

    def start_listening(self):
        self._listen_thread.start()

    def setPLCADDRESS(self, plc_address):
        self._PLC_IP_ADDRESS = plc_address

    def system_ok(self):
        return self.plc_status == Enums.cPlcOk

    def terminate(self):
        self._allowListening = False

    def read_camera_status(self, camera_status):
        self.camera_diagnostic = camera_status

    def _is_system_on(self, comm):
        system_on = True
        self.system_operating = system_on
        return system_on

    def update_count(self, counts):
        self.total_count = counts

    def is_triggered(self):
        return self.count_start

    def reset_trigger(self):
        self.count_start = False

    def heart_beat(self):

        self.heart_beat_counter += 1
        if self.heart_beat_counter > 100:
            self.heart_beat_counter = 0
        self.send_heart_beat = not self.send_heart_beat

    def manage_coming_heart_beat(self):
        SECONDS = 5
        if self._plc_running:
            if self._hear_beat_sec_counter < SECONDS:
                self._hear_beat_sec_counter += 1
            else:
                self._hear_beat_sec_counter = 0
                if self._coming_heart_beat_val == self._coming_heart_beat_lastval:
                    self.plc_status = Enums.cPlcHeartBeatError
                else:
                    self.plc_status = Enums.cPlcOk
                    self._coming_heart_beat_lastval = self._coming_heart_beat_val

    def _listen(self):
        while self._allowListening:
            try:
                with LogixDriver(self._PLC_IP_ADDRESS) as comm:
                    while self._allowListening:
                        time.sleep(self._LISTENING_PERIOD)
                        self._plc_running = True
                        self._coming_heart_beat_val = comm.read(self._COMING_HEART_BEAT).value
                        sensor_level = comm.read(self._PROXIMITY_SENSOR).value

                        temperature_value = comm.read(self._TEMPERATURE).value
                        if temperature_value is not None:
                            self.temperature_value = temperature_value

                        line_speed = comm.read(self._LINE_SPEED).value
                        if line_speed is not None:
                            self.line_speed = line_speed

                        if (not sensor_level) and self.last_sensor_level:
                            self.count_start = True
                            self.tray_available = False
                        elif sensor_level and not self.last_sensor_level:
                            self.tray_available = True
                        self.last_sensor_level = sensor_level

                        reset = comm.read(self._RESET_COUNTERS).value
                        if reset:
                            self.reset_counters = reset

                        if self._is_system_on(comm):
                            comm.write((self._TOTAL_COUNT, self.total_count))
                            comm.write((self._COUNT_DONE, self.count_done))

                        if self.send_heart_beat != self.send_heart_beat_last:
                            comm.write((self._HEART_BEAT, self.heart_beat_counter))

                            if self.camera_diagnostic == Enums.cCameraOk:
                                comm.write((self._CAMERA_ERROR, False))
                                comm.write((self._NO_CAMERA_DETECTED, False))
                            elif self.camera_diagnostic == Enums.cNoCameraFound:
                                comm.write((self._CAMERA_ERROR, True))
                                comm.write((self._NO_CAMERA_DETECTED, True))
                            elif self.camera_diagnostic in [Enums.cCameraNotWorking
                                , Enums.cCameraIncompleteImage]:
                                comm.write((self._CAMERA_ERROR, True))
                                comm.write((self._NO_CAMERA_DETECTED, False))
                            else:
                                comm.write((self._CAMERA_ERROR, True))
                                comm.write((self._NO_CAMERA_DETECTED, False))

                            self.send_heart_beat_last = self.send_heart_beat
            except:
                self._plc_running = False
                self.plc_status = Enums.cPlcNotResponding
                time.sleep(self._PLC_REINIT_TIME)
