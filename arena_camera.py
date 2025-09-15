# -----------------------------------------------------------------------------
# Copyright (c) 2022, Lucid Vision Labs, Inc.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
# OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
# NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
# BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
# ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
# CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
# -----------------------------------------------------------------------------
import threading
from threading import Thread
from time import sleep

from arena_api.system import system
from arena_api.buffer import *
from shared import Enums
import ctypes
import numpy as np
import time
import ipaddress
import traceback
import cv2
import time, logging

class ArenaSetup:
    Width = 'Width'
    Height = 'Height'
    PixelFormat = 'PixelFormat'
    ForceIp = 'ForceIp'
    ExposureAuto = "ExposureAuto"
    IP = 'Ip'
    SubMask = "SubMask"


class ArenaDevice:
    Name = "Name"
    IP = "IP"


'''
Live Stream: Introduction
    This example introduces the basics of running a live stream 
    from a single device. This includes creating a device, selecting
    up stream dimensions, getting buffer cpointer data, creating an
    array of the data and reshaping it to fit image dimensions using
    NumPy and displaying using OpenCV-Python.
'''


class ArenaCamera:
    IP = "10.10.19.41"
    SUBMASK = "255.255.255.0"

    def __init__(self, manager, setup:dict):
        self.manager = manager
        self.camera_running = True
        self.setup_data = setup
        self.init_setup_data()
        self.force_ip = False
        self._threads = []

    def close(self):
        self.camera_running = False

    def init_setup_data(self):
        if ArenaSetup.Width not in self.setup_data.keys():
            self.setup_data[ArenaSetup.Width] = 1024

        if ArenaSetup.Height not in self.setup_data.keys():
            self.setup_data[ArenaSetup.Height] = 512

        if ArenaSetup.PixelFormat not in self.setup_data.keys():
            self.setup_data[ArenaSetup.PixelFormat] = 'BGR8'

        if ArenaSetup.ForceIp in self.setup_data.keys():
            if self.setup_data[ArenaSetup.ForceIp]:
                self.force_ip = True
                if ArenaSetup.IP in self.setup_data.keys():
                    self.IP = self.setup_data[ArenaSetup.IP]
                if ArenaSetup.SubMask in self.setup_data.keys():
                    self.SUBMASK = self.setup_data[ArenaSetup.SubMask]

        if ArenaSetup.ExposureAuto not in self.setup_data.keys():
            self.setup_data[ArenaSetup.ExposureAuto] = "On"

    def create_devices_with_tries(self):
        '''
        This function waits for the user to connect a device before raising
            an exception
        '''

        tries = 0
        tries_max = 3
        sleep_time_secs = 5
        while tries < tries_max:  # Wait for device for 60 seconds
            devices = system.create_device()
            if not devices:
                print(
                    f'Try {tries + 1} of {tries_max}: waiting for {sleep_time_secs} '
                    f'secs for a device to be connected!')
                for sec_count in range(sleep_time_secs):
                    time.sleep(1)
                    print(f'{sec_count + 1} seconds passed ',
                          '.' * sec_count, end='\r')
                tries += 1
            else:
                print(f'Created {len(devices)} device(s)')
                return devices
        else:
            raise Exception(f'No device found! Please connect a device and run '
                            f'the example again.')

    def setup(self, device):
        """
        Setup stream dimensions and stream nodemap
            num_channels changes based on the PixelFormat
            Mono 8 would has 1 channel, RGB8 has 3 channels

        """
        nodemap = device.nodemap
        nodes = nodemap.get_node(['Width', 'Height', 'PixelFormat'])

        nodes['Width'].value = self.setup_data[ArenaSetup.Width]  # 1280
        nodes['Height'].value = self.setup_data[ArenaSetup.Height]  # 720
        nodes['PixelFormat'].value = self.setup_data[ArenaSetup.PixelFormat]  # 'BGR8'

        nodemap.get_node("AcquisitionMode").value = "Continuous"

        num_channels = 3

        # Stream nodemap
        tl_stream_nodemap = device.tl_stream_nodemap

        tl_stream_nodemap["StreamBufferHandlingMode"].value = "NewestOnly"
        tl_stream_nodemap['StreamAutoNegotiatePacketSize'].value = True
        tl_stream_nodemap['StreamPacketResendEnable'].value = True

        return num_channels

    def define_ip(self, device):
        nodemap = device.nodemap
        new_ip_address = ipaddress.IPv4Address(self.IP)
        new_subnet_mask = ipaddress.IPv4Address(self.SUBMASK)
        old_ip_address = \
            ipaddress.IPv4Address(nodemap.get_node("GevPersistentIPAddress").value)

        old_subnet_mask = \
            ipaddress.IPv4Address(nodemap.get_node("GevPersistentSubnetMask").value)

        # Set device configurations ------------------------------------------------

        print(f"Change persistent IP from {old_ip_address} to {new_ip_address}")
        nodemap.get_node("GevPersistentIPAddress").value = int(new_ip_address)

        print(f"Change subnet mask from {old_subnet_mask} to {new_subnet_mask}")
        nodemap.get_node("GevPersistentSubnetMask").value = int(new_subnet_mask)

        print("Enable persistent IP")
        nodemap.get_node("GevCurrentIPConfigurationPersistentIP").value = True

        print("Disable DHCP")
        nodemap.get_node("GevCurrentIPConfigurationDHCP").value = False

        print("Disable ARP conflict resolution")
        nodemap.get_node("GevPersistentARPConflictDetectionEnable").value = False

    def execute(self):
        thread = Thread(target=self._run_execute)
        thread.daemon = True
        thread.start()

    def _run_execute(self):
        while self.camera_running:
            try:
                self._execute()
            except:
                self.manager.camera_diagnose = Enums.cCameraNotWorking
                sleep(10)

    def _execute(self):

        devices = self.create_devices_with_tries()
        if devices:
            device = devices[0]

            # Setup
            num_channels = self.setup(device)
            thread = threading.Thread(target=self.run_camera,
                                      args=(device, num_channels))
            thread.daemon = True
            # Add a thread to the thread list
            self._threads.append(thread)

            # Start each thread in the thread list
            for thread in self._threads:
                thread.start()

            # Join each thread in the thread list
            '''
            Calling thread is blocked util the thread object on which it was
                called is terminated.
            '''
            for thread in self._threads:
                thread.join()

            system.destroy_device()

    def run_camera(self, device, num_channels):
        while self.camera_running:
            try:
                # self.define_ip(device)

                with device.start_stream():
                    """
                    Infinitely fetch and display buffer data until esc is pressed
                    """
                    while self.camera_running:

                        buffer = device.get_buffer()
                        """
                        Copy buffer and requeue to avoid running out of buffers
                        """
                        item = BufferFactory.copy(buffer)
                        device.requeue_buffer(buffer)

                        #buffer_bytes_per_pixel = int(len(item.data)/(item.width * item.height))
                        """
                        Buffer data as cpointers can be accessed using buffer.pbytes
                        """
                        array = (ctypes.c_ubyte * num_channels * item.width * item.height).from_address(ctypes.addressof(item.pbytes))
                        """
                        Create a reshaped NumPy array to display using OpenCV
                        """
                        npndarray = np.ndarray(buffer=array, dtype=np.uint8, shape=(item.height, item.width, num_channels))

                        #npndarray = cv2.cvtColor(npndarray, cv2.COLOR_BGRA2BGR)

                        # emit the copy of npndarry
                        # since this is an asynchronous call, the resource may end before the process is finished
                        # which will end as Unauthorized critical RAm memory read, (pointing on not available memo) - >
                        # Crash
                        self.manager.video_frame = npndarray.copy()

                        self.manager.camera_diagnose = Enums.cCameraOk

                        """
                        Destroy the copied item to prevent memory leaks
                        """
                        BufferFactory.destroy(item)
                        time.sleep(.1)  # not to spend too much time here with processor

                    device.stop_stream()

            except:

                print(traceback.format_exc())
                system.destroy_device()
                self.manager.camera_diagnose = Enums.cCameraNotWorking

                time.sleep(5)