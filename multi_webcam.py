import cv2
import threading
from shared import Enums


class WebCam:

    TIME_BETWEEN_FRAMES = 20
    DELAY_GOOD_FRAME = 1_000  # ms
    FAILURE_IMAGES = 10

    def __init__(self, cameras_data, manager):
        self.cameras_threads = []
        self.cameras_data = cameras_data
        self.cameras_pointer = {}
        self.keep_running = True
        self.manager = manager
        self.nb_cameras = len(self.cameras_data.keys())
        self.nb_eq_images = [0 for _ in range(self.nb_cameras)]
        self._last_img = [None for _ in range(self.nb_cameras)]
        self._time_to_check = [0 for _ in range(self.nb_cameras)]

    def execute(self, create_window=False):
        idx = 0
        for preview_name, cam_id in self.cameras_data.items():
            self.cameras_pointer[cam_id] = idx
            if create_window:
                thread = threading.Thread(target=self.camPreview, args=[preview_name, cam_id])
            else:
                thread = threading.Thread(target=self.update_frames, args=[cam_id])

            self.cameras_threads.append(thread)
            thread.start()
            idx += 1

    def close(self):
        self.keep_running = False

    def set_diagnose(self, diagnose, cam_id):
        idx = self.cameras_pointer[cam_id]
        if idx < 2:
            self.manager.camera_diagnose[idx] = diagnose

    def _cam_shutdown(self, frame, cam_id):
        res = None
        idx = self.cameras_pointer[cam_id]
        if self._time_to_check[idx] > self.DELAY_GOOD_FRAME:
            if self._last_img[idx] is not None:
                _mean = (frame - self._last_img[idx]).mean()
                if _mean == 0:
                    self.nb_eq_images[idx] += 1
                    if self.nb_eq_images[idx] > self.FAILURE_IMAGES:
                        self._time_to_check[idx] = 0
                        res = True
                else:
                    self.nb_eq_images[idx] = 0
                    self._time_to_check[idx] = 0
                    res = False
        else:
            self._time_to_check[idx] += self.TIME_BETWEEN_FRAMES
            self.nb_eq_images[idx] = 0

        self._last_img[idx] = frame

        return res

    def update_frames(self, cam_id):
        while self.keep_running:
            try:
                cap = cv2.VideoCapture(cam_id)
                # Create a VideoCapture object and read from input file
                # If the input is the camera, pass 0 instead of the video file name

                # Check if camera opened successfully
                if not cap.isOpened():
                    self.set_diagnose(Enums.cCameraNotWorking, cam_id)
                    self._update_frame(None, self.cameras_pointer[cam_id])

                while self.keep_running:
                    # Capture frame-by-frame
                    ret, frame = cap.read()

                    if ret:
                        is_shutdown = self._cam_shutdown(frame, cam_id)
                        if is_shutdown is False:
                            self.set_diagnose(Enums.cCameraOk, cam_id)
                        elif is_shutdown is True:
                            self.set_diagnose(Enums.cCameraNotWorking, cam_id)

                        self._update_frame(frame, self.cameras_pointer[cam_id])
                        cv2.waitKey(self.TIME_BETWEEN_FRAMES)
                    else:
                        # Break the loop
                        self.set_diagnose(Enums.cCameraNotWorking, cam_id)
                        self._update_frame(None, self.cameras_pointer[cam_id])
                        break

                # When everything done, release the video capture object
                cap.release()
            except:
                self.set_diagnose(Enums.cCameraNotWorking, cam_id)
                self._update_frame(None, self.cameras_pointer[cam_id])

    def _update_frame(self, frame, frame_id):
        if self.nb_cameras > 1:
            if frame_id == 0:
                self.manager.video_frame = frame
            elif frame_id == 1:
                self.manager.video_frame2 = frame
        else:
            self.manager.video_frame = frame
            self.manager.video_frame2 = frame

    def camPreview(self, previewName, camID):
            cv2.namedWindow(previewName)
            cam = cv2.VideoCapture(camID)
            if cam.isOpened():  # try to get the first frame
                rval, frame = cam.read()
            else:
                rval = False
                frame = None

            while rval:
                cv2.imshow(previewName, frame)
                rval, frame = cam.read()
                key = cv2.waitKey(20)
                if key == 27:  # exit on ESC
                    break
            cv2.destroyWindow(previewName)