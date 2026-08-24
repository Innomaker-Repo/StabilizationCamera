import abc
import cv2
import numpy as np

# Abstract Base Class for any Camera + IMU driver
class BaseCameraDriver(abc.ABC):
    @abc.abstractmethod
    def initialize(self) -> bool:
        """Attempts to open the camera hardware."""
        pass

    @abc.abstractmethod
    def read_data(self):
        """
        Returns:
            frame: np.ndarray (BGR image)
            quat: list [x, y, z, w] or None if no IMU available
        """
        pass

    @abc.abstractmethod
    def release(self):
        """Frees hardware resources."""
        pass


# 1. ZED Camera Driver
class ZEDDriver(BaseCameraDriver):
    def __init__(self):
        self.zed = None

    def initialize(self) -> bool:
        try:
            import pyzed.sl as sl
            self.sl = sl
            self.zed = sl.Camera()
            init_params = sl.InitParameters()
            init_params.camera_resolution = sl.RESOLUTION.HD1080
            init_params.camera_fps = 30
            init_params.coordinate_units = sl.UNIT.METER
            init_params.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP

            if self.zed.open(init_params) == sl.ERROR_CODE.SUCCESS:
                self.runtime = sl.RuntimeParameters()
                self.image_mat = sl.Mat()
                self.sensors_data = sl.SensorsData()
                return True
        except Exception:
            pass
        return False

    def read_data(self):
        if self.zed.grab(self.runtime) == self.sl.ERROR_CODE.SUCCESS:
            self.zed.retrieve_image(self.image_mat, self.sl.VIEW.LEFT)
            frame = self.image_mat.get_data()  # BGRA
            if frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            self.zed.get_sensors_data(self.sensors_data, self.sl.TIME_REFERENCE.CURRENT)
            imu_data = self.sensors_data.get_imu_data()
            quat = imu_data.get_pose().get_orientation().get()  # [x, y, z, w]
            return frame, list(quat)
        return None, None

    def release(self):
        if self.zed:
            self.zed.close()


# 2. Intel RealSense Driver
class RealSenseDriver(BaseCameraDriver):
    def __init__(self):
        self.pipeline = None

    def initialize(self) -> bool:
        try:
            import pyrealsense2 as rs
            self.rs = rs
            self.pipeline = rs.pipeline()
            config = rs.config()
            config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
            config.enable_stream(rs.stream.accel)
            config.enable_stream(rs.stream.gyro)
            self.pipeline.start(config)
            return True
        except Exception:
            pass
        return False

    def read_data(self):
        try:
            frames = self.pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                return None, None
            
            frame = np.asanyarray(color_frame.get_data())
            
            # Dummy IMU representation if pose filter isn't active
            # (In production, fuse gyro/accel via a complementary filter to get quat)
            quat = [0.0, 0.0, 0.0, 1.0] 
            return frame, quat
        except Exception:
            return None, None

    def release(self):
        if self.pipeline:
            self.pipeline.stop()


# 3. Generic USB Webcam Fallback (OpenCV V4L2)
class GenericUSBDriver(BaseCameraDriver):
    def __init__(self, device_id=0):
        self.device_id = device_id
        self.cap = None

    def initialize(self) -> bool:
        self.cap = cv2.VideoCapture(self.device_id)
        return self.cap.isOpened()

    def read_data(self):
        ret, frame = self.cap.read()
        if not ret:
            return None, None
        # Generic webcams do not have an IMU, return identity quat
        return frame, [0.0, 0.0, 0.0, 1.0]

    def release(self):
        if self.cap:
            self.cap.release()

# Attempt to auto-detect camera driver; then declare it.
def auto_detect_camera_driver() -> BaseCameraDriver:
    drivers_to_try = [ZEDDriver, RealSenseDriver, GenericUSBDriver]
    
    for DriverClass in drivers_to_try:
        driver = DriverClass()
        if driver.initialize():
            print(f"[CameraFactory] Successfully initialized driver: {DriverClass.__name__}")
            return driver
            
    raise RuntimeError("No compatible camera device found on this system.")
