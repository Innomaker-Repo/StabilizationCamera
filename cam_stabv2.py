import math
import sys
import threading
import cv2
import numpy as np
import message_filters
from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, Imu


def get_combined_transform_matrix(width, height, angle_deg):
    """Computes a single 2x3 affine matrix that rotates, crops black borders,

    and scales back to full frame size in ONE pass.
    """
    angle_rad = math.radians(angle_deg)
    abs_angle_rad = abs(angle_rad)

    sin_a = math.sin(abs_angle_rad)
    cos_a = math.cos(abs_angle_rad)

    # Compute inner bounding scale factor
    aspect_ratio = width / float(height) if height > 0 else 1.0
    wr, hr = (width, height) if aspect_ratio >= 1.0 else (height, width)

    # Scale factor to zoom past the black borders
    scale = cos_a + sin_a * (hr / float(wr))

    # Center coordinates
    cx, cy = width * 0.5, height * 0.5

    # Combine rotation and zoom scale into one matrix
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, scale)
    return M


class RobustBoatStabilizerNode(Node):

    def __init__(self):
        super().__init__("robust_boat_stabilizer_node")
        self.bridge = CvBridge()

        # Vector Low-Pass Filter State
        self.filtered_gx = 0.0
        self.filtered_gy = -1.0
        self.alpha = 0.15  # Smoothing factor

        # Zero reference & Singularity Protection
        self.zero_roll = 0.0
        self.last_valid_roll = 0.0
        self.is_calibrated = False
        self.MIN_GRAVITY_THRESHOLD = 0.25

        # Flag triggered by terminal input thread
        self.reset_requested = False

        # Publisher & Subscribers
        self.stabilized_pub = self.create_publisher(
            Image, "/camera/image_stabilized", 10
        )

        self.image_sub = message_filters.Subscriber(
            self, Image, "/camera/image_raw"
        )
        self.imu_sub = message_filters.Subscriber(self, Imu, "/camera/imu")

        # Synchronizer settings
        self.ts = message_filters.ApproximateTimeSynchronizer(
            [self.image_sub, self.imu_sub], queue_size=5, slop=0.03
        )
        self.ts.registerCallback(self.sync_callback)

        # Non-blocking terminal listener thread
        self.input_thread = threading.Thread(
            target=self._terminal_listener, daemon=True
        )
        self.input_thread.start()

        self.get_logger().info(
            "High-Performance Single-Pass Stabilizer Started. Type 'r' + Enter in terminal to re-zero."
        )

    def _terminal_listener(self):
        """Monitors stdin in a background thread for terminal inputs."""
        while rclpy.ok():
            try:
                user_input = sys.stdin.readline().strip()
                if user_input.lower() == "r":
                    self.reset_requested = True
            except Exception:
                break

    def sync_callback(self, img_msg, imu_msg):
        # Direct conversion avoiding extra copies where possible
        frame = self.bridge.imgmsg_to_cv2(
            img_msg, desired_encoding="passthrough"
        )

        if len(frame.shape) == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        h, w = frame.shape[:2]

        qx = imu_msg.orientation.x
        qy = imu_msg.orientation.y
        qz = imu_msg.orientation.z
        qw = imu_msg.orientation.w

        # 1. Project gravity into camera optical frame
        raw_gx = 2.0 * (qx * qz - qw * qy)
        raw_gy = 2.0 * (qy * qz + qw * qx)

        # 2. Singularity Check (Gimbal Lock Protection)
        planar_gravity = math.hypot(raw_gx, raw_gy)

        if planar_gravity > self.MIN_GRAVITY_THRESHOLD:
            if not self.is_calibrated:
                self.filtered_gx = raw_gx
                self.filtered_gy = raw_gy
                self.zero_roll = math.atan2(raw_gx, raw_gy)
                self.is_calibrated = True
                self.get_logger().info("Initial horizon reference calibrated.")
            else:
                self.filtered_gx = (self.alpha * raw_gx) + (
                    (1.0 - self.alpha) * self.filtered_gx
                )
                self.filtered_gy = (self.alpha * raw_gy) + (
                    (1.0 - self.alpha) * self.filtered_gy
                )

            self.last_valid_roll = math.atan2(self.filtered_gx, self.filtered_gy)
        else:
            self.get_logger().warn(
                "Near vertical pitch detected! Holding roll state to prevent inversion.",
                throttle_duration_sec=1.0,
            )

        # Check for terminal zero reset
        if self.reset_requested:
            self.zero_roll = self.last_valid_roll
            self.reset_requested = False
            self.get_logger().info("Horizon reference zeroed via terminal command.")

        # 3. Calculate roll angle
        roll_correction_deg = math.degrees(self.last_valid_roll - self.zero_roll)

        # 4. Generate unified transform matrix (Rotate + Zoom Scale)
        M = get_combined_transform_matrix(w, h, roll_correction_deg)

        # 5. Single execution pass for rotation and cropping
        stabilized = cv2.warpAffine(
            frame,
            M,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

        # 6. Publish output
        stab_msg = self.bridge.cv2_to_imgmsg(stabilized, encoding="bgr8")
        stab_msg.header = img_msg.header
        self.stabilized_pub.publish(stab_msg)


def main(args=None):
    rclpy.init(args=args)
    node = RobustBoatStabilizerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
