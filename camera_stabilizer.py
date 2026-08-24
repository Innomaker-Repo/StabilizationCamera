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

# Assumptions:
# X=RIGHT Y=UP Z=FRONT relative to the camera
# Synchronized Topics: works seamlessly as long as both your camera and IMU publish ROS 2 messages with accurate, synchronized header.stamp timestamps.
# Fused Orientation Data: IMU must publish computed orientation quaternions (imu_msg.orientation). If your sensor only outputs raw linear acceleration, run a filter node to generate the quaternion topic first.

def get_largest_rotated_rect_crop(width, height, angle_deg):
    """Calculates the bounding box for the largest interior rectangle
    (matching the original aspect ratio) inside a rotated image.
    """
    angle_rad = math.radians(abs(angle_deg))
    sin_a = math.sin(angle_rad)
    cos_a = math.cos(angle_rad)

    if width <= 0 or height <= 0:
        return 0, 0, width, height

    aspect_ratio = width / float(height)

    if aspect_ratio >= 1.0:
        wr = width
        hr = height
    else:
        wr = height
        hr = width

    scale = 1.0 / (cos_a + sin_a * (hr / float(wr)))

    crop_w = int(width * scale)
    crop_h = int(height * scale)

    x1 = max(0, (width - crop_w) // 2)
    y1 = max(0, (height - crop_h) // 2)

    return x1, y1, crop_w, crop_h


def rotate_and_crop_to_fill(frame, angle_deg):
    """Rotates frame, crops black borders, and resizes back to original size."""
    h, w = frame.shape[:2]

    # Rotate around image center
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    rotated = cv2.warpAffine(
        frame,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    # Crop out black borders
    x, y, crop_w, crop_h = get_largest_rotated_rect_crop(w, h, angle_deg)

    if crop_w <= 0 or crop_h <= 0:
        return rotated

    cropped = rotated[y : y + crop_h, x : x + crop_w]

    # Resize back to original frame dimensions
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)


class RobustBoatStabilizerNode(Node):

    def __init__(self):
        super().__init__("robust_boat_stabilizer_node")
        self.bridge = CvBridge()

        # Vector Low-Pass Filter State
        self.filtered_gx = 0.0
        self.filtered_gy = -1.0
        self.alpha = 0.15  # Smoothing factor (0.05 = heavy, 0.3 = fast)

        # Zero reference & Singularity Protection
        self.zero_roll = 0.0
        self.last_valid_roll = 0.0
        self.is_calibrated = False
        self.MIN_GRAVITY_THRESHOLD = 0.25  # Prevents flips near vertical pitch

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

        self.ts = message_filters.ApproximateTimeSynchronizer(
            [self.image_sub, self.imu_sub], queue_size=10, slop=0.05
        )
        self.ts.registerCallback(self.sync_callback)

        # Start non-blocking terminal listener thread
        self.input_thread = threading.Thread(
            target=self._terminal_listener, daemon=True
        )
        self.input_thread.start()

        self.get_logger().info(
            "Robust Headless Stabilizer Started. Type 'r' + Enter in terminal to re-zero horizon."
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
        frame = self.bridge.imgmsg_to_cv2(
            img_msg, desired_encoding="passthrough"
        )

        # Convert BGRA to BGR if necessary
        if len(frame.shape) == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        qx = imu_msg.orientation.x
        qy = imu_msg.orientation.y
        qz = imu_msg.orientation.z
        qw = imu_msg.orientation.w

        # 1. Project gravity into local optical frame
        raw_gx = 2.0 * (qx * qz - qw * qy)
        raw_gy = 2.0 * (qy * qz + qw * qx)

        # 2. Check gravity magnitude in 2D plane (Gimbal lock protection)
        planar_gravity = math.sqrt(raw_gx * raw_gx + raw_gy * raw_gy)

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

        # Check if terminal user requested zero reset
        if self.reset_requested:
            self.zero_roll = self.last_valid_roll
            self.reset_requested = False
            self.get_logger().info("Horizon reference zeroed via terminal command.")

        # 3. Calculate roll angle relative to zero offset
        roll_correction_deg = math.degrees(self.last_valid_roll - self.zero_roll)

        # 4. Rotate, crop black borders, and scale back
        stabilized = rotate_and_crop_to_fill(frame, roll_correction_deg)

        # 5. Publish to ROS 2 topic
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
import math
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, Imu
from cv_bridge import CvBridge
import message_filters


def quat_to_roll(x, y, z, w):
    """Calculates roll angle (in degrees) around the camera optical axis (Z-axis)."""
    sinr_cosp = 2.0 * (w * z + x * y)
    cosr_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.degrees(math.atan2(sinr_cosp, cosr_cosp))


def estabiliza_frame(frame, roll_deg):
    """Applies inverse rotation (-roll) to level the horizon."""
    h, w = frame.shape[:2]

    # Convert BGRA to BGR if necessary
    if len(frame.shape) == 3 and frame.shape[2] == 4:
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    else:
        frame_bgr = frame

    # Rotate around image center by -roll_deg to compensate for camera tilt
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -roll_deg, 1.0)
    stabilized = cv2.warpAffine(
        frame_bgr,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return stabilized, frame_bgr


class ROS2StabilizerNode(Node):
    def __init__(self):
        super().__init__('ros2_stabilizer_node')
        self.bridge = CvBridge()

        # Publisher for the stabilized video feed
        self.stabilized_pub = self.create_publisher(
            Image, '/camera/image_stabilized', 10
        )

        # Synchronize subscriber callbacks (Image + IMU) using approximate timestamp matching
        self.image_sub = message_filters.Subscriber(
            self, Image, '/camera/image_raw'
        )
        self.imu_sub = message_filters.Subscriber(self, Imu, '/camera/imu')

        self.ts = message_filters.ApproximateTimeSynchronizer(
            [self.image_sub, self.imu_sub], queue_size=10, slop=0.05
        )
        self.ts.registerCallback(self.sync_callback)
        self.get_logger().info("ROS 2 Image Stabilizer Node Started.")

    def sync_callback(self, img_msg, imu_msg):
        # 1. Convert ROS Image message to OpenCV numpy array
        frame = self.bridge.imgmsg_to_cv2(
            img_msg, desired_encoding='passthrough'
        )

        # 2. Extract Quaternion orientation from the ROS 2 message
        qx = imu_msg.orientation.x
        qy = imu_msg.orientation.y
        qz = imu_msg.orientation.z
        qw = imu_msg.orientation.w

        # 3. Calculate Roll angle and level the frame
        roll = quat_to_roll(qx, qy, qz, qw)
        stabilized, original = estabiliza_frame(frame, roll)

        # 4. Publish stabilized image back to ROS 2
        stab_msg = self.bridge.cv2_to_imgmsg(stabilized, encoding='bgr8')
        stab_msg.header = img_msg.header  # Preserve timestamp and frame ID
        self.stabilized_pub.publish(stab_msg)

        # 5. Optional live visualization window
        scale = 0.5
        original_small = cv2.resize(original, (0, 0), fx=scale, fy=scale)
        stabilized_small = cv2.resize(stabilized, (0, 0), fx=scale, fy=scale)

        cv2.imshow("Original Raw Feed", original_small)
        cv2.imshow("Stabilized Horizon", stabilized_small)
        cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = ROS2StabilizerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    cv2.destroyAllWindows()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
