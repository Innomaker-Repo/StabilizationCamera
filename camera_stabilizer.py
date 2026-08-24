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
