import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, Imu
from cv_bridge import CvBridge
from camera_drivers import auto_detect_camera_driver

class GenericCameraROS2Publisher(Node):
    def __init__(self):
        super().__init__('generic_camera_publisher')

        # Generic ROS 2 topics
        self.image_pub = self.create_publisher(Image, '/camera/image_raw', 10)
        self.imu_pub = self.create_publisher(Imu, '/camera/imu', 10)
        self.bridge = CvBridge()

        # Probe and attach the correct camera hardware driver dynamically
        self.get_logger().info("Probing available camera hardware...")
        self.camera_driver = auto_detect_camera_driver()

        # 30 Hz capture loop
        self.timer = self.create_timer(1.0 / 30.0, self.publish_loop)

    def publish_loop(self):
        frame, quat = self.camera_driver.read_data()
        if frame is None:
            return

        now = self.get_clock().now().to_msg()

        # Publish Video Frame
        img_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        img_msg.header.stamp = now
        img_msg.header.frame_id = 'camera_frame'
        self.image_pub.publish(img_msg)

        # Publish IMU Orientation (if supported by hardware)
        if quat is not None:
            imu_msg = Imu()
            imu_msg.header.stamp = now
            imu_msg.header.frame_id = 'imu_frame'
            imu_msg.orientation.x = float(quat[0])
            imu_msg.orientation.y = float(quat[1])
            imu_msg.orientation.z = float(quat[2])
            imu_msg.orientation.w = float(quat[3])
            self.imu_pub.publish(imu_msg)

    def destroy_node(self):
        if hasattr(self, 'camera_driver'):
            self.camera_driver.release()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = GenericCameraROS2Publisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
