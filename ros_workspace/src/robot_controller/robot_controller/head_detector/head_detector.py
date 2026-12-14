import torch
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge, CvBridgeError
import tf2_ros
from geometry_msgs.msg import TransformStamped
import pyrealsense2 as rs
from scipy.spatial.transform import Rotation as R
import numpy as np
from ultralytics import YOLO  # Import YOLO-v8

class HeadPosePublisher(Node):
    def __init__(self):
        super().__init__('head_pose_publisher')

        model_path = '/home/kovan/USTA1.1/ros_workspace/src/robot_controller/robot_controller/models/yolov11m-face.pt'
        self.detector = YOLO(model_path)
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        self.get_logger().info(f"Using device: {self.device}")
        self.detector.to(self.device)

        self.bridge = CvBridge()
        self.depth_intrinsics = None
        self.camera_frame_id = "wrist_color_optical_frame"

        self.color_image = None
        self.depth_image = None
        self.color_stamp = None
        self.has_new_color = False
        self.has_new_depth = False
        self.camera_prefix = "/yifan/wrist"
        
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        
        # Subscribers
        self.camera_info_sub = self.create_subscription(
            CameraInfo,
            f'{self.camera_prefix}/aligned_depth_to_color/camera_info',
            self.intrinsics_callback,
            10
        )
        self.color_sub = self.create_subscription(
            Image,
            f'{self.camera_prefix}/color/image_raw',
            self.color_callback,
            10
        )
        self.depth_sub = self.create_subscription(
            Image,
            f'{self.camera_prefix}/aligned_depth_to_color/image_raw',
            self.depth_callback,
            10
        )
        
        self.color_image = None
        self.depth_image = None
        
        # Rate control
        self.timer = self.create_timer(1.0 / 15.0, self.run_loop)
        
        self.get_logger().info("HeadPosePublisher node initialized.")

    def intrinsics_callback(self, data):
        self.depth_intrinsics = rs.intrinsics()
        self.depth_intrinsics.width = data.width
        self.depth_intrinsics.height = data.height
        self.depth_intrinsics.ppx = data.k[2]
        self.depth_intrinsics.ppy = data.k[5]
        self.depth_intrinsics.fx = data.k[0]
        self.depth_intrinsics.fy = data.k[4]
        self.depth_intrinsics.model = rs.distortion.brown_conrady
        self.depth_intrinsics.coeffs = list(data.d)
        if data.header.frame_id:
            self.camera_frame_id = data.header.frame_id
        self.get_logger().info(f"Camera intrinsics updated (frame: {self.camera_frame_id}).")
        self.destroy_subscription(self.camera_info_sub)

    def color_callback(self, data):
        try:
            self.color_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
            self.color_stamp = data.header.stamp
            self.has_new_color = True
        except CvBridgeError as e:
            self.get_logger().error(f"Error converting color image: {e}")

    def depth_callback(self, data):
        try:
            self.depth_image = self.bridge.imgmsg_to_cv2(data, desired_encoding="passthrough")
            self.has_new_depth = True
        except CvBridgeError as e:
            self.get_logger().error(f"Error converting depth image: {e}")

    def get_bb_yolo(self, frame: np.ndarray):
        results = self.detector(frame, conf=0.5, half=True, verbose=False)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return None

        boxes = results[0].boxes
        best_idx = int(boxes.conf.argmax())
        x_min, y_min, x_max, y_max = boxes.xyxy[best_idx].tolist()
        return (int(x_min), int(y_min), int(x_max), int(y_max))

    def run_loop(self):
        if self.color_image is None or self.depth_image is None or self.depth_intrinsics is None:
            self.get_logger().info("Waiting for images and intrinsics...", throttle_duration_sec=2.0)
            return
        if not (self.has_new_color and self.has_new_depth):
            return

        color_image = self.color_image
        depth_image = self.depth_image
        stamp = self.color_stamp
        self.has_new_color = False
        self.has_new_depth = False

        bbox = self.get_bb_yolo(color_image)
        if bbox is None:
            return

        h, w = depth_image.shape[:2]
        x_min, y_min, x_max, y_max = map(int, bbox)
        x_min, y_min = max(0, x_min), max(0, y_min)
        x_max, y_max = min(w - 1, x_max), min(h - 1, y_max)
        if x_max <= x_min or y_max <= y_min:
            return

        center_x, center_y = (x_min + x_max) // 2, (y_min + y_max) // 2

        # Sample median of non-zero depths in the inner 30% of the bbox
        pad_x = max(1, int((x_max - x_min) * 0.15))
        pad_y = max(1, int((y_max - y_min) * 0.15))
        roi = depth_image[
            max(0, center_y - pad_y):min(h, center_y + pad_y + 1),
            max(0, center_x - pad_x):min(w, center_x + pad_x + 1),
        ]
        valid = roi[np.isfinite(roi) & (roi > 0)]
        if valid.size == 0:
            return

        depth_mm = float(np.median(valid))
        if depth_mm < 50.0 or depth_mm > 6000.0:  # 0.05 m – 6.0 m sanity bounds
            return

        depth_point = rs.rs2_deproject_pixel_to_point(self.depth_intrinsics, [center_x, center_y], depth_mm)
        if depth_point is None or depth_point[2] <= 0:
            return

        translation = (depth_point[0] / 1000.0, depth_point[1] / 1000.0, depth_point[2] / 1000.0)
        self.publish_head(translation, stamp)

    def get_head_rotation(self, translation):
        """
            returns an orientation whose x-axis points from the head to the camera, and whose y-axis points in the -y in the camera frame.
        """
        # Compute the forward vector (from head to camera)
        forward = np.array([-translation[0], -translation[1], -translation[2]])
        forward /= np.linalg.norm(forward)

        # Define the up vector in the camera frame
        up = np.array([0, -1, 0])

        # Compute the right vector
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)

        # Recompute the up vector to ensure orthogonality
        up = np.cross(right, forward)

        # Create rotation matrix
        rotation_matrix = np.eye(4)
        rotation_matrix[:3, 0] = forward
        rotation_matrix[:3, 1] = up
        rotation_matrix[:3, 2] = right

        # Convert to quaternion
        quaternion = R.from_matrix(rotation_matrix[:3, :3]).as_quat()  # Returns [x, y, z, w]
        return quaternion

    def publish_head(self, translation, stamp=None):
        t = TransformStamped()
        t.header.stamp = stamp if stamp is not None else self.get_clock().now().to_msg()
        t.header.frame_id = self.camera_frame_id
        t.child_frame_id = "detected_face"
        t.transform.translation.x = float(translation[0])
        t.transform.translation.y = float(translation[1])
        t.transform.translation.z = float(translation[2])
        orientation = self.get_head_rotation(translation)
        t.transform.rotation.x = float(orientation[0])
        t.transform.rotation.y = float(orientation[1])
        t.transform.rotation.z = float(orientation[2])
        t.transform.rotation.w = float(orientation[3])

        self.tf_broadcaster.sendTransform(t)

def main(args=None):
    rclpy.init(args=args)
    node = HeadPosePublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down node.")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
