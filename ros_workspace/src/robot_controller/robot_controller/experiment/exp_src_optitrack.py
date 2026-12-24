#do it proper
from datetime import datetime
import threading
import time
import traceback
import os
import numpy as np
import cv2

import rclpy
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from scipy.spatial.transform import Rotation as R
import collections
import matplotlib.pyplot as plt

from std_msgs.msg import Bool, Float32MultiArray, String
from sensor_msgs.msg import Image, CameraInfo

from .exp_config import *
from robot_control.new_controller import spin_thread, CubicSplineController
from breathing_gazing.breathe_and_gazing import BreatheAndGazeController
import utilities.linear_algebra as la
import utilities.control_and_filters as cf
import ur5e_kinematic.ur5e_kinematics as ur5e_kinematics


class ExperimentController(BreatheAndGazeController):
    def init_interaction_stuff(self):        
        self.handover_orientation = np.array([0.8001031, 0.3314136, 0.1913417, 0.4619398])
        self.handover_position = np.array([0.4, -0.6, 0.5])
        
        use_mock_hand = False
        self.hand_frame = "rigid_body_9"
        if use_mock_hand:
            self.hand_frame = "mock_hand"
        self.hand_position_smoother = cf.VectorLinearFilter(alpha=0.1, dimension=3)
        
        if self.use_helmet:
            while self.helmet_pose is None:
                self.get_logger().warn(f"Waiting for helmet pose to be available...")
                rclpy.spin_once(self, timeout_sec=1.0)
        
        if self.using_mocap_directly:
            while self.gauntlet_pose is None:
                self.get_logger().warn(f"Waiting for gauntlet pose to be available...")
                rclpy.spin_once(self, timeout_sec=1.0)
            while self.helmet_pose is None:
                self.get_logger().warn(f"Waiting for helmet pose to be available...")
                rclpy.spin_once(self, timeout_sec=1.0)
            while self.mocap_markers is None:
                self.get_logger().warn(f"Waiting for mocap markers to be available...")
                rclpy.spin_once(self, timeout_sec=1.0)
        
        self.hand_position_smoother.set_value(self.get_hand_position_in_world()/self.hand_position_smoother.alpha)
        
        self.handover_take_maf = cf.MovingAverageFilter(window_size=self.control_rate * 1)
        self.object_taken_from_hand = False
        
        self.human_holding_object = False
        self.humanheld_object_color = None
        self.humanheld_object_position = None
            
    def init_camera_node(self):
        self._cam_node = rclpy.create_node("wrist_cam_grabber")
        cam_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self._cam_sub = self._cam_node.create_subscription(
            Image, "/yifan/wrist/color/image_raw", lambda _: None, cam_qos
        )
        self._cam_info_sub = self._cam_node.create_subscription(
            CameraInfo, "/yifan/wrist/color/camera_info", lambda _: None, cam_qos
        )
        self._wrist_cam_intrinsics = None  # (fx, fy, cx, cy, width, height)

        # wrist_3_link -> wrist_yifan_camera_link (from transformations.json)
        T_w3_from_cam = np.eye(4)
        T_w3_from_cam[:3, :3] = R.from_quat(
            [0.4981536, 0.49781276, 0.50547622, -0.49851704]
        ).as_matrix()
        T_w3_from_cam[:3, 3] = [0.0197, 0.0776, 0.0257]

        # D435i camera_link -> camera_color_optical_frame (+14.8 mm RGB offset along +Y_cam)
        T_cam_from_opt = np.array([
            [ 0.0,  0.0, 1.0, 0.0   ],
            [-1.0,  0.0, 0.0, 0.0148],
            [ 0.0, -1.0, 0.0, 0.0   ],
            [ 0.0,  0.0, 0.0, 1.0   ],
        ])
        self._w3_to_color_opt = np.linalg.inv(T_w3_from_cam @ T_cam_from_opt)
        self._try_load_wrist_cam_intrinsics()
        
        self._pose_history = collections.deque(maxlen=150)  # 300 ms history at 500 Hz

    def _try_load_wrist_cam_intrinsics(self):
        if self._wrist_cam_intrinsics is not None or self._cam_info_sub is None:
            return
        msg = None
        with self._cam_info_sub.handle:
            while True:
                info = self._cam_info_sub.handle.take_message(
                    self._cam_info_sub.msg_type, self._cam_info_sub.raw
                )
                if info is None:
                    break
                msg = info[0]
        if msg is not None and msg.k[0] > 0:
            self._wrist_cam_intrinsics = (
                float(msg.k[0]),
                float(msg.k[4]),
                float(msg.k[2]),
                float(msg.k[5]),
                int(msg.width),
                int(msg.height),
            )
            self.get_logger().info(
                f"Loaded wrist camera intrinsics: fx={msg.k[0]:.1f}, fy={msg.k[4]:.1f}, "
                f"cx={msg.k[2]:.1f}, cy={msg.k[5]:.1f} ({msg.width}x{msg.height})"
            )
            self._cam_node.destroy_subscription(self._cam_info_sub)
            self._cam_info_sub = None
            
    def __init__(self, name = "experiment_controller", use_helmet=True, use_fake_target=False, use_face_detection=False, do_breathing=True, do_gazing=True):
        super().__init__(name, use_helmet=use_helmet, use_fake_target=use_fake_target, use_face_detection=use_face_detection, do_breathing=do_breathing, do_gazing=do_gazing)
        
        self.state = 0
        self.prev_tick_state = 0
        self.prev_active_state = 0
        
        self.camera_towards_board_quat = np.array(la.rotation_matrix_to_quaternion((la.rot_x_homogeneous_matrix(np.pi) @ la.rot_z_homogeneous_matrix(-np.pi/4))[:3, :3]))
        
        self.experiment_signals_topic = EXPERIMENT_SIGNALS_TOPIC
        self.experiment_signals_publisher = self.create_publisher(String, self.experiment_signals_topic, 10)        
        
        self.using_mocap_directly = True
        self.init_interaction_stuff()
        self.init_camera_node()
        
        self.base_avoidance_scaler = cf.LinearScaler(min_input=0.2, max_input=0.4, min_output=3.0, max_output=1)
                
        self.get_logger().info(f"ExperimentController initialized for {SESSION_TYPE} session.")
    
    def init_log_buffers(self):        
        super().init_log_buffers()
        
        self.handover_take_maf_effort_buffer = []
        self.handover_take_current_effort_buffer = []
        self.log_handover_take_effort = False
        
        self.color_detector_gaze_error_buffer = []
        self.log_color_detector_gaze_error = False
    
#camera and color detection helpers
    def save_rgb_image(
        self,
        rgb_image,
        save_dir="/home/kovan/USTA1.1/data/recordings/color_crops",
        filename=None,
    ):
        """
        Saves an RGB uint8 numpy image to disk as a PNG and returns the saved file path.
        """
        if rgb_image is None:
            self.get_logger().warn("save_rgb_image received None; nothing saved.")
            return None

        os.makedirs(save_dir, exist_ok=True)
        if filename is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"wrist_crop_{stamp}.png"
        elif not filename.lower().endswith((".png", ".jpg", ".jpeg")):
            filename = f"{filename}.png"

        filepath = os.path.join(save_dir, filename)
        # cv2.imwrite expects BGR channel order:
        cv2.imwrite(filepath, rgb_image[:, :, ::-1])
        self.get_logger().info(f"Saved wrist RGB image to: {filepath}")
        return filepath
    
    def record_pose_history(self):
        obj_pos = self.humanheld_object_position
        self._pose_history.append((
            time.perf_counter(),
            self.joint_states_global["pos"].copy(),
            None if obj_pos is None else obj_pos.copy(),
        ))

    def _lookup_pose_at(self, target_perf_time):
        if not self._pose_history:
            return self.joint_states_global["pos"], self.humanheld_object_position
        best_entry = min(self._pose_history, key=lambda item: abs(item[0] - target_perf_time))
        q_hist, obj_hist = best_entry[1], best_entry[2]
        if obj_hist is None:
            obj_hist = self.humanheld_object_position
        return q_hist, obj_hist

    def get_camera_angular_speed(self):
        """True Cartesian angular speed (rad/s) of the wrist camera (cancels breathing counter-rotation)."""
        omega_base = self.get_jacobian_matrix()[3:6, :] @ self.joint_states_global["vels"]
        return float(np.linalg.norm(omega_base))

    def project_world_to_wrist_pixel(
        self,
        position=None,
        joint_pos=None,
        z_offset=-0.025,
        patch_size_m=(0.035, 0.045),
        min_px=24,
        max_px=260,
        padding_px=50,
        margin_px=10,
    ):
        """
        Projects a 3D world coordinate into the wrist RGB image using `joint_pos` (or live joints).
        Returns ((u, v), (crop_h, crop_w)) if inside the frame, or None if behind/out-of-frame.
        """
        if position is None:
            position = self.humanheld_object_position
        if position is None:
            return None
        if joint_pos is None:
            joint_pos = self.joint_states_global["pos"]

        self._try_load_wrist_cam_intrinsics()
        fx, fy, cx, cy, img_w, img_h = (
            self._wrist_cam_intrinsics or (920.0, 920.0, 640.0, 360.0, 1280, 720)
        )

        p_world_h = np.array([position[0], position[1], position[2] + z_offset, 1.0])
        p_base_h = self.world_to_base_homogeneous @ p_world_h
        base_to_w3 = ur5e_kinematics.get_inverse_ee_transformation(joint_pos)
        p_opt = (self._w3_to_color_opt @ (base_to_w3 @ p_base_h))[:3]

        z_opt = float(p_opt[2])
        if z_opt <= 0.12:
            return None

        u = int(round(fx * (p_opt[0] / z_opt) + cx))
        v = int(round(fy * (p_opt[1] / z_opt) + cy))

        if isinstance(patch_size_m, (tuple, list, np.ndarray)):
            crop_h = int(np.clip(round(fy * patch_size_m[0] / z_opt) + padding_px, min_px, min(max_px, img_h)))
            crop_w = int(np.clip(round(fx * patch_size_m[1] / z_opt) + padding_px, min_px, min(max_px, img_w)))
        else:
            crop_h = int(np.clip(round(fy * patch_size_m / z_opt) + padding_px, min_px, min(max_px, img_h)))
            crop_w = int(np.clip(round(fx * patch_size_m / z_opt) + padding_px, min_px, min(max_px, img_w)))

        half_w = crop_w // 2 + margin_px
        half_h = crop_h // 2 + margin_px
        if not ((half_w <= u < img_w - half_w) and (half_h <= v < img_h - half_h)):
            return None

        return (u, v), (crop_h, crop_w)

    def grab_wrist_projected_crop(self, padding_px=50, debug_draw_box=False):
        """
        Pulls the newest wrist camera frame, looks up (joint_pos, object_pos) at that frame's
        exact exposure timestamp, and crops around the projected (u, v).
        Returns (img, (u, v)) or (None, None) if no new frame or object wasn't in FOV at exposure.
        """
        latest_msg = None
        with self._cam_sub.handle:
            while True:
                info = self._cam_sub.handle.take_message(self._cam_sub.msg_type, self._cam_sub.raw)
                if info is None:
                    break
                latest_msg = info[0]

        if latest_msg is None:
            return None, None

        now_epoch = time.time()
        now_perf = time.perf_counter()
        msg_epoch = latest_msg.header.stamp.sec + latest_msg.header.stamp.nanosec * 1e-9
        age = now_epoch - msg_epoch
        if not (0.002 <= age <= 0.250):
            age = 0.055  # fallback if camera stamp uses device hardware clock

        q_hist, obj_hist = self._lookup_pose_at(now_perf - age)
        proj = self.project_world_to_wrist_pixel(
            position=obj_hist,
            joint_pos=q_hist,
            padding_px=padding_px,
        )
        if proj is None:
            return None, None

        (cx_px, cy_px), (crop_h, crop_w) = proj
        h, w = latest_msg.height, latest_msg.width
        img = np.frombuffer(latest_msg.data, dtype=np.uint8).reshape(h, w, 3)

        crop_h = min(h, max(1, crop_h))
        crop_w = min(w, max(1, crop_w))
        y0 = int(np.clip(cy_px - crop_h // 2, 0, h - crop_h))
        x0 = int(np.clip(cx_px - crop_w // 2, 0, w - crop_w))

        if debug_draw_box:
            rgb_full = img[:, :, ::-1].copy() if latest_msg.encoding == "bgr8" else img.copy()
            cv2.rectangle(rgb_full, (x0, y0), (x0 + crop_w, y0 + crop_h), (0, 255, 255), 2)
            cv2.drawMarker(rgb_full, (cx_px, cy_px), (255, 0, 255), cv2.MARKER_CROSS, 12, 2)
            return rgb_full, (cx_px, cy_px)

        crop = img[y0 : y0 + crop_h, x0 : x0 + crop_w]
        rgb_crop = crop[:, :, ::-1].copy() if latest_msg.encoding == "bgr8" else crop.copy()
        return rgb_crop, (cx_px, cy_px)

    def classify_object_color(self, crops, reject_curtain=True):
        """
        Classifies object color across RGB crops using a 2D center-weighted Gaussian in HSV space,
        masking out unsaturated white/grey background, mocap curtain, and skin tones.
        Adjust `color_hsv_ranges` to match your exact cylinder set (OpenCV H: 0..179, S/V: 0..255).
        """
        if not crops:
            return None

        color_hsv_ranges = {
            "red":    [((0, 75, 40), (5, 255, 255)), ((6, 135, 40), (10, 255, 255)), ((168, 70, 40), (179, 255, 255))],
            "yellow": [((18, 65, 90), (38, 255, 255))],
            "blue":   [((98, 65, 35), (135, 255, 255))],
        }
        scores = {name: 0.0 for name in color_hsv_ranges}

        for rgb in crops:
            h, w = rgb.shape[:2]
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

            yy, xx = np.ogrid[:h, :w]
            cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
            sy, sx = max(1.0, 0.28 * h), max(1.0, 0.28 * w)
            weights = np.exp(-0.5 * (((yy - cy) / sy) ** 2 + ((xx - cx) / sx) ** 2))

            # Reject low-saturation white wall/board/marker and dark shadows
            valid = (hsv[:, :, 1] >= 60) & (hsv[:, :, 2] >= 35)
            # Reject teal-green mocap curtain (RGB ~ [0, 141, 98] -> H ~ 81, S ~ 255)
            if reject_curtain:
                valid &= ~((hsv[:, :, 0] >= 73) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 150))

            weights = weights * valid

            for name, ranges in color_hsv_ranges.items():
                mask = np.zeros((h, w), dtype=bool)
                for lo, hi in ranges:
                    mask |= (
                        (hsv[:, :, 0] >= lo[0]) & (hsv[:, :, 0] <= hi[0]) &
                        (hsv[:, :, 1] >= lo[1]) & (hsv[:, :, 1] <= hi[1]) &
                        (hsv[:, :, 2] >= lo[2]) & (hsv[:, :, 2] <= hi[2])
                    )
                scores[name] += float(weights[mask].sum())

        best_color, best_score = max(scores.items(), key=lambda kv: kv[1])
        return best_color if best_score > 1.0 else "unknown"

    def grab_wrist_rgb_latest(self, crop_size=240, center_uv=None, debug_draw_box=False):
        """
        Pulls the newest wrist camera frame and returns an RGB crop centered at `center_uv`
        (or image center if None). If `debug_draw_box=True`, returns the full RGB frame with
        the crop box and (u, v) crosshair drawn on it for visual calibration verification.
        """
        latest_msg = None
        with self._cam_sub.handle:
            while True:
                info = self._cam_sub.handle.take_message(self._cam_sub.msg_type, self._cam_sub.raw)
                if info is None:
                    break
                latest_msg = info[0]

        if latest_msg is None:
            return None

        h, w = latest_msg.height, latest_msg.width
        img = np.frombuffer(latest_msg.data, dtype=np.uint8).reshape(h, w, 3)

        if crop_size is None:
            return img[:, :, ::-1].copy() if latest_msg.encoding == "bgr8" else img.copy()

        if isinstance(crop_size, int):
            crop_h = crop_w = crop_size
        else:
            crop_h, crop_w = int(crop_size[0]), int(crop_size[1])
        crop_h = min(h, max(1, crop_h))
        crop_w = min(w, max(1, crop_w))

        cx_px = (w // 2) if center_uv is None else int(center_uv[0])
        cy_px = (h // 2) if center_uv is None else int(center_uv[1])
        y0 = int(np.clip(cy_px - crop_h // 2, 0, h - crop_h))
        x0 = int(np.clip(cx_px - crop_w // 2, 0, w - crop_w))

        if debug_draw_box:
            rgb_full = img[:, :, ::-1].copy() if latest_msg.encoding == "bgr8" else img.copy()
            cv2.rectangle(rgb_full, (x0, y0), (x0 + crop_w, y0 + crop_h), (0, 255, 255), 2)
            cv2.drawMarker(rgb_full, (cx_px, cy_px), (255, 0, 255), cv2.MARKER_CROSS, 12, 2)
            return rgb_full

        crop = img[y0 : y0 + crop_h, x0 : x0 + crop_w]
        return crop[:, :, ::-1].copy() if latest_msg.encoding == "bgr8" else crop.copy()
    
#experiment helpers and signaling
    def send_experiment_signal(self, signal):
        msg = String()
        msg.data = signal
        self.experiment_signals_publisher.publish(msg)
        self.get_logger().info(f"Sent experiment signal: {signal}")
    
    def change_state(self, state):
        self.state = state
    
#pose and related helpers
    def create_gaze_frame(self, position_in_base):
        """
        Creates a frame at the given position which has a X axis pointing directly towards the robot base, and a Z axis pointing in
        the positive direction of the robot base's Z axis(according to right hand rule) which is parallel to the ground(XY plane of robot base).
        Practical for specifying a frame to gaze at since these choices were made to mimic the helmet's frame while the wearer is looking at the robot base.

        Args:
            position_in_base (_type_): 3D position in the robot base frame where the frame should be created.

        Returns:
            tuple: A tuple containing the position and orientation of the created frame in the world frame.
        """
        frame_position_in_world = self.base_to_world_homogeneous @ np.array([position_in_base[0], position_in_base[1], position_in_base[2], 1.0]).T
        frame_position_in_world = frame_position_in_world[:3]
        
        frame_orientation_y = np.array([0.0, 0.0, 1.0])
        frame_orientation_x = -(position_in_base)/np.linalg.norm(position_in_base)
        frame_orientation_z = np.cross(frame_orientation_x, frame_orientation_y)
        frame_orientation_y = np.cross(frame_orientation_z, frame_orientation_x)
        frame_orientation_y /= np.linalg.norm(frame_orientation_y)
        frame_orientation_z /= np.linalg.norm(frame_orientation_z)
        
        frame_orientation = np.eye(3)
        frame_orientation[:, 0] = frame_orientation_x
        frame_orientation[:, 1] = frame_orientation_y
        frame_orientation[:, 2] = frame_orientation_z
        frame_orientation_in_world = self.base_to_world_homogeneous[:3, :3] @ frame_orientation
               
        #self.publish_arrow(start_pos=frame_position_in_world, end_pos=frame_position_in_world + 0.5 * frame_orientation_in_world[:, 0], frame="world", id=50, color=(1.0, 0.0, 0.0, 1.0))
        #self.publish_arrow(start_pos=frame_position_in_world, end_pos=frame_position_in_world + 0.5 * frame_orientation_in_world[:, 1], frame="world", id=51, color=(0.0, 1.0, 0.0, 1.0))
        #self.publish_arrow(start_pos=frame_position_in_world, end_pos=frame_position_in_world + 0.5 * frame_orientation_in_world[:, 2], frame="world", id=52, color=(0.0, 0.0, 1.0, 1.0))
        #self.publish_ball(frame_position_in_world, frame="world", marker_id=53, color=(1.0, 1.0, 0.0, 1.0))
        
        frame_orientation_in_world = R.from_matrix(frame_orientation_in_world).as_quat()  
    
        return frame_position_in_world, frame_orientation_in_world

    def create_downwards_frame(self, position_in_base):
        """
        Creates a frame at the given position which has a Z axis pointing downwards, and a Y axis pointing away 
        from the robot base but parallel to the ground(XY plane of robot base). Practical for specifying a pickup or dropoff frame since 
        the gripper would be pointing downwards(due to Z) and the camera would not be between the base and the gripper(due to Y).

        Args:
            position_in_base (_type_): 3D position in the robot base frame where the frame should be created.

        Returns:
            tuple: A tuple containing the position and orientation of the created frame in the world frame.
        """
        frame_position_in_world = self.base_to_world_homogeneous @ np.array([position_in_base[0], position_in_base[1], position_in_base[2], 1.0]).T
        frame_position_in_world = frame_position_in_world[:3]
               
        frame_orientation_z = np.array([0.0, 0.0, -1.0])
        frame_orientation_y = position_in_base/np.linalg.norm(position_in_base)
        frame_orientation_x = np.cross(frame_orientation_y, frame_orientation_z)
        frame_orientation_x /= np.linalg.norm(frame_orientation_x)
        frame_orientation_y = np.cross(frame_orientation_z, frame_orientation_x)
        frame_orientation_y /= np.linalg.norm(frame_orientation_y)
        
        frame_orientation = np.eye(3)
        frame_orientation[:, 0] = frame_orientation_x
        frame_orientation[:, 1] = frame_orientation_y
        frame_orientation[:, 2] = frame_orientation_z
        frame_orientation_in_world = self.base_to_world_homogeneous[:3, :3] @ frame_orientation
               
        #self.publish_arrow(start_pos=frame_position_in_world, end_pos=frame_position_in_world + 0.5 * frame_orientation_in_world[:, 0], frame="world", id=64, color=(1.0, 0.0, 0.0, 1.0))
        #self.publish_arrow(start_pos=frame_position_in_world, end_pos=frame_position_in_world + 0.5 * frame_orientation_in_world[:, 1], frame="world", id=65, color=(0.0, 1.0, 0.0, 1.0))
        #self.publish_arrow(start_pos=frame_position_in_world, end_pos=frame_position_in_world + 0.5 * frame_orientation_in_world[:, 2], frame="world", id=66, color=(0.0, 0.0, 1.0, 1.0))
        #self.publish_ball(frame_position_in_world, frame="world", marker_id=67, color=(1.0, 1.0, 0.0, 1.0))
        
        frame_orientation_in_world = R.from_matrix(frame_orientation_in_world).as_quat()
        
        return frame_position_in_world, frame_orientation_in_world
    
    def create_outwards_frame(self, position_in_base):
        """
        Creates a frame at the given position which has Z axis pointing away from the robot base, and a Y axis pointing upwards.
        Practical for specifying a frame to hand objects over.

        Args:
            position_in_base (_type_): 3D position in the robot base frame where the frame should be created.

        Returns:
            tuple: A tuple containing the position and orientation of the created frame in the base frame.
        """
        frame_position_in_base = position_in_base.copy()
        frame_position_in_base[2] = 0.0 
        
        frame_orientation_y = np.array([0.0, 0.0, 1.0])
        frame_orientation_z = frame_position_in_base/np.linalg.norm(frame_position_in_base)
        frame_orientation_x = np.cross(frame_orientation_y, frame_orientation_z)
        frame_orientation_y = np.cross(frame_orientation_z, frame_orientation_x)
        frame_orientation_y /= np.linalg.norm(frame_orientation_y)
        frame_orientation_x /= np.linalg.norm(frame_orientation_x)
        frame_orientation_z /= np.linalg.norm(frame_orientation_z)
        
        frame_orientation = np.eye(3)
        frame_orientation[:, 0] = frame_orientation_x
        frame_orientation[:, 1] = frame_orientation_y
        frame_orientation[:, 2] = frame_orientation_z
               
        #self.publish_arrow(start_pos=position_in_base, end_pos=position_in_base + 0.5 * frame_orientation[:, 0], frame=self.base, id=50, color=(1.0, 0.0, 0.0, 1.0))
        #self.publish_arrow(start_pos=position_in_base, end_pos=position_in_base + 0.5 * frame_orientation[:, 1], frame=self.base, id=51, color=(0.0, 1.0, 0.0, 1.0))
        #self.publish_arrow(start_pos=position_in_base, end_pos=position_in_base + 0.5 * frame_orientation[:, 2], frame=self.base, id=52, color=(0.0, 0.0, 1.0, 1.0))
        #self.publish_ball(position_in_base, frame=self.base, marker_id=53, color=(1.0, 1.0, 0.0, 1.0))
        
        frame_orientation_in_base = R.from_matrix(frame_orientation).as_quat()  
    
        return position_in_base, frame_orientation_in_base
    
    def get_hand_position_in_world(self):
        hand_transform = self.gauntlet_pose
        hand_position_in_world = np.array([hand_transform[0], hand_transform[1], hand_transform[2]])
        #hand_position_in_world += np.array([0.0, 0.025, 0.0])  # Empirical correction for Optitrack discrepancies 
        hand_position_in_world = self.correct_optitrack_position(hand_position_in_world)
        #hand_position_in_world = self.hand_position_smoother.filter(hand_position_in_world)
        return hand_position_in_world

    def get_hand_position_in_base(self):
        hand_position_in_world = self.get_hand_position_in_world()
        hand_position_in_world_homogeneous = np.array([hand_position_in_world[0], hand_position_in_world[1], hand_position_in_world[2], 1.0]).T
        hand_position_in_base = (self.world_to_base_homogeneous @ hand_position_in_world_homogeneous)[:3]
        return hand_position_in_base
            
    def get_placement_position(self):
        return np.array([0.0, 0.5, 0.1])  # Example placement position in base frame

    def calculate_downward_handover_pose(self):
        hand_in_base_position = self.get_hand_position_in_base()
        hand_in_base_position[2] += 0.07  # Raise the hand position slightly to avoid collision
        hand_in_world_position, handover_orientation_in_world = self.create_downwards_frame(hand_in_base_position)
        hand_in_base_position = (self.world_to_base_homogeneous @ np.array([hand_in_world_position[0], hand_in_world_position[1], hand_in_world_position[2], 1.0]).T)[:3]
        handover_orientation = R.from_matrix(self.world_to_base_3x3 @ R.from_quat(handover_orientation_in_world).as_matrix()).as_quat()
        
        return hand_in_base_position, handover_orientation
    
    def calculate_outward_handover_give_pose(self):
        hand_in_base_position = self.get_hand_position_in_base()
        hand_in_base_position[2] += 0.025  # Raise the hand position slightly to avoid collision
        hand_in_base_position, handover_orientation_in_base = self.create_outwards_frame(hand_in_base_position)
        
        return hand_in_base_position, handover_orientation_in_base

    def calculate_outward_handover_take_pose(self, marker_position=None):
        if marker_position is None:
            target_position = self.get_hand_position_in_base()
            target_position[2] += 0.035
        else:
            target_position = self.world_to_base_homogeneous @ np.array([marker_position[0], marker_position[1], marker_position[2], 1.0]).T
            target_position = target_position[:3]
            target_position[2] -= 0.025

        target_position, handover_orientation_in_base = self.create_outwards_frame(target_position)
        
        return target_position, handover_orientation_in_base

    def get_tangential_direction(self, start_point=None, end_point=None):
        """
        Calculates the direction tangential to a circle centered at the base.

        Args:
            start_point (np.array): The starting point of the path in base frame, defaults to eef position.
            end_point (np.array): The ending point of the path in base frame.
        Returns:
            np.array: The tangential direction vector.
        """
        if start_point is None:
            start_point = self.get_current_coordinate()
        if end_point is None:
            raise ValueError("End point must be provided to calculate tangential direction.")
        
        start_point_projected_normalized = start_point * np.array([1.0, 1.0, 0.0])
        start_point_projected_normalized /= np.linalg.norm(start_point_projected_normalized)
        end_point_projected_normalized = end_point * np.array([1.0, 1.0, 0.0])
        end_point_projected_normalized /= np.linalg.norm(end_point_projected_normalized)
        left_vector = np.cross(start_point_projected_normalized, np.array([0.0, 0.0, -1.0]))
        left_vector /= np.linalg.norm(left_vector)
        is_end_to_the_left = np.sign(np.cross(start_point_projected_normalized, end_point_projected_normalized)[2])
        how_close_is_the_path_to_the_base = self.how_close_is_the_path_to_the_base(start_point, end_point)
        left_vector *= is_end_to_the_left 
        left_vector *= self.base_avoidance_scaler.scale(how_close_is_the_path_to_the_base)
        
        return left_vector

    def how_close_is_the_path_to_the_base(self, start_point, end_point, base_position=np.array([0.0, 0.0])):
        """
        Checks how close the 2D straight line path from start_point to end_point comes to the robot base.

        Args:
            start_point (np.array): The starting point of the path in base frame.
            end_point (np.array): The ending point of the path in base frame.
            base_position (np.array): The position of the robot base in the same frame.
        Returns:
            float: The minimum distance from the path to the robot base.
        """
        
        start_point_2d = start_point[:2]
        end_point_2d = end_point[:2]
        
        x1, y1 = start_point_2d
        x2, y2 = end_point_2d
        x0, y0 = base_position
        
        distance = abs((y2-y1)* x0 - (x2-x1)* y0 + x2*y1 - y2*x1) / np.sqrt((y2-y1)**2 + (x2-x1)**2)
        return distance     
    
    def correct_optitrack_position(self, object_position):
        """
        For some reason, the Optitrack system reports positions that are slightly off from the actual positions.
        This function attempts to correct the reported position based on observed discrepancies.
        The 'corrections' here are empirically determined and may need to be adjusted based on further observations.
        
        Args:
            object_position (np.array): The position reported by the Optitrack system.
        Returns:
            np.array: The corrected position.        
        """
        return object_position  # Currently bypassing correction since new calibration seems to have fixed the issue. Uncomment below if needed.
        
        corrected_poisiton = object_position + np.array([0.0035, 0.025, 0.016])

        y_position = corrected_poisiton[1]

        corrected_poisiton[0] += ((y_position - (-0.61)) / (1.45)) * 0.001
        corrected_poisiton[2] += ((y_position - (-0.15)) / (1.00)) * -0.015
        corrected_poisiton[1] += ((y_position - (0.15)) / (-0.84)) * -0.010

        return corrected_poisiton
    
#gaze functions
    def look_at_point_in_base(self, point_in_base):
        gaze_velocities = np.ones(4)
            
        target_position_in_world, target_orientation_in_world = self.create_gaze_frame(point_in_base)
        
        set_joint_positions = np.array([0.0, -np.pi/2, -np.pi/2, -np.pi*3/8, 0.0, -np.pi])
        total_error = np.ones(4)
        gaze_takeover = False
        set_velocity_coefficient = 0.8
        while np.linalg.norm(total_error) > 0.05 and rclpy.ok():
            gaze_velocities, _, total_error = self.get_gaze_velocities(target_position=target_position_in_world,
                                                            target_orientation=target_orientation_in_world,
                                                            waist_ratio=0.35,
                                                            joint_limits=np.array([0.7, 1.0, 1.0, 2.5])
                                                            )
                        
            total_error = np.array(total_error)[:3]
                                    
            total_velocities = np.array([   gaze_velocities[0] / set_velocity_coefficient,
                                            set_joint_positions[1] - self.joint_states_global["pos"][1],
                                            set_joint_positions[2] - self.joint_states_global["pos"][2],
                                            set_joint_positions[3] - self.joint_states_global["pos"][3],
                                            0.0,
                                            set_joint_positions[5] - self.joint_states_global["pos"][5]]) * set_velocity_coefficient
                        
            if not gaze_takeover and total_error[0] <= 0.1 and abs(set_joint_positions[3] - self.joint_states_global["pos"][3]) <= 0.1:
                gaze_takeover = True
            
            if gaze_takeover:
                total_velocities[3] = gaze_velocities[1]
                total_velocities[4] = gaze_velocities[2]
                
            self.publish_velocity_command(total_velocities * 0.6)
                   
            self.ros_rate.sleep()
            
        self.stop_movement()
        self.get_logger().info(f"Gaze completed. Final Total Error: {total_error}, Total Error Norm: {np.linalg.norm(total_error):.2f}")
    
    def look_at_point_in_world(self, point_in_world):
        point_in_base = (self.world_to_base_homogeneous @ np.array([point_in_world[0], point_in_world[1], point_in_world[2], 1.0]).T)[:3]
        self.look_at_point_in_base(point_in_base)
    
    def gaze_velocities_at_frame(self, frame_name="rigid_body_9", publish_marker=True):
        frame_transform = self.tfBuffer.lookup_transform("world", frame_name, rclpy.time.Time())
        frame_position = np.array([frame_transform.transform.translation.x,
                                      frame_transform.transform.translation.y,
                                      frame_transform.transform.translation.z])
        
        corrected_frame_position = self.correct_optitrack_position(frame_position)
        if publish_marker:
            self.publish_ball(position=frame_position, frame="world", marker_id=27, color=(1.0, 0.0, 0.0, 1.0), radius=0.007)
            self.publish_ball(position=corrected_frame_position, frame="world", marker_id=28, color=(0.0, 1.0, 1.0, 1.0), radius=0.007)
        
        gaze_orientation = self.create_gaze_frame(frame_position)[1]
        
        gaze_velocities, _, _ = self.get_gaze_velocities(target_position=frame_position,
                                                         target_orientation=gaze_orientation)

        return gaze_velocities

#object helpers
    def discover_object(self):
        """
        Searches the TF tree for markers that are within the defined REACHABLE_DISTANCE and PICK_UP_HEIGHT range, 
        and returns the position of the first suitable object found in world frame.

        Returns:
            marker_position (np.array): The position of the object to pick up in world frame, or None if no suitable object is found.
        """
                
        try:
            marker_frames = self.mocap_markers
            
            if marker_frames is None or self.gauntlet_pose is None:
                self.get_logger().warn("No marker frames found from mocap.")
                return None
            
            for i, marker_position in marker_frames.items():
                marker_position = self.correct_optitrack_position(marker_position)
                
                hand_position = self.get_hand_position_in_world()
                
                if self.is_object_holdable(marker_position, hand_position):
                    self.get_logger().info(f"Found object to pick up: marker_{i} at position {marker_position}")
                    #self.publish_ball(marker_position, frame=self.world, marker_id=99, color=(1.0, 0.0, 0.0, 1.0))
                    return marker_position
                        
        except Exception as e:
            self.get_logger().error(f"Error while fetching frames: {e}")
            return None
        
        self.get_logger().warn("No suitable object found to pick up.")
        return None
      
    def is_in_bin(self, position_in_world): #TODO: implement a proper check based on the bin's dimensions and position
        return False
      
    def is_object_holdable(self, object_position, hand_position=None):
        """
        Checks if the object is holdable in its current state.

        Args:
            object_position (np.array): The position of the object in world frame.

        Returns:
            bool: True if the object is holdable, False otherwise.
        """
        object_height = object_position[2]
        distance_to_base = np.linalg.norm(self.base_position_in_world[:2] - object_position[:2])
        
        if object_height < PICK_UP_MIN_HEIGHT or object_height > PICK_UP_MAX_HEIGHT:
            return False
        
        if distance_to_base > MAX_REACHABLE_DISTANCE:
            return False
            
        if self.is_in_bin(object_position):
            return False
        
        if hand_position is not None:
            distance_to_hand = np.linalg.norm(hand_position - object_position)
            if distance_to_hand < MIN_DISTANCE_TO_HAND:
                return False
        
        return True

    def is_in_handover_safebox(self, position_in_world):
        """
        Checks if the position is in the HANDOVER_SAFEBOX defined in the config.
    
        Args:
            position_in_world (np.array): The position in the world frame.
    
        Returns:
            inside (bool): True if the object is in safebox, False otherwise.
            projection (np.array): Projection of the position to the closest point in the box, the position itself if inside the box.
        """
        pos = np.asarray(position_in_world[:3], dtype=float)
        projection = np.clip(pos, HANDOVER_SAFEBOX_MIN, HANDOVER_SAFEBOX_MAX)

        inside = bool(np.array_equal(pos, projection))
        return inside, projection

#movement and trajectory planners
    def create_hold_csc(self, object_pose=None, speed=None, minimize_wrist_rotation=True):
        """
        Return cubic spline controller that guides the robot to hold an object in the given pose at the given speed.

        Args:
            object_pose (np.array, optional): The position and orientation in the base frame. Defaults to None.
            speed (Float, optional): The speed at which the end effector would be moving. Defaults to None.
        """
        if speed is None:
            speed = self.speed
        
        self.open_gripper_async()
        
        if object_pose is None:
            object_pose = self.discover_object()
            
        if len(object_pose) == 7:
            object_position = object_pose[:3]
            object_orientation = object_pose[3:]
        elif len(object_pose) == 3:
            object_position = object_pose
            object_orientation = self.camera_towards_board_quat
        elif len(object_pose) == 16:
            object_position = object_pose[:3, 3]
            object_orientation_matrix = object_pose[:3, :3]
            object_orientation = R.from_matrix(object_orientation_matrix).as_quat()
        else:
            self.get_logger().error(f"Invalid object_pose length: {len(object_pose)}. Expected either:\n3 (xyz),\n7 (xyz + xyzw),\n16 (4x4 homogeneous matrix).")
            return
        
        if minimize_wrist_rotation:
            #rotate around z by 180 degrees if necessary to prevent unnecessary wrist rotation
            current_orientation_matrix = self.get_current_orientation()
            object_orientation_matrix = R.from_quat(object_orientation).as_matrix()
            object_orientation_matrix_rotated =  object_orientation_matrix @ R.from_euler('z', np.pi).as_matrix()
            
            current_to_object_orientation = R.from_matrix(current_orientation_matrix.T @ object_orientation_matrix).as_rotvec()
            current_to_object_orientation_rotated = R.from_matrix(current_orientation_matrix.T @ object_orientation_matrix_rotated).as_rotvec()
            current_to_object_orientation_norm = np.linalg.norm(current_to_object_orientation)
            current_to_object_orientation_rotated_norm = np.linalg.norm(current_to_object_orientation_rotated)
            
            if current_to_object_orientation_rotated_norm < current_to_object_orientation_norm:
                object_orientation = R.from_matrix(object_orientation_matrix_rotated).as_quat()
        
        current_position = self.get_current_coordinate()
        tangential_direction = self.get_tangential_direction(start_point=current_position, end_point=object_position)
        
        hold_csc = self.create_cubic_spline_controller(start_point=current_position,
                                                        end_point=object_position,
                                                        start_derivative=tangential_direction,  # Example start derivative
                                                        end_derivative=[0.0, 0.0, -0.4],  # Example end derivative
                                                        desired_orientation=object_orientation,
                                                        speed=speed)
        
        return hold_csc    

    def create_place_csc(self, recepticle_position=np.array([0.04, -0.7, 0.2]), speed=None):
        if speed is None:
            speed = self.speed
        
        _, dropoff_orientation = self.create_downwards_frame(recepticle_position)        
        dropoff_orientation = R.from_matrix(self.world_to_base_3x3 @ R.from_quat(dropoff_orientation).as_matrix()).as_quat()
        
        current_position = self.get_current_coordinate()
        tangential_direction = self.get_tangential_direction(start_point=current_position, end_point=recepticle_position)
        if self.get_current_coordinate()[2] < 0.15:
            tangential_direction[2] = 2.0
        else:
            tangential_direction[2] = 0.0
        
        place_csc = self.create_cubic_spline_controller(start_point=self.get_current_coordinate(),
                                                        end_point=recepticle_position,
                                                        start_derivative=tangential_direction,
                                                        end_derivative=[0.0, 0.0, -0.1],
                                                        desired_orientation=dropoff_orientation,
                                                        speed=speed)
        
        return place_csc

    def create_handover_to_hand_csc(self, speed=None):
        if speed is None:
            speed = self.speed
        
        hand_in_base_position, handover_orientation = self.calculate_outward_handover_give_pose()
        
        current_position = self.get_current_coordinate()
        tangential_direction = self.get_tangential_direction(start_point=current_position, end_point=hand_in_base_position)        
        if self.get_current_coordinate()[2] < 0.15:
            tangential_direction[2] = 0.5
        else:
            tangential_direction[2] = 0.0
        
        cubic_spline_controller = self.create_cubic_spline_controller(start_point=current_position,
                                                                      end_point=hand_in_base_position,
                                                                      start_derivative= tangential_direction,#movement_direction * 0.3,  # Example start derivative
                                                                      end_derivative=[0.0, 0.0, -0.2],  # Example end derivative
                                                                      desired_orientation=handover_orientation,
                                                                      speed=speed)
        return cubic_spline_controller

    def create_handover_from_hand_csc(self, speed=None):
        if speed is None:
            speed = self.speed
        
        hand_in_base_position, handover_orientation = self.calculate_outward_handover_take_pose(self.is_in_handover_safebox(self.humanheld_object_position)[1])
        
        current_position = self.get_current_coordinate()
        tangential_direction = self.get_tangential_direction(start_point=current_position, end_point=hand_in_base_position)        
        if self.get_current_coordinate()[2] < 0.15:
            tangential_direction[2] = 0.5
        else:
            tangential_direction[2] = 0.0
        
        cubic_spline_controller = self.create_cubic_spline_controller(start_point=current_position,
                                                                      end_point=hand_in_base_position,
                                                                      start_derivative= tangential_direction,#movement_direction * 0.3,  # Example start derivative
                                                                      end_derivative=[0.0, 0.0, -0.2],  # Example end derivative
                                                                      desired_orientation=handover_orientation,
                                                                      speed=speed)
        return cubic_spline_controller

    def discover_and_create_hold_csc(self, speed=None):
            """
            Discover an object and return the cubic spline controller for holding it.
    
            Args:
                speed (float, optional): The speed at which the robot will move. Defaults to controller speed.
            """
            if speed is None:
                speed = self.speed
                
            object_position = self.discover_object()
            if object_position is None:
                self.get_logger().warn("Can't find and pick up object because no suitable object was found.")
                return None
            
            object_position_in_base = (self.world_to_base_homogeneous @ np.array([object_position[0], object_position[1], object_position[2], 1.0]).T)[:3]
            object_position_in_base[2] -= 0.04
            pickup_orientation = self.create_downwards_frame(object_position_in_base)[1]
            pickup_orientation = R.from_matrix(self.world_to_base_3x3 @ R.from_quat(pickup_orientation).as_matrix()).as_quat()
            pickup_pose = np.concatenate((object_position_in_base, pickup_orientation))
            
            hold_csc = self.create_hold_csc(object_pose=pickup_pose, speed=speed, minimize_wrist_rotation=False)

            return hold_csc

    def take_object_from_hand(self):
        current_effort = self.joint_states_global["effs"][3]
        maf_effort = self.handover_take_maf.filter(current_effort)
        if len(self.handover_take_maf.values) < self.handover_take_maf.window_size:
            return
        if self.log_handover_take_effort:
            self.handover_take_maf_effort_buffer.append(maf_effort)
            self.handover_take_current_effort_buffer.append(current_effort)
        
        if (maf_effort - current_effort) > 0.05:
            self.close_gripper()
            self.object_taken_from_hand = True
        

#deprecated BULLSHIT
    def hold_object(self, object_pose=None, speed=None, minimize_wrist_rotation=True):
        """
        Hold an object in the given pose at the given speed.

        Args:
            object_pose (np.array, optional): The position and orientation in the base frame. Defaults to None.
            speed (Float, optional): The speed at which the end effector would be moving. Defaults to None.
        """
        if speed is None:
            speed = self.speed
        
        self.open_gripper_async()
        
        if object_pose is None:
            object_pose = self.discover_object()
            
        if len(object_pose) == 7:
            object_position = object_pose[:3]
            object_orientation = object_pose[3:]
        elif len(object_pose) == 3:
            object_position = object_pose
            object_orientation = self.camera_towards_board_quat
        elif len(object_pose) == 16:
            object_position = object_pose[:3, 3]
            object_orientation_matrix = object_pose[:3, :3]
            object_orientation = R.from_matrix(object_orientation_matrix).as_quat()
        else:
            self.get_logger().error(f"Invalid object_pose length: {len(object_pose)}. Expected either:\n3 (xyz),\n7 (xyz + xyzw),\n16 (4x4 homogeneous matrix).")
            return
        
        if minimize_wrist_rotation:
            #rotate around z by 180 degrees if necessary to prevent unnecessary wrist rotation
            current_orientation_matrix = self.get_current_orientation()
            object_orientation_matrix = R.from_quat(object_orientation).as_matrix()
            object_orientation_matrix_rotated =  object_orientation_matrix @ R.from_euler('z', np.pi).as_matrix()
            
            current_to_object_orientation = R.from_matrix(current_orientation_matrix.T @ object_orientation_matrix).as_rotvec()
            current_to_object_orientation_rotated = R.from_matrix(current_orientation_matrix.T @ object_orientation_matrix_rotated).as_rotvec()
            current_to_object_orientation_norm = np.linalg.norm(current_to_object_orientation)
            current_to_object_orientation_rotated_norm = np.linalg.norm(current_to_object_orientation_rotated)
            
            if current_to_object_orientation_rotated_norm < current_to_object_orientation_norm:
                object_orientation = R.from_matrix(object_orientation_matrix_rotated).as_quat()
        
        current_position = self.get_current_coordinate()
        movement_direction = (object_position - current_position) * [1.0, 1.0, 0.0]  # Only consider x and y for direction
        movement_direction /= np.linalg.norm(movement_direction)
        
        self.go_to_pose_in_base_with_cubic_spline(desired_coordinate=object_position,
                                                  start_derivative=movement_direction * 0.3,  # Example start derivative
                                                  end_derivative=[0.0, 0.0, -0.2],  # Example end derivative
                                                  desired_orientation=object_orientation,
                                                  speed=speed)  # xyzw quaternion
        
        self.close_gripper()
        self.get_logger().info("Picked up the object.")
    
    def place_object(self, recepticle_position=np.array([0.04, -0.7, 0.2]), speed=None):
        if speed is None:
            speed = self.speed
        
        _, dropoff_orientation = self.create_downwards_frame(recepticle_position)        
        dropoff_orientation = R.from_matrix(self.world_to_base_3x3 @ R.from_quat(dropoff_orientation).as_matrix()).as_quat()
        
        self.go_to_pose_in_base_with_cubic_spline(desired_coordinate=recepticle_position,
                                                  start_derivative=[0.0, 0.0, 0.2],
                                                  end_derivative=[0.0, 0.0, -0.2],
                                                  desired_orientation=dropoff_orientation,
                                                  speed=speed)
        self.open_gripper()
        self.get_logger().info("Placed the object.")

    def hand_object_over_to_table(self, handover_position=None, handover_orientation=None, speed=None):
        if speed is None:
            speed = self.speed
        if handover_position is None:
            handover_position = self.handover_position
        if handover_orientation is None:
            _, handover_orientation = self.create_downwards_frame(handover_position)        
            handover_orientation = R.from_matrix(self.world_to_base_3x3 @ R.from_quat(handover_orientation).as_matrix()).as_quat()
        
        eef_position = self.get_current_coordinate()
        eef_position[2] = 0.0
        eef_position /= np.linalg.norm(eef_position)
        
        left_vector = np.array([1.0, 1.0, 0.0])
        up_sign = 1.0
        if np.dot(eef_position, left_vector) < 0:
            up_sign = -1.0
        
        up_vector = np.array([0.0, 0.0, 1.0 * up_sign])
        tangent_to_the_base_circle = np.cross(eef_position, up_vector)
        tangent_to_the_base_circle /= np.linalg.norm(tangent_to_the_base_circle)
        tangent_to_the_base_circle *= 3
        tangent_to_the_base_circle[2] = 2.0
                
        self.go_to_pose_in_base_with_cubic_spline(desired_coordinate=handover_position,
                                                  start_derivative=tangent_to_the_base_circle,
                                                  end_derivative=left_vector * -0.1 * up_sign,
                                                  desired_orientation=handover_orientation,
                                                  speed=speed)
        self.open_gripper()
        self.get_logger().info("Handed over the object.")
        
        self.close_gripper_async()
        
    def hand_object_over_to_hand(self, speed=None):
        if speed is None:
            speed = self.speed
        
        hand_in_base_position, handover_orientation = self.calculate_outward_handover_give_pose()
        
        current_position = self.get_current_coordinate()
        movement_direction = (hand_in_base_position - current_position) * [1.0, 1.0, 0.0]  # Only consider x and y for direction
        movement_direction /= np.linalg.norm(movement_direction)
        
        cubic_spline_controller = self.create_cubic_spline_controller(start_point=current_position,
                                                                      end_point=hand_in_base_position,
                                                                      start_derivative= [0.0, 0.0, 0.4],#movement_direction * 0.3,  # Example start derivative
                                                                      end_derivative=[0.0, 0.0, -0.2],  # Example end derivative
                                                                      desired_orientation=handover_orientation,
                                                                      speed=speed)
        max_error = 0.001
        current_error = np.linalg.norm(hand_in_base_position - self.get_current_coordinate())
        tick_counter = 1
        while rclpy.ok() and current_error > max_error and cubic_spline_controller.t < 1.0:
            if tick_counter % (self.control_rate//5) == 0:
                tick_counter = 0

                if current_error > 0.05: #stop once the eef is close enough to the hand, to avoid shaking
                    hand_in_base_position, handover_orientation = self.calculate_outward_handover_give_pose()
                    cubic_spline_controller.set_end_point(hand_in_base_position)
                    cubic_spline_controller.set_desired_orientation(handover_orientation)

            velocity_command = cubic_spline_controller.get_cubic_velocities()
            
            pinv_jacobian = self.get_inverse_jacobian()
            velocity_command = pinv_jacobian @ velocity_command
            
            self.publish_velocity_command(velocity_command) 
            
            current_error = np.linalg.norm(hand_in_base_position - self.get_current_coordinate())
            tick_counter += 1
            self.ros_rate.sleep()
        
        self.stop_movement()
        time.sleep(0.5)  # Wait for a moment to ensure the hand has taken the object
        self.open_gripper()        
        self.get_logger().info("Handed over the object to the hand.")

    def discover_and_hold_object(self, speed=None):
        """
        Discover an object and hold it.

        Args:
            speed (float, optional): The speed at which the robot will move. Defaults to controller speed.
        """
        if speed is None:
            speed = self.speed
            
        object_position = self.discover_object()
        if object_position is None:
            self.get_logger().warn("Can't find and pick up object because no suitable object was found.")
            return
        
        object_position_in_base = (self.world_to_base_homogeneous @ np.array([object_position[0], object_position[1], object_position[2], 1.0]).T)[:3]
        object_position_in_base[2] -= 0.04
        pickup_orientation = self.create_downwards_frame(object_position_in_base)[1]
        pickup_orientation = R.from_matrix(self.world_to_base_3x3 @ R.from_quat(pickup_orientation).as_matrix()).as_quat()
        pickup_pose = np.concatenate((object_position_in_base, pickup_orientation))
        
        self.hold_object(object_pose=pickup_pose, speed=speed, minimize_wrist_rotation=False)
    

    def prepare_log_plots(self):
        super().prepare_log_plots()
        
        if hasattr(self, 'handover_take_maf_effort_buffer') and len(self.handover_take_maf_effort_buffer) > 0:
            plt.figure(self.figure_index)
            self.figure_index += 1
            plt.plot(self.handover_take_maf_effort_buffer, label='Handover Take Averaged Effort', color='blue')
            plt.plot(self.handover_take_current_effort_buffer, label='Handover Take Current Effort', color='orange')
            plt.title('Handover Take Effort Over Time')
            plt.xlabel('Time Steps')
            plt.ylabel('Effort Value')
            plt.legend()
            
        if hasattr(self, 'color_detector_gaze_error_buffer') and len(self.color_detector_gaze_error_buffer) > 0:
            plt.figure(self.figure_index)
            self.figure_index += 1
            plt.plot(self.color_detector_gaze_error_buffer, label='Color Detection Gaze Error', color='blue')
            plt.title('Color Detection Gaze Error Over Time')
            plt.xlabel('Time Steps')
            plt.ylabel('Error Norm')
            plt.legend()

        
class apf_generator_from_tf:
    def __init__(self, apf_source_name: str = "", apf_constant: float = 0.01, threshold_distance: float = 0.50, max_force: float = 0.1):
        self.apf_source_name = apf_source_name
        self.apf_constant = apf_constant
        self.threshold_distance = threshold_distance
        self.max_force = max_force

        self.apf_source_position_filter = cf.LinearFilter(alpha = 0.5)
        self.apf_target_position_filter = cf.LinearFilter(alpha = 0.5)
        
    def generate_apf_force(self, apf_source_position_in_base, apf_target_position_in_base): 
        apf_force = np.zeros(3)
               
        if apf_source_position_in_base is not None and apf_target_position_in_base is not None:
            apf_source_position_in_base = self.apf_source_position_filter.filter(apf_source_position_in_base)
            apf_target_position_in_base = self.apf_target_position_filter.filter(apf_target_position_in_base)
            
            distance = np.linalg.norm(apf_source_position_in_base - apf_target_position_in_base)
            
            if distance < self.threshold_distance:    
                apf_force_magnitude = self.apf_constant / (distance * distance)  # F = Z / r^2
                apf_force_magnitude = min(apf_force_magnitude, self.max_force)  # Limit the force magnitude
                apf_force_direction = (apf_target_position_in_base - apf_source_position_in_base) / distance  # unit vector
                apf_force = apf_force_magnitude * apf_force_direction  # F vector

        return apf_force
    
    def get_apf_force_from_controller(self, controller: ExperimentController):
        if controller.tfBuffer.can_transform("world", self.apf_source_name, rclpy.time.Time()):
            apf_source_pose = controller.tfBuffer.lookup_transform("world", self.apf_source_name, rclpy.time.Time())
            apf_source_position = np.array([apf_source_pose.transform.translation.x,
                                            apf_source_pose.transform.translation.y,
                                            apf_source_pose.transform.translation.z,
                                            1.0]).T
            apf_source_position_in_base = (controller.world_to_base_homogeneous @ apf_source_position)[:3]
            
            apf_target_position_in_base = controller.get_current_coordinate()
            
            return self.generate_apf_force(apf_source_position_in_base, apf_target_position_in_base)
        else:
            return np.zeros(3)
 
class apf_generator_gauntlet:
    def __init__(self, apf_constant: float = 0.01, threshold_distance: float = 0.50, max_force: float = 0.1):
        self.apf_constant = apf_constant
        self.threshold_distance = threshold_distance
        self.max_force = max_force

        self.apf_source_position_filter = cf.LinearFilter(alpha = 0.5)
        self.apf_target_position_filter = cf.LinearFilter(alpha = 0.5)
        
    def generate_apf_force(self, apf_source_position_in_base, apf_target_position_in_base): 
        apf_force = np.zeros(3)
               
        if apf_source_position_in_base is not None and apf_target_position_in_base is not None:
            apf_source_position_in_base = self.apf_source_position_filter.filter(apf_source_position_in_base)
            apf_target_position_in_base = self.apf_target_position_filter.filter(apf_target_position_in_base)
            
            distance = np.linalg.norm(apf_source_position_in_base - apf_target_position_in_base)
            
            if distance < self.threshold_distance:    
                apf_force_magnitude = self.apf_constant / (distance * distance)  # F = Z / r^2
                apf_force_magnitude = min(apf_force_magnitude, self.max_force)  # Limit the force magnitude
                apf_force_direction = (apf_target_position_in_base - apf_source_position_in_base) / distance  # unit vector
                apf_force = apf_force_magnitude * apf_force_direction  # F vector

        return apf_force
    
    def get_apf_force_from_controller(self, controller: ExperimentController):
        apf_source_pose = controller.gauntlet_pose
        if apf_source_pose is None:
            return np.zeros(3)
        apf_source_position = np.array([apf_source_pose[0],
                                        apf_source_pose[1],
                                        apf_source_pose[2],
                                        1.0]).T
        apf_source_position_in_base = (controller.world_to_base_homogeneous @ apf_source_position)[:3]
        
        apf_target_position_in_base = controller.get_current_coordinate()
        
        return self.generate_apf_force(apf_source_position_in_base, apf_target_position_in_base)

def observer(ec: ExperimentController = None, frequency: int = 50):    
    human_apf_generator = apf_generator_gauntlet(apf_constant = 0.005, threshold_distance = 0.40, max_force = 1.5)
    def apply_joint_apf_velocity_command():
        apf_force = human_apf_generator.get_apf_force_from_controller(ec) 
                
        apf_velocity_command = np.concatenate((apf_force, np.zeros(3)))  # Assuming no rotational component
        apf_joint_velocity_command = ec.get_inverse_jacobian() @ apf_velocity_command
            
        ec.joint_velocity_additive_modifier = apf_joint_velocity_command

    human_distance_speed_scaler = cf.LinearScaler(min_input=1.2, max_input=2.4, min_output=0.3, max_output=1.0)
    speed_scale_smoother = cf.LinearFilter(alpha=0.5)
    def speed_setter():
        try:
            human_position_in_world = ec.helmet_pose
            human_position_in_base = (ec.world_to_base_homogeneous @ np.array([human_position_in_world[0],
                                                                                             human_position_in_world[1],
                                                                                             human_position_in_world[2],
                                                                                             1.0]).T)[:3]
            human_position_in_base = np.array([human_position_in_base[0],
                                            human_position_in_base[1]])
            distance_to_human = np.linalg.norm(human_position_in_base)
            
            speed_scale = human_distance_speed_scaler.scale(distance_to_human)
            speed_scale = speed_scale_smoother.filter(speed_scale)
            ec.scale_speeds(speed_scale)
        except:
            pass

    last_two_seconds_states = collections.deque(maxlen=1*frequency)
    smallest_measured_distance = 0
    def is_human_holding_object():
        nonlocal smallest_measured_distance
        
        current_state = None
        gauntlet = ec.gauntlet_pose
        markers = ec.mocap_markers
        current_state = (
            ec.gauntlet_tracked
            and gauntlet is not None
            and bool(markers)
        )
        
        if current_state:
            current_state = False
            smallest_measured_distance = 999
            for marker in markers.values():
                distance = np.linalg.norm(gauntlet[:3] - marker)
                smallest_measured_distance = min(smallest_measured_distance, distance)
                if distance < HAND_OBJECT_HOLDING_DISTANCE_THRESHOLD:
                    current_state = True
                    ec.humanheld_object_position = marker
                    break
                
        last_two_seconds_states.append(current_state)
        is_holding = sum(last_two_seconds_states) > last_two_seconds_states.maxlen / 2
        
        return is_holding
            
    is_adaptive = SESSION_TYPE == "adaptive"
    is_hand_avoidant = False
    
    human_holding_object_prev_state = False
     
    while rclpy.ok():
        loop_start_time = time.perf_counter()
        
        if is_hand_avoidant:
            apply_joint_apf_velocity_command()
        
        if is_adaptive:
            speed_setter()

        ec.human_holding_object = is_human_holding_object()
        if ec.human_holding_object and not human_holding_object_prev_state:
            ec.humanheld_object_color = None
        human_holding_object_prev_state = ec.human_holding_object
        hand_pos = ec.get_hand_position_in_world()
        is_in_handover_safebox = ec.is_in_handover_safebox(hand_pos)[0]

        elapsed_time = time.perf_counter() - loop_start_time
        #print(f"Maximum allowed time: {1.0 / frequency * 1000:.2f} ms, Elapsed time in ms: {elapsed_time * 1000:.2f}", end="\r")
        sleep_time = max(0, (1.0 / frequency) - elapsed_time)
        time.sleep(sleep_time)

class machine_csc_executor():
    def __init__(self, 
                 name: str = "generic_csc",
                 ec: ExperimentController = None,
                 csc: CubicSplineController = None, 
                 max_error: float = 0.001, 
                 next_state: int = 5):
        
        if ec is None or csc is None:
            raise ValueError("ExperimentController and CubicSplineController instances must be provided.")
        
        self.name = name
        self.ec = ec
        self.csc = csc
        
        self.current_error = np.linalg.norm(self.csc.end_point - self.ec.get_current_coordinate())
        self.max_error = max_error
        
        self.next_state = next_state
        
        self.exited = False 
        
    def step(self):
        velocity_command = self.csc.get_cubic_velocities(speed_multiplier=self.ec.speed_scale)
        
        if self.ec.log_eef_velocities:
            self.ec.eef_velocities_sent.append(velocity_command)
                                
        pinv_jacobian = self.ec.get_inverse_jacobian()
        joint_velocities = pinv_jacobian @ velocity_command
        
        self.current_error = np.linalg.norm(self.csc.end_point - self.ec.get_current_coordinate())
        if self.current_error < self.max_error or self.csc.t >= 1.0:
            self.ec.stop_movement()                              
            joint_velocities = np.zeros(6)
            
            self.ec.state = self.next_state
            self.ec.get_logger().info(f"{self.name} execution completed.")

            self.exited = True
                
        return joint_velocities


def tinker_machine(ec: ExperimentController = None):  
    breathing_gazing_state = 0
    
    holding_state = 1
    holding_csc_executor = None
    
    placing_state = 2
    placing_csc_executor = None
    
    handover_give_state = 3
    handover_give_csc_executor = None
    
    handover_take_state = 4
    handover_take_csc_executor = None
    
    get_humanheld_color_state = 5
    
    exit_state = 999
    
    
    max_error = 0.001
    last_breath = False
        
    ec.state = breathing_gazing_state
    ec.prev_tick_state = -1
    ec.prev_active_state = ec.state
    tick_counter = 1 #TODO: maybe there is a better way for this 
    grabbed_crops = []
    
    breathe_duration = 999.0  # seconds
    while rclpy.ok():
        ec.record_pose_history()
        joint_velocities = np.zeros(6)
        
        if ec.state == breathing_gazing_state:
            if ec.prev_tick_state != ec.state:
                ec.prev_tick_state = ec.state
                
                if ec.prev_active_state != get_humanheld_color_state:
                    ec.set_breathing_gazing(go_home=False)
            
            joint_velocities, _ = ec.breathe_and_gaze_step()
            
            if time.perf_counter() - ec.breathing_gazing_start_time > breathe_duration:
                if not last_breath:
                    ec.state = holding_state
                else:
                    ec.state = exit_state
            
            if ec.human_holding_object and ec.humanheld_object_color is None:
                ec.state = get_humanheld_color_state
        
        elif ec.state == holding_state:
            if ec.prev_tick_state != ec.state:
                ec.prev_tick_state = ec.state
                hold_csc = ec.discover_and_create_hold_csc()
                if hold_csc is None:
                    ec.state = breathing_gazing_state
                else:
                    ec.open_gripper()
                    holding_csc_executor = machine_csc_executor(name="holding_csc_executor",
                                                                ec=ec,
                                                                csc=hold_csc,
                                                                max_error=max_error,
                                                                next_state=placing_state)
            else:            
                joint_velocities = holding_csc_executor.step()
                
                if holding_csc_executor.exited:
                    ec.close_gripper()
                    holding_csc_executor = None
        
        elif ec.state == placing_state:
            if ec.prev_tick_state != ec.state:
                ec.prev_tick_state = ec.state
                placing_csc_executor = machine_csc_executor(name="placing_csc_executor",
                                                            ec=ec,
                                                            csc=ec.create_place_csc(),
                                                            max_error=max_error,
                                                            next_state=handover_take_state)
            
            joint_velocities = placing_csc_executor.step()
            
            if placing_csc_executor.exited:
                ec.open_gripper()
                placing_csc_executor = None
                breathe_duration = 600
                last_breath = True
        
        elif ec.state == handover_give_state:
            if ec.prev_tick_state != ec.state:
                ec.prev_tick_state = ec.state
                tick_counter = 1
                handover_give_csc_executor = machine_csc_executor(name="handover_give_csc_executor",
                                                                  ec=ec,
                                                                  csc=ec.create_handover_to_hand_csc(),
                                                                  max_error=max_error,
                                                                  next_state=handover_take_state)
            
            if tick_counter % (ec.control_rate//5) == 0:
                tick_counter = 0
            
                if handover_give_csc_executor.current_error > 0.02:
                    hand_in_base_position, handover_orientation = ec.calculate_outward_handover_give_pose()
                    handover_give_csc_executor.csc.set_end_point(hand_in_base_position)
                    handover_give_csc_executor.csc.set_desired_orientation(handover_orientation)
            
            joint_velocities = handover_give_csc_executor.step()
            
            tick_counter += 1
        
            if handover_give_csc_executor.exited:
                ec.open_gripper(wait_time=0.5)
                handover_give_csc_executor = None
        
        elif ec.state == handover_take_state:
            if ec.prev_tick_state != ec.state:
                ec.prev_tick_state = ec.state
                tick_counter = 1
                ec.open_gripper()
                handover_take_csc_executor = machine_csc_executor(name="handover_take_csc_executor",
                                                                  ec=ec,
                                                                  csc=ec.create_handover_from_hand_csc(),
                                                                  max_error=max_error,
                                                                  next_state=placing_state)
            
            if tick_counter % (ec.control_rate//5) == 0:
                tick_counter = 0
            
                if handover_take_csc_executor.current_error > 0.01:
                    hand_in_base_position, handover_orientation = ec.calculate_outward_handover_take_pose(ec.is_in_handover_safebox(ec.humanheld_object_position)[1])
                    handover_take_csc_executor.csc.set_end_point(hand_in_base_position)
                    handover_take_csc_executor.csc.set_desired_orientation(handover_orientation)
            
            joint_velocities = handover_take_csc_executor.step()
            
            tick_counter += 1
            
            if handover_take_csc_executor.exited:
                ec.close_gripper(wait_time=0.5)
                handover_take_csc_executor = None
        
        elif ec.state == get_humanheld_color_state:
            if ec.prev_tick_state != ec.state:
                ec.prev_tick_state = ec.state
                tick_counter = 0
                grabbed_crops = []
                
                if ec.prev_active_state != breathing_gazing_state:
                    ec.set_breathing_gazing(go_home=False)

            if ec.human_holding_object:                    
                joint_velocities, gaze_error = ec.breathe_and_gaze_step(
                    target_in_world=ec.humanheld_object_position
                )
                
                tick_counter += 1
                poll_step = max(1, ec.control_rate // 100)  # check every 10 ms for new 30 FPS frames
                if tick_counter % poll_step == 0 and ec.get_camera_angular_speed() < 1.0:
                    img, uv = ec.grab_wrist_projected_crop(
                        padding_px=50,
                        debug_draw_box=False,
                    )
                    if img is not None:
                        grabbed_crops.append(img)
                        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        ec.save_rgb_image(rgb_image=img, filename=f"{stamp}_{uv[0]}_{uv[1]}")

                    if len(grabbed_crops) >= 3:
                        ec.humanheld_object_color = ec.classify_object_color(grabbed_crops)
                        ec.get_logger().info(f"Detected held object color: {ec.humanheld_object_color}")
                        ec.state = breathing_gazing_state
            else:
                ec.state = breathing_gazing_state
        
        elif ec.state == exit_state:
            ec.stop_movement()
            return
        
        if ec.prev_tick_state != ec.state:
            if {ec.prev_tick_state, ec.state} != {breathing_gazing_state, get_humanheld_color_state}:
                ec.stop_movement()
                joint_velocities = np.zeros(6)
            ec.prev_active_state = ec.prev_tick_state
        
        ec.publish_velocity_command(joint_velocities)
        ec.ros_rate.sleep() 
 

def visitor_demo_machine(ec: ExperimentController = None):  
    state_0 = "breathing_gazing"
    state_1 = "holding"
    holding_csc_executor = None
    state_2 = "placing"
    placing_csc_executor = None
    state_3 = "handover_give"
    handover_give_csc_executor = None
    state_4 = "handover_take"
    handover_take_csc_executor = None
    
    max_error = 0.001
    
    current_error = 0.0
    
    last_breath = False
        
    ec.state = 0
    ec.prev_tick_state = -1
    ec.prev_active_state = -1
    tick_counter = 0 #TODO: maybe there is a better way for this 
    
    breathe_duration = 25.0  # seconds
    while rclpy.ok():
        joint_velocities = np.zeros(6)
        
        if ec.state == 0:
            if ec.prev_tick_state != ec.state:
                ec.prev_tick_state = ec.state
                ec.set_breathing_gazing(go_home=False)
            
            joint_velocities, _ = ec.breathe_and_gaze_step()
        
            if time.perf_counter() - ec.breathing_gazing_start_time > breathe_duration:
                if not last_breath:
                    ec.state = 1
                else:
                    ec.state = 5
        
        elif ec.state == 1:
            if ec.prev_tick_state != ec.state:
                ec.prev_tick_state = ec.state
                hold_csc = ec.discover_and_create_hold_csc()
                if hold_csc is None:
                    ec.state = 0
                else:
                    ec.open_gripper()
                    holding_csc_executor = machine_csc_executor(name="holding_csc_executor",
                                                                ec=ec,
                                                                csc=hold_csc,
                                                                max_error=max_error,
                                                                next_state=3)
            else:            
                joint_velocities = holding_csc_executor.step()
                
                if holding_csc_executor.exited:
                    ec.close_gripper()
                    holding_csc_executor = None
        
        elif ec.state == 2:
            if ec.prev_tick_state != ec.state:
                ec.prev_tick_state = ec.state
                placing_csc_executor = machine_csc_executor(name="placing_csc_executor",
                                                            ec=ec,
                                                            csc=ec.create_place_csc(),
                                                            max_error=max_error,
                                                            next_state=0)
            
            joint_velocities = placing_csc_executor.step()
            
            if placing_csc_executor.exited:
                ec.open_gripper()
                placing_csc_executor = None
                breathe_duration = 600
                last_breath = True
        
        elif ec.state == 3:
            if ec.prev_tick_state != ec.state:
                ec.prev_tick_state = ec.state
                tick_counter = 0
                handover_give_csc_executor = machine_csc_executor(name="handover_give_csc_executor",
                                                                  ec=ec,
                                                                  csc=ec.create_handover_to_hand_csc(),
                                                                  max_error=max_error,
                                                                  next_state=4)
            
            if tick_counter % (ec.control_rate//5) == 0:
                tick_counter = 0
            
                if handover_give_csc_executor.current_error > 0.02:
                    hand_in_base_position, handover_orientation = ec.calculate_outward_handover_give_pose()
                    handover_give_csc_executor.csc.set_end_point(hand_in_base_position)
                    handover_give_csc_executor.csc.set_desired_orientation(handover_orientation)
            
            joint_velocities = handover_give_csc_executor.step()
            
            tick_counter += 1
        
            if handover_give_csc_executor.exited:
                ec.open_gripper(wait_time=0.5)
                handover_give_csc_executor = None
        
        elif ec.state == 4:
            if ec.prev_tick_state != ec.state:
                ec.prev_tick_state = ec.state
                ec.handover_take_maf.reset()
                ec.object_taken_from_hand = False
                ec.open_gripper_async()
                ec.go_to_home_pos()
                
            ec.take_object_from_hand()
            
            if ec.object_taken_from_hand:
                ec.state = 2
                ec.object_taken_from_hand = False
        
        elif ec.state == 5:
            ec.stop_movement()
            return
        
        if ec.prev_tick_state != ec.state:
            ec.get_logger().info(f"Transitioning to state: {ec.state}")
            ec.stop_movement()  # Stop movement on state transition
            joint_velocities = np.zeros(6)
        
        ec.publish_velocity_command(joint_velocities)
        ec.ros_rate.sleep() 


def breathing_gazing_demo_machine(ec: ExperimentController = None):
    state_0 = "breathing_gazing"
            
    ec.state = 0
    ec.prev_tick_state = -1
    ec.prev_active_state = -1
    
    breathe_duration = 180.0  # seconds
    while rclpy.ok():
        joint_velocities = np.zeros(6)
        
        if ec.state == 0:
            if ec.prev_tick_state != ec.state:
                ec.prev_tick_state = ec.state
                ec.set_breathing_gazing(go_home=False)
            
            joint_velocities, _ = ec.breathe_and_gaze_step()
        
            if time.perf_counter() - ec.breathing_gazing_start_time > breathe_duration:
                    ec.state = 5
        
        
        elif ec.state == 5:
            ec.stop_movement()
            return
        
        if ec.prev_tick_state != ec.state:
            ec.get_logger().info(f"Transitioning to state: {ec.state}")
            ec.stop_movement()  # Stop movement on state transition
            joint_velocities = np.zeros(6)
        
        ec.publish_velocity_command(joint_velocities)
        ec.ros_rate.sleep() 
        
             
def main(args=None):
    try:
        rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)    
        experiment_controller = ExperimentController(do_breathing=True, do_gazing=True)
        
        controller_spin_thread = threading.Thread(target=spin_thread, args=(experiment_controller,))
        controller_spin_thread.start()
        
        observer_thread = threading.Thread(target=observer, args=(experiment_controller, ))
        observer_thread.start()
        
        print("Starting main.")
                   
        experiment_controller.start_controller(speed=CONTROLLER_SPEED, go_home=True)
                      
        experiment_controller.send_experiment_signal(START_VIDEO_RECORDING_SIGNAL)                      
        tinker_machine(experiment_controller)        
        experiment_controller.send_experiment_signal(STOP_VIDEO_RECORDING_SIGNAL)
        
        experiment_controller.stop_movement()
    except KeyboardInterrupt:
        experiment_controller.stop_movement()
        experiment_controller.send_experiment_signal(STOP_VIDEO_RECORDING_SIGNAL)
        print("KeyboardInterrupt received, shutting down...")
    except Exception as e:    
        print("Error in main: ", traceback.format_exc())   
        pass
    
    experiment_controller.shutdown_controller()

    rclpy.try_shutdown()
    controller_spin_thread.join()
    observer_thread.join()
    
    os.system("cowsay ' take care of yourself '")