import argparse
import json
import os
import shutil
import sys
import threading
import time
from datetime import datetime

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
import yaml

try:
    import rclpy
    from rclpy.node import Node
    import rclpy.time
    from tf2_ros.buffer import Buffer
    from tf2_ros.transform_listener import TransformListener
    _HAS_ROS2 = True
except ImportError:
    rclpy = None
    Node = object
    Buffer = None
    TransformListener = None
    _HAS_ROS2 = False


DEFAULT_TRANSFORMATIONS_JSON = (
    "/home/kovan/USTA1.1/ros_workspace/src/static_transforms/src/transformations.json"
)
DEFAULT_TC_BASE_LINK_YAML = (
    "/home/kovan/USTA1.1/ros_workspace/src/robot_controller/robot_controller/"
    "head_detector/params/tc_base_link.yaml"
)
DEFAULT_DATA_DIR = "/home/kovan/USTA1.1/data/calibration"


def kabsch_umeyama(points_src: np.ndarray, points_dst: np.ndarray):
    """
    Rigid point-set registration (no scaling):
    Finds R in SO(3) and t in R^3 minimizing sum_i ||points_dst[i] - (R @ points_src[i] + t)||^2.
    """
    pts_src = np.asarray(points_src, dtype=np.float64)
    pts_dst = np.asarray(points_dst, dtype=np.float64)
    if pts_src.shape != pts_dst.shape or pts_src.ndim != 2 or pts_src.shape[1] != 3:
        raise ValueError(f"Expected matching (N, 3) arrays, got {pts_src.shape} and {pts_dst.shape}")
    if pts_src.shape[0] < 3:
        raise ValueError("At least 3 points are required for rigid registration.")

    centroid_src = np.mean(pts_src, axis=0)
    centroid_dst = np.mean(pts_dst, axis=0)

    src_centered = pts_src - centroid_src
    dst_centered = pts_dst - centroid_dst

    cov = src_centered.T @ dst_centered
    u_mat, _, vt_mat = np.linalg.svd(cov)

    det_sign = np.linalg.det(vt_mat.T @ u_mat.T)
    correction = np.diag([1.0, 1.0, 1.0 if det_sign >= 0.0 else -1.0])

    rot = vt_mat.T @ correction @ u_mat.T
    trans = centroid_dst - rot @ centroid_src
    return rot, trans


def average_rotations(rot_matrices: np.ndarray) -> np.ndarray:
    """Projects the arithmetic mean of rotation matrices onto SO(3) via SVD."""
    mean_mat = np.mean(rot_matrices, axis=0)
    u_mat, _, vt_mat = np.linalg.svd(mean_mat)
    det_sign = np.linalg.det(u_mat @ vt_mat)
    correction = np.diag([1.0, 1.0, 1.0 if det_sign >= 0.0 else -1.0])
    return u_mat @ correction @ vt_mat


def compute_dataset_conditioning(r_fk: np.ndarray, t_fk: np.ndarray):
    """
    Evaluates geometric conditioning of collected samples:
    - spatial_sigma_min: smallest singular value (meters) of centered wrist positions (3D non-coplanarity).
    - rot_diversity: smallest singular value of demeaned R_fk stack normalized by sqrt(N);
      > 0 iff wrist rotated around at least 2 non-parallel axes (required to observe unknown wrist offset).
    """
    n_samples = len(t_fk)
    if n_samples < 3:
        return 0.0, 0.0

    centered_t = t_fk - np.mean(t_fk, axis=0)
    _, s_pos, _ = np.linalg.svd(centered_t, full_matrices=False)
    spatial_sigma_min = float(s_pos[-1]) / np.sqrt(n_samples)

    mean_r = np.mean(r_fk, axis=0)
    demeaned_r = (r_fk - mean_r).reshape(3 * n_samples, 3)
    _, s_rot, _ = np.linalg.svd(demeaned_r, full_matrices=False)
    rot_diversity = float(s_rot[-1]) / np.sqrt(n_samples)

    return spatial_sigma_min, rot_diversity


def solve_extrinsic_calibration(
    r_fk: np.ndarray,
    t_fk: np.ndarray,
    p_world: np.ndarray,
    known_wrist_offset: np.ndarray = None,
):
    """
    Solves for T_{world <- base_link} = (R_wb, t_wb) and marker offset p_wrist in wrist_3_link:
        p_world[i] = R_wb @ (R_fk[i] @ p_wrist + t_fk[i]) + t_wb

    Uses Variable Projection (exact inner Kabsch SVD over p_wrist) with multi-start initialization
    to avoid local minima, followed by a full 9-DoF Levenberg-Marquardt refinement.
    """
    r_fk = np.asarray(r_fk, dtype=np.float64)
    t_fk = np.asarray(t_fk, dtype=np.float64)
    p_world = np.asarray(p_world, dtype=np.float64)

    n_samples = len(p_world)
    min_required = 4 if known_wrist_offset is not None else 6
    if n_samples < min_required:
        raise ValueError(
            f"Need at least {min_required} poses to solve calibration (currently have {n_samples})."
        )

    if known_wrist_offset is not None:
        p_wrist = np.asarray(known_wrist_offset, dtype=np.float64).reshape(3)
        pts_base = np.einsum("nij,j->ni", r_fk, p_wrist) + t_fk
        r_wb, t_wb = kabsch_umeyama(pts_base, p_world)
    else:
        def varpro_residuals(p_offset):
            pts_base_cand = np.einsum("nij,j->ni", r_fk, p_offset) + t_fk
            r_cand, t_cand = kabsch_umeyama(pts_base_cand, p_world)
            pred_world = (pts_base_cand @ r_cand.T) + t_cand
            return (p_world - pred_world).ravel()

        initial_guesses = [
            np.array([0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 0.12]),
            np.array([0.05, -0.05, 0.08]),
            np.array([-0.05, 0.05, 0.08]),
        ]

        best_sol = None
        for guess in initial_guesses:
            sol = least_squares(
                varpro_residuals,
                guess,
                method="lm",
                ftol=1e-12,
                xtol=1e-12,
                gtol=1e-12,
            )
            if best_sol is None or sol.cost < best_sol.cost:
                best_sol = sol

        p_wrist_init = best_sol.x
        pts_base_init = np.einsum("nij,j->ni", r_fk, p_wrist_init) + t_fk
        r_init, t_init = kabsch_umeyama(pts_base_init, p_world)
        rotvec_init = R.from_matrix(r_init).as_rotvec()

        def full_residuals(params):
            rot_mat = R.from_rotvec(params[0:3]).as_matrix()
            trans_vec = params[3:6]
            p_off = params[6:9]
            pts_b = np.einsum("nij,j->ni", r_fk, p_off) + t_fk
            pred_w = (pts_b @ rot_mat.T) + trans_vec
            return (p_world - pred_w).ravel()

        x0 = np.concatenate([rotvec_init, t_init, p_wrist_init])
        refined = least_squares(
            full_residuals,
            x0,
            method="lm",
            ftol=1e-13,
            xtol=1e-13,
            gtol=1e-13,
        )

        r_wb = R.from_rotvec(refined.x[0:3]).as_matrix()
        t_wb = refined.x[3:6]
        p_wrist = refined.x[6:9]

    pts_base_final = np.einsum("nij,j->ni", r_fk, p_wrist) + t_fk
    pred_world_final = (pts_base_final @ r_wb.T) + t_wb
    errors_vec = p_world - pred_world_final
    errors_norm = np.linalg.norm(errors_vec, axis=1)

    quat_xyzw = R.from_matrix(r_wb).as_quat()  # [qx, qy, qz, qw]
    if quat_xyzw[3] < 0.0:
        quat_xyzw = -quat_xyzw

    spatial_sigma, rot_diversity = compute_dataset_conditioning(r_fk, t_fk)

    return {
        "R_world_base_link": r_wb,
        "t_world_base_link": t_wb,
        "quat_xyzw": quat_xyzw,
        "p_wrist": p_wrist,
        "errors_m": errors_norm,
        "rmse_m": float(np.sqrt(np.mean(errors_norm ** 2))),
        "mean_error_m": float(np.mean(errors_norm)),
        "median_error_m": float(np.median(errors_norm)),
        "max_error_m": float(np.max(errors_norm)),
        "worst_idx": int(np.argmax(errors_norm)),
        "spatial_sigma_m": spatial_sigma,
        "rot_diversity": rot_diversity,
    }


class OptitrackRobotCalibrator(Node):
    def __init__(
        self,
        marker_frame: str = "",
        world_frame: str = "world",
        base_link_frame: str = "base_link",
        ur_base_frame: str = "base",
        eef_frame: str = "wrist_3_link",
        known_offset=None,
        session_file: str = None,
    ):
        super().__init__("optitrack_ur5e_calibrator")

        self.declare_parameter("marker_frame", marker_frame)
        self.declare_parameter("world_frame", world_frame)
        self.declare_parameter("base_link_frame", base_link_frame)
        self.declare_parameter("ur_base_frame", ur_base_frame)
        self.declare_parameter("eef_frame", eef_frame)

        self.marker_frame = self.get_parameter("marker_frame").value
        self.world_frame = self.get_parameter("world_frame").value
        self.base_link_frame = self.get_parameter("base_link_frame").value
        self.ur_base_frame = self.get_parameter("ur_base_frame").value
        self.eef_frame = self.get_parameter("eef_frame").value
        self.known_offset = (
            np.asarray(known_offset, dtype=np.float64) if known_offset is not None else None
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        os.makedirs(DEFAULT_DATA_DIR, exist_ok=True)
        if session_file:
            self.session_file = os.path.abspath(session_file)
        else:
            ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.session_file = os.path.join(DEFAULT_DATA_DIR, f"calib_session_{ts_str}.json")

        self.samples = []
        self.latest_result = None

        if session_file and os.path.exists(self.session_file):
            self.load_session(self.session_file)

    def discover_tf_frames(self):
        raw_yaml = self.tf_buffer.all_frames_as_yaml()
        if not raw_yaml:
            return {}
        parsed = yaml.safe_load(raw_yaml)
        return parsed if isinstance(parsed, dict) else {}

    def ensure_marker_frame_selected(self):
        self.get_logger().info("Listening to TF tree (1.5s)...")
        time.sleep(1.5)
        frames_dict = self.discover_tf_frames()
        all_frames = sorted(frames_dict.keys())
        rigid_bodies = [f for f in all_frames if "rigid_body" in f]

        if not self.marker_frame:
            print("\n" + "=" * 68)
            if rigid_bodies:
                print(f"Detected OptiTrack rigid bodies in TF: {', '.join(rigid_bodies)}")
            else:
                print(f"All frames currently in TF: {', '.join(all_frames) if all_frames else '(none yet)'}")

            default_rb = rigid_bodies[0] if len(rigid_bodies) == 1 else ""
            prompt = (
                f"Enter wrist OptiTrack rigid body frame [{default_rb}]: "
                if default_rb
                else "Enter wrist OptiTrack rigid body frame (e.g. rigid_body_9): "
            )
            entered = input(prompt).strip()
            self.marker_frame = entered if entered else default_rb

        if not self.marker_frame:
            raise RuntimeError("No marker_frame specified.")

        print(f"Using OptiTrack wrist frame : '{self.marker_frame}'")
        print(f"Using OptiTrack world frame : '{self.world_frame}'")
        print(f"Using UR5e base_link frame  : '{self.base_link_frame}'")
        print(f"Using UR5e wrist frame      : '{self.eef_frame}'")
        print(f"Auto-saving samples to      : {self.session_file}")
        print("=" * 68)

    def check_tf_connectivity(self):
        """Verifies both TF branches are reachable before starting data collection."""
        missing = []
        if not self.tf_buffer.can_transform(
            self.base_link_frame, self.eef_frame, rclpy.time.Time()
        ):
            missing.append(
                f"  - '{self.base_link_frame}' -> '{self.eef_frame}' (is ur_robot_driver running?)"
            )
        if not self.tf_buffer.can_transform(
            self.world_frame, self.marker_frame, rclpy.time.Time()
        ):
            missing.append(
                f"  - '{self.world_frame}' -> '{self.marker_frame}' "
                f"(are mocap4r2_optitrack_driver AND static_tf_broadcaster for world->map_y_up running, "
                f"and is '{self.marker_frame}' visible in Motive?)"
            )
        if missing:
            print("\n[WARNING] Some TF transforms are not available yet:")
            for line in missing:
                print(line)
            print("You can start those nodes now; TF will be checked again on each capture.\n")

    def lookup_base_link_to_ur_base(self) -> np.ndarray:
        """
        Looks up T_{base_link <- base} from ur_robot_driver TF.
        Falls back to the standard UR ROS 180-deg Z rotation if offline.
        """
        try:
            if self.tf_buffer.can_transform(
                self.base_link_frame, self.ur_base_frame, rclpy.time.Time()
            ):
                tf_msg = self.tf_buffer.lookup_transform(
                    self.base_link_frame, self.ur_base_frame, rclpy.time.Time()
                ).transform
                quat = [
                    tf_msg.rotation.x,
                    tf_msg.rotation.y,
                    tf_msg.rotation.z,
                    tf_msg.rotation.w,
                ]
                trans = [
                    tf_msg.translation.x,
                    tf_msg.translation.y,
                    tf_msg.translation.z,
                ]
                mat = np.eye(4)
                mat[:3, :3] = R.from_quat(quat).as_matrix()
                mat[:3, 3] = trans
                return mat
        except Exception:
            pass

        # Standard ur_description base_link -> base static transform: R_z(pi)
        fallback = np.eye(4)
        fallback[0, 0] = -1.0
        fallback[1, 1] = -1.0
        return fallback

    def capture_sample(
        self,
        num_burst: int = 15,
        interval_sec: float = 0.03,
        max_mocap_spread_m: float = 0.003,
        max_fk_spread_m: float = 0.002,
    ):
        """
        Captures a short burst (~0.45s) of TF lookups to:
        1. Verify the OptiTrack rigid body timestamp is actively updating (not occluded/stale).
        2. Verify both the robot and rigid body are stationary (< 2-3 mm spread).
        3. Average out high-frequency mocap jitter.
        """
        p_world_list = []
        t_fk_list = []
        r_fk_list = []
        mocap_stamps_ns = set()

        for _ in range(num_burst):
            try:
                tf_mocap = self.tf_buffer.lookup_transform(
                    self.world_frame, self.marker_frame, rclpy.time.Time()
                )
            except Exception as exc:
                return False, f"Cannot lookup '{self.world_frame}' <- '{self.marker_frame}': {exc}"

            try:
                tf_fk = self.tf_buffer.lookup_transform(
                    self.base_link_frame, self.eef_frame, rclpy.time.Time()
                )
            except Exception as exc:
                return False, f"Cannot lookup '{self.base_link_frame}' <- '{self.eef_frame}': {exc}"

            stamp_ns = tf_mocap.header.stamp.sec * 1_000_000_000 + tf_mocap.header.stamp.nanosec
            mocap_stamps_ns.add(stamp_ns)

            p_w = np.array([
                tf_mocap.transform.translation.x,
                tf_mocap.transform.translation.y,
                tf_mocap.transform.translation.z,
            ], dtype=np.float64)
            t_b = np.array([
                tf_fk.transform.translation.x,
                tf_fk.transform.translation.y,
                tf_fk.transform.translation.z,
            ], dtype=np.float64)
            q_b = np.array([
                tf_fk.transform.rotation.x,
                tf_fk.transform.rotation.y,
                tf_fk.transform.rotation.z,
                tf_fk.transform.rotation.w,
            ], dtype=np.float64)

            p_world_list.append(p_w)
            t_fk_list.append(t_b)
            r_fk_list.append(R.from_quat(q_b).as_matrix())
            time.sleep(interval_sec)

        if len(mocap_stamps_ns) < 3:
            return (
                False,
                f"OptiTrack frame '{self.marker_frame}' timestamp is frozen/stale "
                f"(only {len(mocap_stamps_ns)} unique frame(s) in {num_burst * interval_sec:.2f}s). "
                "It is likely occluded in Motive—adjust wrist visibility and retry.",
            )

        p_world_arr = np.array(p_world_list)
        t_fk_arr = np.array(t_fk_list)
        r_fk_arr = np.array(r_fk_list)

        p_world_mean = np.mean(p_world_arr, axis=0)
        t_fk_mean = np.mean(t_fk_arr, axis=0)
        r_fk_mean = average_rotations(r_fk_arr)

        mocap_spread = float(np.max(np.linalg.norm(p_world_arr - p_world_mean, axis=1)))
        fk_spread = float(np.max(np.linalg.norm(t_fk_arr - t_fk_mean, axis=1)))

        if fk_spread > max_fk_spread_m:
            return (
                False,
                f"Robot wrist was still moving during capture (spread {fk_spread * 1000:.1f} mm > "
                f"{max_fk_spread_m * 1000:.1f} mm). Release Freedrive / wait until steady.",
            )
        if mocap_spread > max_mocap_spread_m:
            return (
                False,
                f"OptiTrack marker position jittered/moved during capture "
                f"(spread {mocap_spread * 1000:.1f} mm > {max_mocap_spread_m * 1000:.1f} mm). "
                "Check marker visibility or hold steady.",
            )

        if self.samples:
            prev = self.samples[-1]
            pos_diff = np.linalg.norm(t_fk_mean - np.array(prev["t_fk"]))
            rot_diff_deg = np.degrees(
                np.linalg.norm(
                    R.from_matrix(np.array(prev["R_fk"]).T @ r_fk_mean).as_rotvec()
                )
            )
            if pos_diff < 0.015 and rot_diff_deg < 4.0:
                return (
                    False,
                    f"Pose is nearly identical to previous sample "
                    f"(delta pos={pos_diff * 1000:.1f} mm, delta rot={rot_diff_deg:.1f} deg). "
                    "Move or rotate the robot before capturing again.",
                )

        sample = {
            "timestamp": datetime.now().isoformat(),
            "p_world": p_world_mean.tolist(),
            "t_fk": t_fk_mean.tolist(),
            "R_fk": r_fk_mean.tolist(),
            "mocap_spread_mm": round(mocap_spread * 1000.0, 3),
            "fk_spread_mm": round(fk_spread * 1000.0, 3),
        }
        self.samples.append(sample)
        self.save_session()
        return True, sample

    def save_session(self):
        payload = {
            "world_frame": self.world_frame,
            "base_link_frame": self.base_link_frame,
            "eef_frame": self.eef_frame,
            "marker_frame": self.marker_frame,
            "num_samples": len(self.samples),
            "samples": self.samples,
        }
        with open(self.session_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def load_session(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        self.samples = payload.get("samples", [])
        if not self.marker_frame and payload.get("marker_frame"):
            self.marker_frame = payload["marker_frame"]
        print(f"Loaded {len(self.samples)} existing samples from {path}")

    def get_arrays(self):
        r_fk = np.array([s["R_fk"] for s in self.samples], dtype=np.float64)
        t_fk = np.array([s["t_fk"] for s in self.samples], dtype=np.float64)
        p_world = np.array([s["p_world"] for s in self.samples], dtype=np.float64)
        return r_fk, t_fk, p_world

    def print_diversity_hint(self):
        n_samples = len(self.samples)
        if n_samples < 4:
            return
        r_fk, t_fk, _ = self.get_arrays()
        spatial_sigma, rot_div = compute_dataset_conditioning(r_fk, t_fk)

        pos_status = "OK" if spatial_sigma >= 0.04 else "LOW (vary X, Y, AND Z height more)"
        if self.known_offset is not None:
            print(f"   Conditioning -> 3D position spread: {spatial_sigma * 100:.1f} cm [{pos_status}]")
        else:
            rot_status = "OK" if rot_div >= 0.25 else "LOW (tilt & roll wrist joints 4/5/6 more!)"
            print(
                f"   Conditioning -> 3D spread: {spatial_sigma * 100:.1f} cm [{pos_status}] | "
                f"Wrist rotation diversity: {rot_div:.2f} [{rot_status}]"
            )

    def run_calibration(self):
        r_fk, t_fk, p_world = self.get_arrays()
        res = solve_extrinsic_calibration(
            r_fk, t_fk, p_world, known_wrist_offset=self.known_offset
        )
        self.latest_result = res

        t_wb = res["t_world_base_link"]
        q_wb = res["quat_xyzw"]
        r_wb = res["R_world_base_link"]
        p_wrist = res["p_wrist"]

        t_world_base_link = np.eye(4)
        t_world_base_link[:3, :3] = r_wb
        t_world_base_link[:3, 3] = t_wb

        t_base_link_ur_base = self.lookup_base_link_to_ur_base()
        t_world_ur_base = t_world_base_link @ t_base_link_ur_base

        print("\n" + "=" * 72)
        print(f"CALIBRATION RESULT ({len(self.samples)} poses)")
        print("=" * 72)
        print(f"RMS Error    : {res['rmse_m'] * 1000:.2f} mm")
        print(f"Mean Error   : {res['mean_error_m'] * 1000:.2f} mm")
        print(f"Median Error : {res['median_error_m'] * 1000:.2f} mm")
        print(
            f"Max Error    : {res['max_error_m'] * 1000:.2f} mm "
            f"(sample #{res['worst_idx']} -> type 'd {res['worst_idx']}' if outlier)"
        )
        print(
            f"Solved '{self.eef_frame}' -> '{self.marker_frame}' offset (m): "
            f"[{p_wrist[0]:.5f}, {p_wrist[1]:.5f}, {p_wrist[2]:.5f}] "
            f"(norm = {np.linalg.norm(p_wrist) * 100:.2f} cm)"
        )

        if res["spatial_sigma_m"] < 0.03:
            print(
                "[WARNING] Captured poses are nearly coplanar! Collect poses at different Z heights."
            )
        if self.known_offset is None and res["rot_diversity"] < 0.20:
            print(
                "[WARNING] Low wrist rotation diversity! Rotate joints 4, 5, and 6 across poses "
                "so the unknown marker offset does not trade off with base translation."
            )

        euler_deg = R.from_quat(q_wb).as_euler("xyz", degrees=True)
        print("-" * 72)
        print(f"1) '{self.world_frame}' -> '{self.base_link_frame}' (for transformations.json):")
        print(f"   x, y, z         : [{t_wb[0]:.6f}, {t_wb[1]:.6f}, {t_wb[2]:.6f}]")
        print(f"   qx, qy, qz, qw  : [{q_wb[0]:.7f}, {q_wb[1]:.7f}, {q_wb[2]:.7f}, {q_wb[3]:.7f}]")
        print(f"   RPY (xyz, deg)  : [{euler_deg[0]:.3f}, {euler_deg[1]:.3f}, {euler_deg[2]:.3f}]")

        json_entry = {
            "parent_frame_id": self.world_frame,
            "child_frame_id": self.base_link_frame,
            "x": round(float(t_wb[0]), 6),
            "y": round(float(t_wb[1]), 6),
            "z": round(float(t_wb[2]), 6),
            "qx": round(float(q_wb[0]), 7),
            "qy": round(float(q_wb[1]), 7),
            "qz": round(float(q_wb[2]), 7),
            "qw": round(float(q_wb[3]), 7),
        }
        print("\n   JSON snippet:")
        print(json.dumps(json_entry, indent=4))

        print("-" * 72)
        print(
            f"2) '{self.world_frame}' <- '{self.ur_base_frame}' "
            "(for self.base_to_world_homogeneous in new_controller.py & watchdog.py):"
        )
        print("        self.base_to_world_homogeneous = np.array([")
        for row_idx in range(4):
            r_vals = ", ".join(f"{t_world_ur_base[row_idx, col_idx]:.7f}" for col_idx in range(4))
            suffix = "," if row_idx < 3 else ""
            print(f"            [{r_vals}]{suffix}")
        print("        ])")
        print("=" * 72)
        print("Type 's' to automatically write world -> base_link into transformations.json & tc_base_link.yaml.")

    def save_to_config_files(
        self,
        transformations_json_path: str = DEFAULT_TRANSFORMATIONS_JSON,
        tc_yaml_path: str = DEFAULT_TC_BASE_LINK_YAML,
    ):
        if self.latest_result is None:
            print("Run calibration ('c') first before saving.")
            return

        t_wb = self.latest_result["t_world_base_link"]
        q_wb = self.latest_result["quat_xyzw"]

        # 1. Update transformations.json
        if os.path.exists(transformations_json_path):
            backup_path = transformations_json_path + ".bak"
            shutil.copy2(transformations_json_path, backup_path)
            with open(transformations_json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            updated = False
            for entry in data.get("transformations", []):
                if (
                    entry.get("parent_frame_id") == self.world_frame
                    and entry.get("child_frame_id") == self.base_link_frame
                ):
                    entry["x"] = round(float(t_wb[0]), 6)
                    entry["y"] = round(float(t_wb[1]), 6)
                    entry["z"] = round(float(t_wb[2]), 6)
                    entry["qx"] = round(float(q_wb[0]), 7)
                    entry["qy"] = round(float(q_wb[1]), 7)
                    entry["qz"] = round(float(q_wb[2]), 7)
                    entry["qw"] = round(float(q_wb[3]), 7)
                    updated = True
                    break

            if not updated:
                data.setdefault("transformations", []).append({
                    "parent_frame_id": self.world_frame,
                    "child_frame_id": self.base_link_frame,
                    "x": round(float(t_wb[0]), 6),
                    "y": round(float(t_wb[1]), 6),
                    "z": round(float(t_wb[2]), 6),
                    "qx": round(float(q_wb[0]), 7),
                    "qy": round(float(q_wb[1]), 7),
                    "qz": round(float(q_wb[2]), 7),
                    "qw": round(float(q_wb[3]), 7),
                })

            with open(transformations_json_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
                f.write("\n")
            print(f"[SAVED] Updated {transformations_json_path} (backup at {backup_path})")
        else:
            print(f"[SKIP] {transformations_json_path} not found.")

        # 2. Update tc_base_link.yaml
        if os.path.exists(tc_yaml_path):
            yaml_content = (
                "/**:\n"
                "  ros__parameters:\n"
                f'    controlled_frame: "{self.base_link_frame}"\n'
                f'    parent_of_controlled_frame: "{self.world_frame}"\n'
                f"    start_position: [{t_wb[0]:.6f}, {t_wb[1]:.6f}, {t_wb[2]:.6f}]\n"
                f"    start_orientation_quat: [{q_wb[0]:.7f}, {q_wb[1]:.7f}, {q_wb[2]:.7f}, {q_wb[3]:.7f}]\n"
            )
            with open(tc_yaml_path, "w", encoding="utf-8") as f:
                f.write(yaml_content)
            print(f"[SAVED] Updated {tc_yaml_path}")

        print(
            "\nNOTE: Restart `ros2 run static_transforms static_tf_broadcaster` to broadcast the new TF,\n"
            "and update `self.base_to_world_homogeneous` in `new_controller.py` and `watchdog.py` "
            "with the matrix printed above!"
        )

    def print_samples(self):
        if not self.samples:
            print("No samples captured yet.")
            return
        errors = self.latest_result["errors_m"] if (
            self.latest_result is not None and len(self.latest_result["errors_m"]) == len(self.samples)
        ) else None
        print(f"\nCaptured samples ({len(self.samples)}):")
        for idx, s in enumerate(self.samples):
            pw = s["p_world"]
            tb = s["t_fk"]
            err_str = f" | residual={errors[idx] * 1000:.2f} mm" if errors is not None else ""
            print(
                f"  [{idx:2d}] wrist_in_base=({tb[0]:+.3f}, {tb[1]:+.3f}, {tb[2]:+.3f}) "
                f"mocap_in_world=({pw[0]:+.3f}, {pw[1]:+.3f}, {pw[2]:+.3f}){err_str}"
            )

    def interactive_loop(self):
        self.ensure_marker_frame_selected()
        self.check_tf_connectivity()

        print(
            "\nInstructions:\n"
            "  1. Tape/mount your OptiTrack rigid body firmly anywhere on the UR5e wrist/gripper.\n"
            "  2. Move the UR5e (Freedrive or Teach Pendant) to 15-25 diverse 3D positions,\n"
            "     AND vary wrist tilt/roll (joints 4, 5, 6) across poses.\n"
            "  3. Hold the robot steady at each pose and press [Enter] to record.\n\n"
            "Commands:\n"
            "  [Enter] : Capture current pose\n"
            "  c       : Compute calibration\n"
            "  l       : List captured samples (& residuals)\n"
            "  d [idx] : Delete sample #idx (or last sample if idx omitted)\n"
            "  s       : Save calibration to transformations.json & tc_base_link.yaml\n"
            "  q       : Quit\n"
        )

        while rclpy.ok():
            try:
                cmd = input(f"\n[Samples: {len(self.samples)}] Command ([Enter]=capture, c=compute, s=save, l=list, d=del, q=quit): ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting calibrator.")
                break

            if cmd == "":
                ok, info = self.capture_sample()
                if ok:
                    pw = info["p_world"]
                    tb = info["t_fk"]
                    print(
                        f"  -> Captured sample #{len(self.samples) - 1} | "
                        f"wrist=({tb[0]:+.3f}, {tb[1]:+.3f}, {tb[2]:+.3f}) m | "
                        f"mocap=({pw[0]:+.3f}, {pw[1]:+.3f}, {pw[2]:+.3f}) m | "
                        f"jitter={info['mocap_spread_mm']:.2f} mm"
                    )
                    self.latest_result = None
                    self.print_diversity_hint()
                else:
                    print(f"  [REJECTED] {info}")

            elif cmd.lower() == "c":
                try:
                    self.run_calibration()
                except Exception as exc:
                    print(f"  [ERROR] {exc}")

            elif cmd.lower() == "l":
                self.print_samples()

            elif cmd.lower().startswith("d"):
                if not self.samples:
                    print("  No samples to delete.")
                    continue
                parts = cmd.split()
                try:
                    del_idx = int(parts[1]) if len(parts) > 1 else (len(self.samples) - 1)
                    removed = self.samples.pop(del_idx)
                    self.latest_result = None
                    self.save_session()
                    print(f"  Deleted sample #{del_idx} (captured at {removed['timestamp']}).")
                except (ValueError, IndexError):
                    print(f"  Invalid sample index. Valid range: 0..{len(self.samples) - 1}")

            elif cmd.lower() == "s":
                self.save_to_config_files()

            elif cmd.lower() == "q":
                print(f"Session saved at: {self.session_file}")
                break
            else:
                print("  Unknown command. Use [Enter], c, l, d [idx], s, or q.")


def main(args=None):
    parser = argparse.ArgumentParser(
        description="Interactive UR5e <-> OptiTrack extrinsic calibration node (Method 1)."
    )
    parser.add_argument(
        "--marker-frame",
        type=str,
        default="",
        help="OptiTrack rigid body TF frame on the wrist (e.g. rigid_body_9). Auto-prompts if omitted.",
    )
    parser.add_argument("--world-frame", type=str, default="world")
    parser.add_argument("--base-link-frame", type=str, default="base_link")
    parser.add_argument("--eef-frame", type=str, default="wrist_3_link")
    parser.add_argument(
        "--known-offset",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=None,
        help="Optional known 3D offset (meters) of rigid body origin in wrist_3_link.",
    )
    parser.add_argument(
        "--session",
        type=str,
        default=None,
        help="Path to load/resume an existing calibration JSON session (can also solve offline).",
    )
    parser.add_argument(
        "--solve-only",
        action="store_true",
        help="Solve an existing --session file offline and exit without connecting to live TF.",
    )
    parsed_args, ros_args = parser.parse_known_args(args=args)

    if parsed_args.solve_only:
        if not parsed_args.session or not os.path.exists(parsed_args.session):
            print("Error: --solve-only requires an existing --session <path.json>.")
            sys.exit(1)
        with open(parsed_args.session, "r", encoding="utf-8") as f:
            payload = json.load(f)
        samples = payload["samples"]
        r_fk = np.array([s["R_fk"] for s in samples], dtype=np.float64)
        t_fk = np.array([s["t_fk"] for s in samples], dtype=np.float64)
        p_world = np.array([s["p_world"] for s in samples], dtype=np.float64)
        res = solve_extrinsic_calibration(
            r_fk, t_fk, p_world, known_wrist_offset=parsed_args.known_offset
        )
        print(f"Solved {len(samples)} samples | RMSE = {res['rmse_m'] * 1000:.3f} mm")
        print(f"Translation (world -> base_link): {res['t_world_base_link'].tolist()}")
        print(f"Quaternion xyzw                 : {res['quat_xyzw'].tolist()}")
        print(f"Wrist offset (in eef_frame)     : {res['p_wrist'].tolist()}")
        return

    if not _HAS_ROS2:
        print(
            "Error: rclpy / tf2_ros not found. Make sure you sourced your ROS 2 environment "
            "(e.g. `source /opt/ros/humble/setup.bash && source ~/USTA1.1/ros_workspace/install/setup.bash`)."
        )
        sys.exit(1)

    rclpy.init(args=ros_args)
    node = OptitrackRobotCalibrator(
        marker_frame=parsed_args.marker_frame,
        world_frame=parsed_args.world_frame,
        base_link_frame=parsed_args.base_link_frame,
        eef_frame=parsed_args.eef_frame,
        known_offset=parsed_args.known_offset,
        session_file=parsed_args.session,
    )

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    try:
        node.interactive_loop()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
