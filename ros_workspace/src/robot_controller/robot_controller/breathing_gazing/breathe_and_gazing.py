import threading
import traceback
import time

import numpy as np
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt

import rclpy
from rclpy.signals import SignalHandlerOptions

from experiment.exp_config import BREATHING_PERIOD, BREATHING_AMPLITUDE
from robot_control.new_controller import NewController
import robot_controller.breathing.breathing_src as breathing_src
import utilities.control_and_filters as control_and_filters_utils
import utilities.geometry as geometry_utils
import utilities.linear_algebra as linear_algebra
import ur5e_kinematic.ur5e_kinematics as ur5e_kinematics

class BreatheAndGazeController(NewController):
    
    def init_breather(self):

        self.breathe_dict = {}
        self.breathe_dict["control_rate"] = self.control_rate

        human_data_path = "/home/kovan/USTA1.1/ros_workspace/src/robot_controller/robot_controller/breathing/breathe_data.npy"
        f = np.load(human_data_path)               
        self.breathe_dict["f"] = f
        
        self.breathe_period, amplitude = BREATHING_PERIOD, BREATHING_AMPLITUDE
        freq = 1.0 / self.breathe_period  # Named as beta in the paper
        self.breathe_dict["freq"] = freq
        self.breathe_dict["amplitude"] = amplitude
                
        self.num_of_breathing_joints = 2  # Breathing with joint 1 and 2 (shoulder and elbow)

        if self.breathe_controller is None:
            self.breathe_controller = breathing_src.Breather(self.breathe_dict, self.joint_states_global["pos"])
        else:
            self.breathe_controller.reset()

    def __init__(self, name = "breathe_and_gazing_controller", do_breathing = True, do_gazing = True, use_helmet = False, use_fake_target = False, use_face_detection = False):
        super().__init__(name)

        self.use_helmet = use_helmet
        self.use_fake_target = use_fake_target
        self.use_face_detection = use_face_detection
        self.gaze_target_name = "helmet_face"
        if use_fake_target:
            self.gaze_target_name = "gaze_target"
        if use_face_detection:
            self.gaze_target_name = "detected_face"
        if use_helmet:
            self.gaze_target_name = "helmet_face"
                            
        self.num_of_breathing_joints = 2  # Breathing with joint 1 and 2 (shoulder and elbow)
        self.num_of_gazing_joints = 4 # All the rest

        self.prev_dist_to_target = 0
        self.gaze_filter = control_and_filters_utils.LinearFilter(alpha=0.05)
        self.target_pos_alpha = 0.04   # ~3.3 Hz LPF at 500 Hz
        self.target_quat_alpha = 0.03  # ~2.4 Hz quaternion NLERP LPF
        self.target_position_smoother = control_and_filters_utils.VectorLinearFilter(alpha=self.target_pos_alpha, dimension=3)
        self.target_filter_initialized = False
        self.filtered_target_quat = None
        
        self.breathe_controller = None
        
        self.do_breathing = do_breathing
        self.do_gazing = do_gazing
        
    def init_log_buffers(self):        
        super().init_log_buffers()

        self.cx_arr = []
        self.cz_arr = []
        self.log_gaze_corrections = False
        
        self.breath_forwards = []
        self.log_breath_forwards = False
        
        self.raw_gaze_velocities = []
        self.filtered_gaze_velocities = []
        self.log_gaze_velocities = False
        
        self.raw_target_positions = []
        self.filtered_target_positions = []
        self.log_target_positions = False
        
        self.debug_array = []


    def set_breathing_gazing(self, go_home=True, go_home_speed=0.3):        
        try:
            self.breathing_task = np.zeros(3)
            self.breathe_velocities = np.zeros(2)
            self.target_in_base_position = np.zeros(3)
            self.min_dist_to_target = 1.0
            self.waist_limit_scaler = control_and_filters_utils.LinearScaler(min_input=0.5, max_input=1.5, min_output=1.0, max_output=0.1)
            self.forward_smoother = control_and_filters_utils.LinearFilter(alpha=0.3)
            self.target_position_smoother = control_and_filters_utils.VectorLinearFilter(alpha=self.target_pos_alpha, dimension=3)
            self.target_filter_initialized = False
            self.filtered_target_quat = None
            self.gaze_filter.reset()
            
            self.gripper.close_async()
            
            if go_home:
                self.go_to_home_pos(go_home_speed)                    
                    
            if self.do_breathing:
                self.init_breather()
                self.breathe_controller.reset()
                
            self.breathing_gazing_start_time = time.perf_counter()
            if self.log_frequencies:
                self.freq_start_time = time.perf_counter()
                
        except Exception as e:
            print("Error in setting breathing and gazing: ", traceback.format_exc())
            self.stop_movement()

    @staticmethod
    def _soft_deadzone_and_clamp(vel, limit, deadband=0.03):
        if abs(vel) <= deadband:
            return 0.0
        return float(np.clip(np.sign(vel) * (abs(vel) - deadband), -limit, limit))

    def _pose_to_base_homo(self, position, orientation):
        target_to_world_homo = np.eye(4)
        target_to_world_homo[0:3, 0:3] = R.from_quat([
            orientation[0],
            orientation[1],
            orientation[2],
            orientation[3],
        ]).as_matrix()
        target_to_world_homo[0:3, 3] = np.array([
            position[0],
            position[1],
            position[2],
        ])
        return self.world_to_base_homogeneous @ target_to_world_homo

    def _compute_gaze_angles(self, target_to_base):
        q_pos = self.joint_states_global["pos"]

        # waist
        base_to_shoulder = ur5e_kinematics.base_to_shoulder_transformation(q_pos)
        target_in_shoulder = base_to_shoulder @ target_to_base
        target_in_shoulder_pos = np.array([target_in_shoulder[0, 3], target_in_shoulder[1, 3], 0.0])
        target_in_shoulder_norm = max(1e-4, np.linalg.norm(target_in_shoulder_pos))
        var1 = target_in_shoulder_pos[0] / target_in_shoulder_norm
        waist = np.arccos(var1) if -1.0 <= var1 <= 1.0 else 0.0
        waist = waist if target_in_shoulder_pos[1] > 0 else -waist
        waist = geometry_utils.angular_wrap(waist)
        if waist + q_pos[0] <= ur5e_kinematics.JOINT_LIMITS[0, 0]:
            waist += 2 * np.pi
        elif waist + q_pos[0] >= ur5e_kinematics.JOINT_LIMITS[0, 1]:
            waist -= 2 * np.pi

        # wrist1
        base_to_w1 = ur5e_kinematics.base_to_wrist1_transformation(q_pos)
        target_in_w1 = base_to_w1 @ target_to_base
        px, py = target_in_w1[0, 3], target_in_w1[1, 3]
        target_in_w1_norm = max(1e-4, np.hypot(px, py))
        d0 = 0.0997
        var1 = d0 / target_in_w1_norm
        var2 = -py / target_in_w1_norm
        if -1.0 <= var1 <= 1.0 and -1.0 <= var2 <= 1.0:
            wrist1 = np.arccos(var1) - np.arccos(var2)
        else:
            wrist1 = 0.0
        wrist1 = geometry_utils.angular_wrap(wrist1)
        if wrist1 + q_pos[3] <= ur5e_kinematics.JOINT_LIMITS[3, 0]:
            wrist1 += 2 * np.pi
        elif wrist1 + q_pos[3] >= ur5e_kinematics.JOINT_LIMITS[3, 1]:
            wrist1 -= 2 * np.pi

        # wrist2
        base_to_w2 = ur5e_kinematics.base_to_wrist2_transformation(q_pos)
        target_in_w2 = base_to_w2 @ target_to_base
        target_in_w2_pos = np.array([target_in_w2[0, 3], target_in_w2[1, 3], 0.0])
        target_in_w2_norm = max(1e-4, np.linalg.norm(target_in_w2_pos))
        var1 = target_in_w2_pos[1] / target_in_w2_norm
        wrist2 = np.arccos(var1) if -1.0 <= var1 <= 1.0 else 0.0
        wrist2 = -wrist2 if target_in_w2_pos[0] > 0 else wrist2
        wrist2 = geometry_utils.angular_wrap(wrist2)

        # wrist3 (wrist3 is also eef)
        if not self.use_face_detection:
            base_to_w3 = ur5e_kinematics.get_inverse_ee_transformation(q_pos)
            target_in_w3 = base_to_w3 @ target_to_base
            target_in_w3_y = np.array([target_in_w3[0, 1], target_in_w3[1, 1], 0.0])
            target_in_w3_y_norm = max(1e-4, np.linalg.norm(target_in_w3_y))
            if target_in_w3_y_norm < 0.35:
                wrist3 = 0.0
            else:
                var1 = target_in_w3_y[1] / target_in_w3_y_norm
                wrist3 = np.arccos(var1) if -1.0 <= var1 <= 1.0 else 0.0
                wrist3 = -wrist3 if target_in_w3_y[0] > 0 else wrist3
                wrist3 = geometry_utils.angular_wrap(wrist3)

            # --- Limit-aware unwrapping for Wrist 3 (Joint 6) ---
            current_q6 = q_pos[5]
            q6_limits = ur5e_kinematics.JOINT_LIMITS[5]  # [-2*pi, 2*pi]
            margin = 0.25  # 15 degrees margin from hard limits
            candidates = [
                current_q6 + wrist3,
                current_q6 + wrist3 + 2 * np.pi,
                current_q6 + wrist3 - 2 * np.pi,
            ]
            valid_candidates = [
                c for c in candidates
                if (q6_limits[0] + margin) <= c <= (q6_limits[1] - margin)
            ]
            if valid_candidates:
                best_target = min(valid_candidates, key=lambda c: abs(c - (current_q6 + wrist3)))
                wrist3 = best_target - current_q6
            else:
                if current_q6 <= q6_limits[0] + margin:
                    wrist3 = max(0.1, wrist3)
                elif current_q6 >= q6_limits[1] - margin:
                    wrist3 = min(-0.1, wrist3)
        else:
            wrist3 = 0.0

        return waist, wrist1, wrist2, wrist3, px, py

    def get_gaze_velocities(
        self,
        target_position=[0.5, 0.25, 0.4],
        target_orientation=[0.7071068, 0, 0, 0.7071068],
        breathing_task=np.zeros(3),
        breathe_velocities=np.zeros(2),
        waist_ratio=0.4,
        joint_limits=np.array([1.0, 2.0, 1.0, 2.5]),
        raw_target_position=None,
        raw_target_orientation=None,
    ):
        total_error = np.zeros(4)

        try:
            target_to_base = np.eye(4)

            ee_in_world = self.get_current_coordinate()
            ee_in_world = self.base_to_world_homogeneous @ np.concatenate((ee_in_world, [1]))

            pos = np.array([
                target_position[0] - ee_in_world[0],
                target_position[1] - ee_in_world[1],
                target_position[2] - ee_in_world[2],
            ])
            dist_to_target = np.linalg.norm(pos)
            dist_to_target = dist_to_target * 0.1 + self.prev_dist_to_target * 0.9
            self.prev_dist_to_target = dist_to_target
            self.gaze_multiplier = 3

            gazing_velocities = np.zeros(self.num_of_gazing_joints)

            try:
                target_to_base = self._pose_to_base_homo(target_position, target_orientation)
                waist, wrist1, wrist2, wrist3, px, py = self._compute_gaze_angles(target_to_base)

                waist_limit = self.waist_limit_scaler.scale(abs(waist))
                gazing_velocities[0] = self._soft_deadzone_and_clamp(
                    waist * self.gaze_multiplier * waist_ratio,
                    waist_limit,
                )
                gazing_velocities[1] = self._soft_deadzone_and_clamp(
                    wrist1 * self.gaze_multiplier,
                    joint_limits[1],
                )
                gazing_velocities[2] = self._soft_deadzone_and_clamp(
                    wrist2 * self.gaze_multiplier * (1 - waist_ratio),
                    joint_limits[2],
                )
                if not self.use_face_detection:
                    gazing_velocities[3] = self._soft_deadzone_and_clamp(
                        wrist3 * 4,
                        joint_limits[3],
                    )
                else:
                    gazing_velocities[3] = 0.0

                wrist1_ff = 0.0
                if self.do_breathing and (np.any(breathe_velocities) or np.any(breathing_task)):
                    q_pos = self.joint_states_global["pos"]
                    th234 = q_pos[1] + q_pos[2] + q_pos[3]
                    vx_sh, vz_sh = breathing_task[0], breathing_task[2]
                    vx_w1 = np.cos(th234) * vx_sh + np.sin(th234) * vz_sh
                    vy_w1 = -np.sin(th234) * vx_sh + np.cos(th234) * vz_sh
                    d0 = 0.0997
                    r2 = max(1e-4, px * px + py * py)
                    omega_23 = breathe_velocities[0] + breathe_velocities[1]
                    s_px = -1.0 if px < 0 else 1.0
                    wrist1_ff = (
                        -omega_23
                        + (-px * vy_w1 + py * vx_w1) / r2
                        + s_px * (d0 / (r2 * np.sqrt(max(1e-6, r2 - d0 * d0)))) * (px * vx_w1 + py * vy_w1)
                    )

                if raw_target_position is not None:
                    raw_ori = target_orientation if raw_target_orientation is None else raw_target_orientation
                    raw_target_to_base = self._pose_to_base_homo(raw_target_position, raw_ori)
                    raw_waist, raw_wrist1, raw_wrist2, raw_wrist3, _, _ = self._compute_gaze_angles(raw_target_to_base)
                    total_error = np.array([raw_waist, raw_wrist1, raw_wrist2, raw_wrist3])
                else:
                    total_error = np.array([waist, wrist1, wrist2, wrist3])

                if self.log_gaze_velocities:
                    self.raw_gaze_velocities.append(gazing_velocities.copy())
                gazing_velocities = self.gaze_filter.filter(gazing_velocities).copy()
                gazing_velocities[1] = np.clip(gazing_velocities[1] + wrist1_ff, -joint_limits[1], joint_limits[1])
                if self.log_gaze_velocities:
                    self.filtered_gaze_velocities.append(gazing_velocities.copy())

            except Exception as e:
                gazing_velocities = np.zeros(self.num_of_gazing_joints)
                print("Error in getting target position: ", traceback.format_exc())
            finally:
                target_in_base_position = np.array([target_to_base[0, 3], target_to_base[1, 3], target_to_base[2, 3]])
                return gazing_velocities, target_in_base_position, total_error

        except Exception as e:
            print("Error in getting gaze velocities: ", traceback.format_exc())
            return np.zeros(self.num_of_gazing_joints), np.zeros(3), np.zeros(4)

    def get_breathe_velocities(self, forward_movement=0.0):
        
        try:
            breathing_velocities = np.zeros(self.num_of_breathing_joints)
            breathing_velocities = self.breathe_controller.step(self.joint_states_global["pos"], forward_movement)
            return breathing_velocities
        except Exception as e:
            print("Error in getting breathe velocities: ", traceback.format_exc())
            return np.zeros(self.num_of_breathing_joints)

    def change_control_rate(self, new_rate):
        if self.do_breathing:
            self.breathe_controller.control_rate = new_rate
        return super().change_control_rate(new_rate)

    def breathe_step(self):
        helmet_position = self.helmet_pose[:3]
        helmet_in_base = self.world_to_base_homogeneous @ np.array([helmet_position[0], helmet_position[1], helmet_position[2], 1.0]).T
        helmet_distance = np.linalg.norm(helmet_in_base[:2])
        forward = 0.0 if helmet_distance == 0 or helmet_distance > self.min_dist_to_target else helmet_distance-self.min_dist_to_target
        forward = np.clip(forward, -0.7, 0.7)
        forward = self.forward_smoother.filter(forward)
        if self.log_breath_forwards:
            self.breath_forwards.append(forward)
        breathe_velocities, self.breathing_task, cx, cz = self.get_breathe_velocities(forward_movement = forward)
        self.breathe_velocities = breathe_velocities
        if self.log_gaze_corrections:
            self.cx_arr.append(cx)
            self.cz_arr.append(cz)
            
        return breathe_velocities

    def gaze_step(self, target_in_world=None):
        gaze_velocities = np.zeros(self.num_of_gazing_joints)

        if target_in_world is None:
            target_in_world = self.helmet_pose
        if target_in_world is None:
            return gaze_velocities, np.zeros(self.num_of_gazing_joints)

        target_position_raw = [
            target_in_world[0],
            target_in_world[1],
            target_in_world[2],
        ]
        if not self.target_filter_initialized:
            self.target_position_smoother.set_value(target_position_raw)
            self.target_filter_initialized = True
        target_position = self.target_position_smoother.filter(target_position_raw).copy()
        if self.log_target_positions:
            self.raw_target_positions.append(target_position_raw)
            self.filtered_target_positions.append(target_position)

        if len(target_in_world) == 7:
            q_raw = np.array([
                target_in_world[3],
                target_in_world[4],
                target_in_world[5],
                target_in_world[6],
            ], dtype=float)
            q_norm = np.linalg.norm(q_raw)
            q_raw = q_raw / q_norm if q_norm > 1e-8 else np.array([0.0, 0.0, 0.0, 1.0])
        else:
            q_raw = np.array([0.7071068, 0.0, 0.0, 0.7071068], dtype=float)

        if self.filtered_target_quat is None:
            self.filtered_target_quat = q_raw.copy()
        else:
            q_aligned = -q_raw if np.dot(q_raw, self.filtered_target_quat) < 0.0 else q_raw
            self.filtered_target_quat = (
                self.target_quat_alpha * q_aligned
                + (1.0 - self.target_quat_alpha) * self.filtered_target_quat
            )
            self.filtered_target_quat /= np.linalg.norm(self.filtered_target_quat)
        target_orientation = self.filtered_target_quat

        gaze_velocities, self.target_in_base_position, total_error = self.get_gaze_velocities(
            target_position=target_position,
            target_orientation=target_orientation,
            breathing_task=np.array([self.breathing_task[0], 0.0, self.breathing_task[1]]),
            breathe_velocities=self.breathe_velocities,
            waist_ratio=0.5,
            raw_target_position=target_position_raw,
            raw_target_orientation=q_raw,
        )

        return gaze_velocities, total_error

    def breathe_and_gaze_step(self, target_in_world=None):
        if self.log_frequencies:
            self.freqs.append(1.0 / (time.perf_counter() - self.freq_start_time))
            self.freq_start_time = time.perf_counter()

        breathe_velocities = np.zeros(self.num_of_breathing_joints)
        gaze_velocities = np.zeros(self.num_of_gazing_joints)
        total_gaze_error = np.zeros(self.num_of_gazing_joints)

        if self.do_breathing:
            breathe_velocities = self.breathe_step()

        if self.do_gazing:
            gaze_velocities, total_gaze_error = self.gaze_step(target_in_world=target_in_world)

        total_velocities = np.array([
            gaze_velocities[0],
            breathe_velocities[0],
            breathe_velocities[1],
            gaze_velocities[1],
            gaze_velocities[2],
            gaze_velocities[3],
        ])

        return total_velocities, total_gaze_error


    def prepare_log_plots(self):
        super().prepare_log_plots()
        
        if hasattr(self, 'cx_arr') and len(self.cx_arr) > 0 and hasattr(self, 'cz_arr') and len(self.cz_arr) > 0:    
            plt.figure(self.figure_index)
            self.figure_index += 1
            plt.plot(self.cx_arr, label="Correction X")
            plt.plot(self.cz_arr, label="Correction Z")
            plt.title("Correction Factors Over Time")
            plt.xlabel("Time Step")
            plt.ylabel("Correction Value")
            plt.legend()
            #plt.show(block=False)
        
        if hasattr(self, 'breath_forwards') and len(self.breath_forwards) > 0:    
            plt.figure(self.figure_index)
            self.figure_index += 1
            plt.plot(self.breath_forwards, label="Breath Forward Movement")
            plt.title("Breath Forward Movement Over Time")
            plt.xlabel("Time Step")
            plt.ylabel("Forward Movement (m)")
            plt.legend()
            #plt.show(block=False)

        if hasattr(self, 'raw_gaze_velocities') and len(self.raw_gaze_velocities) > 0:
            for i in range(self.num_of_gazing_joints):
                plt.figure(self.figure_index)
                self.figure_index += 1
                plt.plot([v[i] for v in self.raw_gaze_velocities], label=f"Raw Gaze Velocity for Gaze Joint {i+1}")
                plt.plot([v[i] for v in self.filtered_gaze_velocities], label=f"Filtered Gaze Velocity for Gaze Joint {i+1}")
                plt.title(f"Gaze Velocities for Gaze Joint {i+1} Over Time")
                plt.xlabel("Time Step")
                plt.ylabel("Velocity (rad/s)")
                plt.legend()
                #plt.show(block=False)
                
        if hasattr(self, 'raw_target_positions') and len(self.raw_target_positions) > 0:
            for i in range(3):  # For x, y, z
                plt.figure(self.figure_index)
                self.figure_index += 1
                plt.plot([pos[i] for pos in self.raw_target_positions], label=f"Raw Target Position {['X', 'Y', 'Z'][i]}")
                plt.plot([pos[i] for pos in self.filtered_target_positions], label=f"Filtered Target Position {['X', 'Y', 'Z'][i]}")
                plt.title(f"Target Positions for {['X', 'Y', 'Z'][i]} Over Time")
                plt.xlabel("Time Step")
                plt.ylabel("Position (m)")
                plt.legend()
                #plt.show(block=False)

        if hasattr(self, 'debug_array') and len(self.debug_array) > 0:
            plt.figure(self.figure_index)
            self.figure_index += 1
            plt.plot(self.debug_array, label="Debug Array")
            plt.title("Debug Array Over Time")
            plt.xlabel("Time Step")
            plt.ylabel("Value")
            plt.legend()
            #plt.show(block=False)
        

    def scale_speeds(self, scale=1.0):
        super().scale_speeds(scale)
        if self.breathe_controller is not None:
            self.breathe_controller.scale_frequency(scale)

    def start_controller(self, speed=0.3, go_home=True):
        super().start_controller(speed, go_home)
        
        self.set_breathing_gazing(go_home=go_home)
        
        
def spin_thread(node, executor=None):
    
    try:
        rclpy.spin(node, executor=executor)
    except Exception as e:
        print("Error in spin_thread: ", traceback.format_exc())


def main(args=None):

    try:
        rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)    
        breathing_gazing_controller = BreatheAndGazeController(do_breathing=True, do_gazing=True)
        
        controller_spin_thread = threading.Thread(target=spin_thread, args=(breathing_gazing_controller,))
        controller_spin_thread.start()
        
        breathing_gazing_controller.start_controller(speed=0.3)
        
        runtime = input("Enter desired runtime in seconds (default 30): ")
        try:
            runtime = float(runtime)
        except ValueError:
            runtime = 30.0
        target_frequency = input("Enter desired target frequency in Hz (default 500): ")
        try:
            target_frequency = float(target_frequency)
            if target_frequency <= 0:
                print("Target frequency must be positive. Using default 500 Hz.")
                target_frequency = 500.0
        except ValueError:
            target_frequency = 500.0
        print(f"Running for {runtime} seconds with target frequency of {target_frequency} Hz.")
        breathing_gazing_controller.change_control_rate(target_frequency)
                        
        start_time = time.perf_counter()
        while rclpy.ok() and (time.perf_counter() - start_time) < runtime:
                                    
            total_velocities, _ = breathing_gazing_controller.breathe_and_gaze_step()
            breathing_gazing_controller.publish_velocity_command(total_velocities)
                                
            breathing_gazing_controller.ros_rate.sleep()

        breathing_gazing_controller.stop_movement()
    except KeyboardInterrupt:
        breathing_gazing_controller.stop_movement()
        print("KeyboardInterrupt received, shutting down main loop...")
    except Exception as e:    
        print("Error in main: ", traceback.format_exc())   
        pass
    
    breathing_gazing_controller.shutdown_controller()
    
    rclpy.try_shutdown()
    controller_spin_thread.join()

        
    print("\n take care of yourself \n")