import traceback
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
import rclpy.time
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener

from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point, Quaternion
from mocap4r2_msgs.msg import RigidBodies, Markers, RigidBody, Marker as MocapMarker

import numpy as np
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt

from .robotiq_gripper import RobotiqGripper as robotiq_gripper
import ur5e_kinematic.ur5e_kinematics as ur5e_kinematics
import utilities.linear_algebra as linalg_utils
import utilities.geometry as geometry_utils
import utilities.control_and_filters as control_and_filters

class GripperController:
    def __init__(self, host, port):
        self.host = host # The robot's computer address
        self.port = port # The gripper's port number
        self.gripper = None
        self._init_gripper()

    def _init_gripper(self):
        print("Creating gripper...")
        self.gripper = robotiq_gripper()
        print("Connecting to gripper...")
        self.gripper.connect(self.host, self.port)
        print("Activating gripper...")
        self.gripper.activate(auto_calibrate=False)
        
        self.close()

    def open(self, speed=255, force=255):
        self.gripper.move_and_wait_for_pos(0, speed, force)
        # self.pub.publish(String("0.0"))

    def close(self, speed=255, force=255):
        self.gripper.move_and_wait_for_pos(255, speed, force)
        # self.pub.publish(String("0.7"))

    def close_async(self, speed=255, force=255):
        self.gripper.move(255, speed, force)
        
    def open_async(self, speed=255, force=255):
        self.gripper.move(0, speed, force)

    def move_gripper(self, pos, speed=255, force=255):
        pos = 0 if pos < 0 else (255 if pos > 255 else pos)
        self.gripper.move_and_wait_for_pos(pos, speed, force)
        
    def current_pos(self):        
        return self.gripper.get_current_position()

class CubicSplineController():    
    def rotation_vector(self, desired_orientation, start_orientation=None):
        if start_orientation is None:
            start_orientation_matrix = self.robot.get_current_orientation()
        else:
            start_orientation_matrix = linalg_utils.quaternion_to_rotation_matrix(start_orientation) if len(start_orientation) == 4 else start_orientation
        
        desired_orientation_matrix = linalg_utils.quaternion_to_rotation_matrix(desired_orientation) if len(desired_orientation) == 4 else desired_orientation
        start_to_desired = desired_orientation_matrix @ start_orientation_matrix.T
        rotvec = linalg_utils.rotation_matrix_to_rotvec(start_to_desired)
        return rotvec

    def __init__(self, robot, start_point, end_point, start_derivative, end_derivative, desired_orientation = None, speed = 0.05, control_rate = 500):
        self.robot = robot
        self.start_point = start_point
        self.end_point = end_point
        self.end_point_changed = False
        self.start_derivative = start_derivative
        self.end_derivative = end_derivative
        self.desired_orientation = desired_orientation
        self.desired_orientation_changed = False
        self.speed = speed if speed < 0.9 else 0.9
        self.control_rate = control_rate  # Hz

        self.slow_start_threshold = 0.01
        self.slow_end_threshold = self.speed * self.speed

        self.t = 0.0

        self.tick_counter = 1
        self.slow_calculation_tick_threshold = 25

        self.x_coordinate, \
        self.y_coordinate, \
        self.z_coordinate, \
        self.x_derivative, \
        self.y_derivative, \
        self.z_derivative, \
        self.x_second_derivative, \
        self.y_second_derivative, \
        self.z_second_derivative = self.calculate_cubic_spline_equations()
        self.robot.publish_marker_array(self.trajectory_MarkerArray())
        #self.robot.publish_marker_array(self.derivatives_MarkerArray())
        
        self.speed_scale_smoother = control_and_filters.LinearFilter(alpha=7/self.control_rate)
                
        self.trajectory_length = self.calculate_curve_length()
        self.distance_traveled = 0.0
                
        self.initial_time_estimate = self.calculate_remaining_time(self.trajectory_length, self.speed)
        self.estimated_total_time = self.initial_time_estimate
        self.robot.get_logger().info(f"Estimated time to complete trajectory: {self.estimated_total_time}")
        
        if desired_orientation is not None:
            desired_rot_speed = self.calculate_rotation_speed(desired_orientation, self.estimated_total_time)
        else:
            desired_rot_speed = np.zeros(3)
        self.desired_rot_speed = desired_rot_speed
        self.rotation_reached = False
        
        self.current_error = 0.0
        
        v = np.array([self.x_derivative(self.t), self.y_derivative(self.t), self.z_derivative(self.t)])
        a = np.array([self.x_second_derivative(self.t), self.y_second_derivative(self.t), self.z_second_derivative(self.t)])
        
        v_norm = np.linalg.norm(v)
        norm_T_prime = np.linalg.norm(np.cross(v, a)) / (v_norm ** 2)
        speed_scale = 1/(1 + norm_T_prime)
                
        speed_scale = min(speed_scale, 1.0)
        speed_scale *= self.calculate_threshold_based_speed_scaler()
        self.speed_scale_smoother.set_value(speed_scale)


    def calculate_rotation_speed(self, desired_orientation, remaining_time):
        rotvec = self.rotation_vector(desired_orientation)
        if remaining_time > 0:
            desired_rot_speed = rotvec / (remaining_time * 0.9)  # 0.9 is a safety factor to ensure we reach the desired orientation in time
        else:
            desired_rot_speed = np.zeros(3)
        return desired_rot_speed
                        
    def calculate_cubic_spline_equations(self, start_point=None, end_point=None, start_derivative=None, end_derivative=None):
        if start_point is None:
            start_point = self.start_point
        if end_point is None:
            end_point = self.end_point
        if start_derivative is None:
            start_derivative = self.start_derivative
        if end_derivative is None:
            end_derivative = self.end_derivative
        
        #self.robot.get_logger().info(f"Calculating cubic spline equations, start point: {start_point} - end point: {end_point} - start derivative: {start_derivative} - end derivative: {end_derivative}")
        x_coeff, y_coeff, z_coeff = geometry_utils.cubic_spline(start_pos=start_point, start_derivative=start_derivative, end_pos=end_point, end_derivative=end_derivative)
    
        x_coordinates = lambda t: x_coeff[0]*t**3 + x_coeff[1]*t**2 + x_coeff[2]*t + x_coeff[3]
        y_coordinates = lambda t: y_coeff[0]*t**3 + y_coeff[1]*t**2 + y_coeff[2]*t + y_coeff[3]
        z_coordinates = lambda t: z_coeff[0]*t**3 + z_coeff[1]*t**2 + z_coeff[2]*t + z_coeff[3]
    
        x_derivatives = lambda t: 3*x_coeff[0]*t**2 + 2*x_coeff[1]*t + x_coeff[2]
        y_derivatives = lambda t: 3*y_coeff[0]*t**2 + 2*y_coeff[1]*t + y_coeff[2]
        z_derivatives = lambda t: 3*z_coeff[0]*t**2 + 2*z_coeff[1]*t + z_coeff[2]
        
        x_second_derivatives = lambda t: 6*x_coeff[0]*t + 2*x_coeff[1]
        y_second_derivatives = lambda t: 6*y_coeff[0]*t + 2*y_coeff[1]
        z_second_derivatives = lambda t: 6*z_coeff[0]*t + 2*z_coeff[1]
        
        return x_coordinates, y_coordinates, z_coordinates, x_derivatives, y_derivatives, z_derivatives, x_second_derivatives, y_second_derivatives, z_second_derivatives
    
    def calculate_remaining_trajectory_length(self, num_points=400, start_t=None, x_coordinate=None, y_coordinate=None, z_coordinate=None):
        if start_t is None:
            start_t = self.t
        if x_coordinate is None:
            x_coordinate = self.x_coordinate
        if y_coordinate is None:
            y_coordinate = self.y_coordinate
        if z_coordinate is None:
            z_coordinate = self.z_coordinate

        length = 0.0
        prev_point = np.array([x_coordinate(start_t), y_coordinate(start_t), z_coordinate(start_t)])

        for i in range(1, num_points):
            t = start_t + (1 - start_t) * (i / num_points)
            curr_point = np.array([x_coordinate(t), y_coordinate(t), z_coordinate(t)])
            length += np.linalg.norm(curr_point - prev_point)
            prev_point = curr_point

        return length

    def calculate_curve_length(self, start_t=0.0, end_t=1.0, x_derivative=None, y_derivative=None, z_derivative=None):
        """
            Works faster than calculate_remaining_trajectory_length
        """
        if x_derivative is None:
            x_derivative = self.x_derivative
        if y_derivative is None:
            y_derivative = self.y_derivative
        if z_derivative is None:
            z_derivative = self.z_derivative

        length = 0.0
        
        t = start_t
        
        while t < end_t:
            dt = 0.001
            if t + dt > end_t:
                dt = end_t - t
            
            dx = x_derivative(t) * dt
            dy = y_derivative(t) * dt
            dz = z_derivative(t) * dt
            
            length += np.sqrt(dx**2 + dy**2 + dz**2)
            
            t += dt

        return length

    def calculate_remaining_time(self, length, speed = None):
        if speed is None:
            speed = self.speed
        
        return length / speed if speed > 0 else 5

    def calculate_threshold_based_speed_scaler(self):
        speed_scale = 1.0
        remaining_length = max(self.trajectory_length - self.distance_traveled, 0.0)
        if self.distance_traveled < self.slow_start_threshold:
            speed_scale = max((self.distance_traveled / self.slow_start_threshold), 0.35)
        if remaining_length < self.slow_end_threshold:
            speed_scale = max((remaining_length / self.slow_end_threshold), 0.1)

        return speed_scale

    def calculate_second_derivative_based_speed_scaler(self):
        v = np.array([self.x_derivative(self.t), self.y_derivative(self.t), self.z_derivative(self.t)])
        a = np.array([self.x_second_derivative(self.t), self.y_second_derivative(self.t), self.z_second_derivative(self.t)])
        
        v_norm = np.linalg.norm(v)
        if v_norm > 1e-5:
            norm_T_prime = np.linalg.norm(np.cross(v, a)) / (v_norm ** 2)
        else:
            norm_T_prime = 0.0
        speed_scale = 1/(1 + norm_T_prime)
                
        speed_scale *= 2
        speed_scale = min(speed_scale, 1.0)
        speed_scale *= self.calculate_threshold_based_speed_scaler()
        speed_scale = self.speed_scale_smoother.filter(speed_scale)
        
        return speed_scale

    
    def set_end_point(self, new_end_point):
        if np.linalg.norm(new_end_point - self.end_point) < 0.04: # If the new end point is very close to the current end point, we don't need to update it
            return
        
        self.end_point = new_end_point
        self.end_point_changed = True
    
    def set_desired_orientation(self, new_desired_orientation):
        if self.desired_orientation is not None and np.linalg.norm(self.rotation_vector(new_desired_orientation, start_orientation=self.desired_orientation)) < 0.04: # If the new desired orientation is very close to the current desired orientation, we don't need to update it
            return
        
        self.desired_orientation = new_desired_orientation
        self.desired_orientation_changed = True
        self.rotation_reached = False


    def refresh_derivatives(self):
        start_point = self.robot.get_current_coordinate()

        remaining_distance = np.linalg.norm(self.end_point - start_point)   
        tangent_magnitude = remaining_distance * 1.0  # Adjust this factor to control the magnitude of the tangent vectors

        velocity_desired = np.array([self.x_derivative(self.t), self.y_derivative(self.t), self.z_derivative(self.t)])
        param_derivative_norm = np.linalg.norm(velocity_desired)
        if param_derivative_norm > 1e-6:
            normalized_derivative = velocity_desired / param_derivative_norm
            start_derivative = normalized_derivative * tangent_magnitude
        else:
            start_derivative = np.zeros(3)
            
        end_deriv_norm = np.linalg.norm(self.end_derivative)
        if end_deriv_norm > 1e-6:
            safe_end_derivative = (self.end_derivative / end_deriv_norm) * tangent_magnitude
        else:
            safe_end_derivative = np.zeros(3)
        
        here_to_end_equations = self.calculate_cubic_spline_equations(
            start_point=start_point, 
            end_point=self.end_point, 
            start_derivative=start_derivative, 
            end_derivative=safe_end_derivative
        )
        self.robot.publish_marker_array(self.trajectory_MarkerArray(t=0.0 ,x_coordinate=here_to_end_equations[0], y_coordinate=here_to_end_equations[1], z_coordinate=here_to_end_equations[2], color=(1.0, 0.0, 0.0, 1.0), id_offset=600, draw_fully=True))
                
        self.t = 0.0
                                
        self.x_coordinate = here_to_end_equations[0]
        self.y_coordinate = here_to_end_equations[1]
        self.z_coordinate = here_to_end_equations[2]
        
        self.x_derivative = here_to_end_equations[3]
        self.y_derivative = here_to_end_equations[4]
        self.z_derivative = here_to_end_equations[5]
        
        self.x_second_derivative = here_to_end_equations[6]
        self.y_second_derivative = here_to_end_equations[7]
        self.z_second_derivative = here_to_end_equations[8]

        self.trajectory_length = self.distance_traveled + self.calculate_curve_length()
                    
    def get_cubic_velocities(self, speed_multiplier = 1.0, max_error = 0.003):
        if self.t >= 1.0:
            return np.zeros(6)
           
        # For time consuming checks and calculations
        if self.tick_counter % self.slow_calculation_tick_threshold == 0:           
            if not self.rotation_reached and self.desired_orientation is not None:
                rotvec = self.rotation_vector(self.desired_orientation)
                rotation_error_norm = np.linalg.norm(rotvec)
                if rotation_error_norm < 0.005:
                    self.desired_rot_speed = np.zeros(3)
                    self.robot.get_logger().info("Desired rotation reached.")
                    self.rotation_reached = True
                else:
                    remaining_time = self.calculate_remaining_time(self.calculate_remaining_trajectory_length())
                    self.desired_rot_speed = rotvec / (remaining_time * 0.9)
                    #self.robot.get_logger().info(f"Rotation error norm: {rotation_error_norm}, remaining time: {remaining_time}, updated desired rotational speed: {self.desired_rot_speed}")
                    self.rotation_reached = False
                    
            if self.desired_orientation_changed or self.end_point_changed or (self.current_error > max_error and self.t > 0.5 and self.t < 0.95):
                self.refresh_derivatives()
                self.desired_orientation_changed = False
                self.end_point_changed = False
              
        velocity_desired = np.array([self.x_derivative(self.t), self.y_derivative(self.t), self.z_derivative(self.t)])
        param_derivative_norm = np.linalg.norm(velocity_desired)
        
        if param_derivative_norm < 1e-5:
            self.t = 1.0
            return np.zeros(6)
        normalized_derivative = velocity_desired / param_derivative_norm

        desired_linear_speed = normalized_derivative * self.speed
        
        speed_scale = self.calculate_second_derivative_based_speed_scaler()

        #print(f"scale: {speed_scale:.3f}, travelled: {self.distance_traveled:.3f}, trajlen: {self.trajectory_length:.3f}", end="\r")
        desired_linear_speed *= speed_scale
        desired_rot_speed = self.desired_rot_speed * speed_scale
        
        curr_corr = self.robot.get_current_coordinate()
        #self.robot.publish_arrow(start_pos=curr_corr, end_pos=curr_corr + desired_linear_speed, color=(0.0, 1.0, 0.0, 1.0), id=789)
        
        desired_speed = np.concatenate((desired_linear_speed, desired_rot_speed))
        desired_speed *= speed_multiplier
                
        curr_speed = np.linalg.norm(desired_speed[:3])
        self.distance_traveled += curr_speed / self.control_rate
              
        self.current_error = np.linalg.norm(self.robot.get_current_coordinate() - np.array([self.x_coordinate(self.t), self.y_coordinate(self.t), self.z_coordinate(self.t)]))
        self.t += (curr_speed) / (np.linalg.norm(velocity_desired) * self.control_rate)
        self.t = min(self.t, 1.0)
                
        self.tick_counter += 1
                        
        return desired_speed
    
    
    def trajectory_MarkerArray(self, num_points=200, t=None, x_coordinate=None, y_coordinate=None, z_coordinate=None, color=(1.0, 1.0, 0.0, 1.0), id_offset=0, draw_fully=False):
        if x_coordinate is None:
            x_coordinate = self.x_coordinate
        if y_coordinate is None:
            y_coordinate = self.y_coordinate
        if z_coordinate is None:
            z_coordinate = self.z_coordinate
        if t is None:
            t = self.t
                
        marker_array = MarkerArray()
        num_points_max = num_points
        if not draw_fully:
            num_points = int((1-t) * num_points) if t < 1 else num_points
        counter = 0
        for i in range(num_points_max-num_points):
            dummy_marker = Marker()
            dummy_marker.action = Marker.DELETE
            dummy_marker.header.frame_id = self.robot.base
            dummy_marker.ns = "trajectory"
            dummy_marker.id = counter + id_offset
            counter += 1
            marker_array.markers.append(dummy_marker)
        for i in np.linspace(t, 1, num_points):
            point_marker = Marker()
            point_marker.header.frame_id = self.robot.base
            #point_marker.header.stamp = self.robot.get_clock().now().to_msg()
            point_marker.ns = "trajectory"
            point_marker.id = counter + id_offset
            counter += 1
            point_marker.type = Marker.SPHERE
            point_marker.action = Marker.ADD
            point_marker.scale.x = 0.01  # Diameter in x
            point_marker.scale.y = 0.01  # Diameter in y
            point_marker.scale.z = 0.01  # Diameter in z
            point_marker.color.r = color[0]
            point_marker.color.g = color[1]
            point_marker.color.b = color[2]
            point_marker.color.a = color[3]

            # Set the ball position
            point_marker.pose.position = Point(x=x_coordinate(i), y=y_coordinate(i), z=z_coordinate(i))
            point_marker.pose.orientation.w = 1.0  # No rotation

            marker_array.markers.append(point_marker)
        
        return marker_array

    def derivatives_MarkerArray(self, num_points=200):
        marker_array = MarkerArray()
        num_points_max = num_points
        num_points = int((1-self.t) * num_points) if self.t < 1 else num_points
        counter = 0
        for i in range(num_points_max-num_points):
            dummy_marker = Marker()
            dummy_marker.action = Marker.DELETE
            dummy_marker.header.frame_id = self.robot.base
            dummy_marker.ns = "derivatives"
            dummy_marker.id = counter
            counter += 1
            marker_array.markers.append(dummy_marker)
        for i in np.linspace(self.t, 1, num_points):
            arrow_marker = Marker()
            arrow_marker.header.frame_id = self.robot.base
            #arrow_marker.header.stamp = self.robot.get_clock().now().to_msg()
            arrow_marker.ns = "derivatives"
            arrow_marker.id = counter
            counter += 1
            arrow_marker.type = Marker.ARROW
            arrow_marker.action = Marker.ADD
            arrow_marker.scale.x = 0.02  # Arrow shaft diameter
            arrow_marker.scale.y = 0.04  # Arrow head diameter
            arrow_marker.scale.z = 0.04  # Arrow head length
            arrow_marker.color.r = 0.0
            arrow_marker.color.g = 1.0
            arrow_marker.color.b = 1.0
            arrow_marker.color.a = 1.0

            arrow_marker.points = [
                Point(x=self.x_coordinate(i), y=self.y_coordinate(i), z=self.z_coordinate(i)),
                Point(x=self.x_coordinate(i) + self.x_derivative(i), y=self.y_coordinate(i) + self.y_derivative(i), z=self.z_coordinate(i) + self.z_derivative(i)),
            ]

            marker_array.markers.append(arrow_marker)
        
        return marker_array
    

class NewController(Node):

    def init_joint_states(self):
        # Get joint states
        self.joint_states_global = {}
        self.joint_state_sub = self.create_subscription(JointState, 'joint_states', self.joint_state_callback, 1)
        
        while not self.joint_states_global:
            #self.get_logger().info('Waiting for joint states...')
            rclpy.spin_once(self)
        self.get_logger().info('Joint states received.')
        
    def init_velocity_controller(self):
        # Publish velocity commands
        self.velocityControllerTopic = "watchdog/velocity_commands" # All movements should be done w.r.t. "base", not "base_link" or "world"
        self.velocityControllerPub = self.create_publisher(Float64MultiArray, self.velocityControllerTopic, 1)
        
        while not self.velocityControllerPub.get_subscription_count():
            #self.get_logger().info('Waiting for velocity controller to connect...')
            rclpy.spin_once(self)
        self.get_logger().info('Velocity controller connected.')

    def init_tf(self):
        self.tfBuffer = Buffer()
        self.tfListener = TransformListener(self.tfBuffer, self)
        can_transform = False
        
        while not can_transform:
            try:
                curr_ts = rclpy.time.Time()
                can_transform = self.tfBuffer.can_transform("base", "wrist_3_link", curr_ts) and self.tfBuffer.can_transform("world", "base", curr_ts)
                if can_transform:
                    tf = self.tfBuffer.lookup_transform("world", "base", curr_ts).transform
                    tf_quat = np.array([tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w])
                    tf_trans = np.array([tf.translation.x, tf.translation.y, tf.translation.z])
                    homog = linalg_utils.quaternion_to_homogeneous_matrix(tf_quat, tf_trans)
                    #sometimes an error occurs in the tf tree, and the transform from world to base_link is identity. In that case, we need to reinitialize the tfBuffer and tfListener until the tf tree is fixed.
                    if np.equal(homog, np.eye(4)).all() or np.linalg.norm(tf_trans) < 0.01: # If the transform is identity or very close to it, we consider it invalid
                        self.tfBuffer = Buffer()
                        self.tfListener = TransformListener(self.tfBuffer, self)
                        can_transform = False   
            except Exception as e:
                # time.sleep(0.1) @ToDo maybe sleep a bit 
                self.get_logger().info(e)
                pass
            finally:
                if can_transform:
                    self.get_logger().info('TF tree received.')
                    break
                else:
                    rclpy.spin_once(self)

    def init_mocap(self):
        self.helmet_pose = None
        self.gauntlet_pose = None
        self.mocap_markers = None
        
        self.helmet_tracked = False
        self.gauntlet_tracked = False
        self._prev_raw_helmet = None
        self._helmet_frozen_frames = 0
        self._prev_raw_gauntlet = None
        self._gauntlet_frozen_frames = 0
        
        self.rigid_body_sub = self.create_subscription(RigidBodies, '/mocap/rigid_bodies', self.mocap_rigid_body_callback, 1)
        self.marker_sub = self.create_subscription(Markers, '/mocap/markers', self.mocap_marker_callback, 1)
        
        self.get_logger().info('Waiting for mocap data...')

    def init_gripper(self):
        # Initialize gripper
        self.robot_ip = "192.168.1.102"
        self.gripper_port = 63352
        self.gripper = GripperController(self.robot_ip, self.gripper_port)
        
        #self.gripper.open()
        self.get_logger().info('Gripper opened.')
        #self.gripper.close()
        self.get_logger().info('Gripper closed, gripper ready to go.')

    def __init__(self, name = "new_controller"):
        super().__init__(name)
        
        # Sanity checks at the start of node (The phrases are very unprofessionally taken from my favorite anime, Serial Experiments Lain)
        self.get_logger().info('present day,')
        
        # Initialize control rate
        self.control_rate = 500 # Hz
        self.ros_rate = self.create_rate(self.control_rate, self.get_clock())
        
        self.base = "base"
        self.eef = "wrist_3_link"
        self.world = "world"        
        
        self.base_to_world_homogeneous = np.array([
            [-0.6919179, 0.7218714, -0.0123010, 1.7356259],
            [-0.7218720, -0.6920071, -0.0052030, 0.1143832],
            [-0.0122683, 0.0052797, 0.9999108, 0.7605711],
            [ 0.0000000, 0.0000000, 0.0000000, 1.0000000]
        ])
        
        self.map_y_up_to_world_homogeneous = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ])
        
        self.num_of_total_joints = ur5e_kinematics.NUM_OF_JOINTS
        
        self.init_joint_states()        
        self.init_velocity_controller()        
        self.init_gripper()
        #self.init_tf()
        self.init_mocap()
        
        self.init_log_buffers()
   
        self.base_to_world_3x3 = self.base_to_world_homogeneous[:3, :3]
        self.base_position_in_world = self.base_to_world_homogeneous[:3, 3]
        
        self.world_to_base_homogeneous = linalg_utils.reverse_homogeneous_matrix(self.base_to_world_homogeneous)
        self.world_to_base_3x3 = self.world_to_base_homogeneous[:3, :3]        
        
        self.base_to_x_towards_board = linalg_utils.rot_z_matrix(np.pi/4)
        self.x_towards_board_to_base = linalg_utils.rot_z_matrix(-np.pi/4)
        
        self.prev_velocities = np.zeros(6)
        
        self.home_pos = np.array([-0.8, -1.73, -2.1,  1.1,  1.52, -np.pi])
        self.gripper_length = 0.17
        
        self.marker_array_publisher = self.create_publisher(MarkerArray, "vis_marker_array", 10)
        self.marker_publisher = self.create_publisher(Marker, "vis_marker", 10)
        
        self.speed = 0.05
        self.max_speed = 0.05
                
        self.movement_stop_threshold = 0.007
        
        self.joint_velocity_additive_modifier = np.zeros(6)
                                                
        # Sanity check at the end of node. If both of these are printed, then the node is probably working properly.
        self.get_logger().info('present time.')  

    def init_log_buffers(self):
        self.joint_velocities_sent = []
        self.joint_velocities_real = []
        self.log_joint_velocities = False
        
        self.eef_velocities_sent = []
        self.log_eef_velocities = False
        
        self.end_effector_poses = []
        self.log_end_effector_poses = False
        
        self.freq_start_time = time.perf_counter()
        self.freqs = []
        self.log_frequencies = False

    def change_control_rate(self, new_rate):
        self.control_rate = new_rate
        self.ros_rate = self.create_rate(self.control_rate, self.get_clock())
        self.get_logger().info(f"Control rate changed to: {self.control_rate} Hz")


    def get_current_coordinate(self):
        current_coordinate = np.zeros(3)        
        try:
            current_coordinate = ur5e_kinematics.get_ee_position(self.joint_states_global["pos"])
        except:
            self.get_logger().info(f"Error in getting current coordinate: {traceback.format_exc()}")
        return current_coordinate

    def get_current_eef_velocity(self):
        current_velocity = np.zeros(6)        
        try:
            current_velocity = self.get_jacobian_matrix() @ self.joint_states_global["vels"]
        except:
            self.get_logger().error(f"Error in getting current eef velocity: {traceback.format_exc()}")
        return current_velocity

    def get_current_orientation(self):
        orientation = ur5e_kinematics.get_ee_orientation(self.joint_states_global["pos"])
        return orientation
       
    def get_joint_pos(self):
        return self.joint_states_global["pos"]
          
    def get_jacobian_matrix(self):
        # get_jacobian is a function that returns the jacobian matrix of the robot at the current joint states, it was calculated using matlab.
        jacobian = ur5e_kinematics.get_jacobian(self.joint_states_global["pos"].tolist())
        return jacobian
                        
    def get_inverse_jacobian(self):
        # get_jacobian is a function that returns the jacobian matrix of the robot at the current joint states, it was calculated using matlab.
        jacobian = ur5e_kinematics.get_jacobian(self.joint_states_global["pos"].tolist())
        invj = np.linalg.pinv(jacobian, rcond=1e-15)
        return invj
        
    def publish_velocity_command(self, vels):
        if type(vels) is not np.ndarray:
            vels = np.array(vels)
         
        vels += self.joint_velocity_additive_modifier
                 
        if self.log_joint_velocities:                              
            self.joint_velocities_sent.append(vels)
            self.joint_velocities_real.append(self.joint_states_global["vels"])
        if self.log_end_effector_poses:
            self.end_effector_poses.append(self.get_current_coordinate())

        vel_msg = Float64MultiArray()
        vel_msg.data = vels
        self.velocityControllerPub.publish(vel_msg)

        
    def joint_state_callback(self, msg):
        # Why does UR5e always send joint states in an order other than 012345? It was 210345 in ROS1 and now this.
        self.joint_states_global["pos"] = np.array([
                                            msg.position[5],
                                            msg.position[0],
                                            msg.position[1],
                                            msg.position[2],
                                            msg.position[3],
                                            msg.position[4]])
        self.joint_states_global["vels"] = np.array([
                                            msg.velocity[5],
                                            msg.velocity[0],
                                            msg.velocity[1],
                                            msg.velocity[2],
                                            msg.velocity[3],
                                            msg.velocity[4]])
        self.joint_states_global["effs"] = np.array([
                                            msg.effort[5],
                                            msg.effort[0],
                                            msg.effort[1],
                                            msg.effort[2],
                                            msg.effort[3],
                                            msg.effort[4]])         

    def mocap_rigid_body_callback(self, msg):        
        helmet_seen = False
        gauntlet_seen = False
        for rigid_body in msg.rigidbodies:
            if rigid_body.streaming_id == 2:
                helmet_seen = True
                rigid_body_matrix = linalg_utils.quaternion_to_homogeneous_matrix(np.array([rigid_body.pose.orientation.x, rigid_body.pose.orientation.y, rigid_body.pose.orientation.z, rigid_body.pose.orientation.w]), np.array([rigid_body.pose.position.x, rigid_body.pose.position.y, rigid_body.pose.position.z]))
                transformed_matrix = self.map_y_up_to_world_homogeneous @ rigid_body_matrix
                transformed_orientation = linalg_utils.rotation_matrix_to_quaternion(transformed_matrix[:3, :3])
                transformed_position = transformed_matrix[:3, 3]

                helmet_pose = np.array([transformed_position[0], transformed_position[1], transformed_position[2], transformed_orientation[0], transformed_orientation[1], transformed_orientation[2], transformed_orientation[3]])
                helmet_raw_pos = (helmet_pose[0], helmet_pose[1], helmet_pose[2])
                if helmet_raw_pos == self._prev_raw_helmet:
                    self._helmet_frozen_frames +=1
                else:
                    self._prev_raw_helmet = helmet_raw_pos
                    self._helmet_frozen_frames = 0
                    self.helmet_pose = helmet_pose
                
            elif rigid_body.streaming_id == 9:
                gauntlet_seen = True
                rigid_body_matrix = linalg_utils.quaternion_to_homogeneous_matrix(np.array([rigid_body.pose.orientation.x, rigid_body.pose.orientation.y, rigid_body.pose.orientation.z, rigid_body.pose.orientation.w]), np.array([rigid_body.pose.position.x, rigid_body.pose.position.y, rigid_body.pose.position.z]))
                transformed_matrix = self.map_y_up_to_world_homogeneous @ rigid_body_matrix
                transformed_orientation = linalg_utils.rotation_matrix_to_quaternion(transformed_matrix[:3, :3])
                transformed_position = transformed_matrix[:3, 3]
                
                gauntlet_pose = np.array([transformed_position[0], transformed_position[1], transformed_position[2], transformed_orientation[0], transformed_orientation[1], transformed_orientation[2], transformed_orientation[3]])
                gauntlet_raw_pos = (gauntlet_pose[0], gauntlet_pose[1], gauntlet_pose[2])
                if gauntlet_raw_pos == self._prev_raw_gauntlet:
                    self._gauntlet_frozen_frames +=1
                else:
                    self._prev_raw_gauntlet = gauntlet_raw_pos
                    self._gauntlet_frozen_frames = 0
                    self.gauntlet_pose = gauntlet_pose
                    
        self.helmet_tracked = helmet_seen and any(helmet_raw_pos) and (self._helmet_frozen_frames < 10)
        self.gauntlet_tracked = gauntlet_seen and any(gauntlet_raw_pos) and (self._gauntlet_frozen_frames < 10)


    def mocap_marker_callback(self, msg):        
        new_markers = {}
        for marker in msg.markers:
            transformed_position = self.map_y_up_to_world_homogeneous @ np.array([marker.translation.x, marker.translation.y, marker.translation.z, 1.0])
            new_markers[marker.marker_index] = transformed_position[:3]  # Store only the x, y, z coordinates

        self.mocap_markers = new_markers
        
    def open_gripper(self, speed=255, force=255, wait_time=0.0):
        if wait_time > 0.0:
            time.sleep(wait_time)
        
        self.gripper.open(speed, force)
        self.get_logger().info("Gripper opened.")
        
    def open_gripper_async(self, speed=255, force=255):
        self.gripper.open_async(speed, force)
        self.get_logger().info("Gripper opening asynchronously.")
        
    def close_gripper(self, speed=255, force=255, wait_time=0.0):
        if wait_time > 0.0:
            time.sleep(wait_time)
            
        self.gripper.close(speed, force)
        self.get_logger().info("Gripper closed.")
        
    def close_gripper_async(self, speed=255, force=255):
        self.gripper.close_async(speed, force)
        self.get_logger().info("Gripper closing asynchronously.")
        
    def move_gripper(self, pos, speed=255, force=255):
        self.gripper.move_gripper(pos, speed, force)
        self.get_logger().info(f"Gripper moved to position: {pos}.")

    def stop_movement(self, verbose=True):
        vel_msg = Float64MultiArray()
        vel_msg.data = np.zeros(6, dtype=float)
        self.velocityControllerPub.publish(vel_msg)
        if verbose:
            self.get_logger().info("Movement stopped.")
       
    def go_to_joint_pos(self, desired_joint_positions, speed=None):
        if speed is None:
            speed = self.speed

        trajectory = desired_joint_positions - self.joint_states_global["pos"]      
        norm = np.linalg.norm(desired_joint_positions - self.joint_states_global["pos"])        
        delta_t = norm/speed
                
        velocity_command = trajectory / delta_t
        self.get_logger().info(f"desired_joint_positions: {desired_joint_positions}")
        self.get_logger().info(f"velocity_command: {velocity_command}")
                
        position_error = np.linalg.norm(desired_joint_positions - self.joint_states_global["pos"])        
        soft_start_stop_filter = control_and_filters.WedgeShapedScaler(min_input=0.0, max_input=position_error, entry_distance=0.2*position_error, exit_distance=0.2*position_error, peak_output=1.0, min_output=0.25)
        
        while position_error > 0.002:
            trajectory = desired_joint_positions - self.joint_states_global["pos"]      
            norm = np.linalg.norm(desired_joint_positions - self.joint_states_global["pos"])        
            delta_t = norm/speed
                    
            velocity_command = trajectory / delta_t
            
            position_error = np.linalg.norm(desired_joint_positions - self.joint_states_global["pos"])
            speed_scale = soft_start_stop_filter.scale(position_error)
            self.publish_velocity_command(velocity_command * speed_scale)
            self.ros_rate.sleep()
            
        self.stop_movement() 
        
        self.get_logger().info(f"Position reached, current position: {self.joint_states_global['pos']}")  
            
    def go_to_home_pos(self, speed=None):
        if speed is None:
            speed = self.speed
            
        self.go_to_joint_pos(self.home_pos, speed=speed)
    
    def rotation_vector(self, desired_orientation):
        current_orientation = self.get_current_orientation()
        desired_orientation_matrix = linalg_utils.quaternion_to_rotation_matrix(desired_orientation) if len(desired_orientation) == 4 else desired_orientation
        current_to_desired = desired_orientation_matrix @ current_orientation.T
        rotvec = linalg_utils.rotation_matrix_to_rotvec(current_to_desired)
        return rotvec
  
    def go_to_pose_in_base(self, desired_coordinate = None, desired_orientation=None, speed=None):                
        if desired_coordinate is None and desired_orientation is None:
            self.get_logger().info("No desired coordinate or orientation provided.")
            return
        
        if speed is None:
            speed = self.speed
        
        if desired_coordinate is not None:
            linvec = desired_coordinate - self.get_current_coordinate()
            dist = np.linalg.norm(linvec)
            est_time = dist / speed if speed > 0 else 5
            desired_lin_speed_in_base = (linvec / np.linalg.norm(linvec)) * speed
        else:
            self.get_logger().info("No desired coordinate, keeping current position.")
            est_time = 5
            desired_lin_speed_in_base = np.zeros(3)
        
        if desired_orientation is not None:
            rotvec = self.rotation_vector(desired_orientation)
            rot_speed = np.linalg.norm(rotvec)/est_time if desired_coordinate is not None else 0.03
            desired_rot_speed_in_base = (rotvec / np.linalg.norm(rotvec)) * rot_speed
            self.get_logger().info(f"Desired Rot Speed: {desired_rot_speed_in_base}")
        else:
            self.get_logger().info("No desired orientation, keeping current orientation.")
            desired_rot_speed_in_base = np.zeros(3)
            
        velocity_desired = np.concatenate((desired_lin_speed_in_base, desired_rot_speed_in_base))    
        
        max_error = 0.001                    
        position_error = 99999
        error_increase_count = 0
        while rclpy.ok() and position_error > max_error:
                            
            pinv_jacobian = self.get_inverse_jacobian()
            velocity_command = pinv_jacobian @ velocity_desired     
                                
            self.publish_velocity_command(velocity_command) 
            
            self.ros_rate.sleep()
            
            current_coordinate = self.get_current_coordinate()
            curr_error = np.linalg.norm(desired_coordinate - current_coordinate)
            if position_error < curr_error:
                error_increase_count += 1
                if error_increase_count > 10:
                    self.get_logger().info("Error increase count exceeded, stopping movement.")
                    break
            position_error = curr_error

        self.stop_movement()
        self.get_logger().info(f"Position reached, current position: {current_coordinate}")

    def raise_eef(self, height=0.1, speed=None):
        if speed is None:
            speed = self.speed
        
        current_coordinate = self.get_current_coordinate()
        desired_coordinate = current_coordinate + np.array([0, 0, height])
        
        self.go_to_pose_in_base(desired_coordinate=desired_coordinate, speed=speed)

    def joint_velocity_towards_point_in_base(self, point_in_base, desired_orientation=None, angular_speed=None, linear_speed=None):
        if linear_speed is None:
            linear_speed = self.speed
        
        current_position = self.get_current_coordinate()
        direction_vector = point_in_base - current_position
        linear_error = np.linalg.norm(direction_vector)
        linear_velocity = np.zeros(3)
        if linear_error > 1e-4:
            linear_velocity = (direction_vector / linear_error) * linear_speed
        
        angular_velocity = np.zeros(3)
        if desired_orientation is not None:
            rotvec = self.rotation_vector(desired_orientation)
            angular_velocity = (rotvec / np.linalg.norm(rotvec)) * angular_speed
        
        combined_velocity = np.concatenate((linear_velocity, angular_velocity))
        
        joint_velocity = self.get_inverse_jacobian() @ combined_velocity
        return joint_velocity, linear_error

    
    def create_cubic_spline_controller(self, start_point, end_point, start_derivative, end_derivative, desired_orientation=None, speed=None):
        if speed is None:
            speed = self.speed
        
        cubic_spline_controller = CubicSplineController(
            robot=self,
            start_point=start_point,
            end_point=end_point,
            start_derivative=start_derivative,
            end_derivative=end_derivative,
            desired_orientation=desired_orientation,
            speed=speed,
            control_rate=self.control_rate
        )
        
        return cubic_spline_controller

    def go_to_pose_in_base_with_cubic_spline(self, desired_coordinate=None, start_derivative=None, end_derivative=None, desired_orientation=None, speed=None, max_error=0.001):
        if speed is None:
            speed = self.speed

        cubic_spline_controller = self.create_cubic_spline_controller(
            start_point=self.get_current_coordinate(),
            end_point=desired_coordinate,
            start_derivative=start_derivative,
            end_derivative=end_derivative,
            desired_orientation=desired_orientation,
            speed=speed
        )
        
        current_error = np.linalg.norm(desired_coordinate - self.get_current_coordinate())           
        while rclpy.ok() and current_error > max_error and cubic_spline_controller.t < 1.0:            
            velocity_command = cubic_spline_controller.get_cubic_velocities()
            
            pinv_jacobian = self.get_inverse_jacobian()
            velocity_command = pinv_jacobian @ velocity_command
            
            self.publish_velocity_command(velocity_command) 
            
            current_error = np.linalg.norm(desired_coordinate - self.get_current_coordinate())
            self.ros_rate.sleep()
            
        self.stop_movement()
        self.get_logger().info(f"Current t: {cubic_spline_controller.t} Current position: {self.get_current_coordinate()} - Desired position: {desired_coordinate}")
        self.get_logger().info(f"Error: {np.linalg.norm(desired_coordinate - self.get_current_coordinate())}")
        
    def go_to_pose_in_base_with_provided_cubic_spline(self, desired_coordinate=None, cubic_spline_controller=None, max_error=0.001):
            if cubic_spline_controller is None:
                self.get_logger().warn("No cubic spline controller provided, use the other version of this function or provide one.")
                return            
            
            current_error = np.linalg.norm(desired_coordinate - self.get_current_coordinate())           
            while rclpy.ok() and current_error > max_error and cubic_spline_controller.t < 1.0:            
                velocity_command = cubic_spline_controller.get_cubic_velocities()
                
                pinv_jacobian = self.get_inverse_jacobian()
                velocity_command = pinv_jacobian @ velocity_command
                
                self.publish_velocity_command(velocity_command) 
                
                current_error = np.linalg.norm(desired_coordinate - self.get_current_coordinate())
                self.ros_rate.sleep()
                
            self.stop_movement()
            self.get_logger().info(f"Current t: {cubic_spline_controller.t} Current position: {self.get_current_coordinate()} - Desired position: {desired_coordinate}")
            self.get_logger().info(f"Error: {np.linalg.norm(desired_coordinate - self.get_current_coordinate())}")
        
        
    def _create_marker(
        self,
        marker_type,
        frame="base",
        ns="marker",
        marker_id=0,
        position=(0.0, 0.0, 0.0),
        orientation=(0.0, 0.0, 0.0, 1.0),
        scale=(0.04, 0.04, 0.04),
        color=(0.0, 1.0, 0.0, 1.0),
        action=Marker.ADD,
    ):
        marker = Marker()
        marker.header.frame_id = str(frame)
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = str(ns)
        marker.id = int(marker_id)
        marker.type = marker_type
        marker.action = action
        marker.scale.x = float(scale[0])
        marker.scale.y = float(scale[1])
        marker.scale.z = float(scale[2])
        marker.color.r = float(color[0])
        marker.color.g = float(color[1])
        marker.color.b = float(color[2])
        marker.color.a = float(color[3])
        marker.pose.position = Point(
            x=float(position[0]),
            y=float(position[1]),
            z=float(position[2]),
        )
        marker.pose.orientation = Quaternion(
            x=float(orientation[0]),
            y=float(orientation[1]),
            z=float(orientation[2]),
            w=float(orientation[3]),
        )
        return marker

    def publish_marker(self, marker=None):
        if not isinstance(marker, Marker):
            self.get_logger().warn("publish_marker expected a visualization_msgs/Marker.")
            return
        self.marker_publisher.publish(marker)

    def publish_marker_array(self, marker_array=None):
        if isinstance(marker_array, (list, tuple)):
            msg = MarkerArray()
            msg.markers = list(marker_array)
            marker_array = msg
        elif not isinstance(marker_array, MarkerArray):
            self.get_logger().warn("publish_marker_array expected a MarkerArray or list/tuple of Markers.")
            return
        self.marker_array_publisher.publish(marker_array)

    def get_arrow_marker(
        self,
        start_pos=(0.0, 0.0, 0.0),
        end_pos=(0.0, 0.0, 0.0),
        frame="base",
        id=0,
        color=(0.0, 0.0, 1.0, 1.0),
        shaft_diameter=0.02,
        head_diameter=0.04,
        head_length=0.04,
        ns="arrow",
    ):
        arrow_marker = self._create_marker(
            marker_type=Marker.ARROW,
            frame=frame,
            ns=ns,
            marker_id=id,
            scale=(shaft_diameter, head_diameter, head_length),
            color=color,
        )
        arrow_marker.points = [
            Point(x=float(start_pos[0]), y=float(start_pos[1]), z=float(start_pos[2])),
            Point(x=float(end_pos[0]), y=float(end_pos[1]), z=float(end_pos[2])),
        ]
        return arrow_marker

    def publish_arrow(
        self,
        start_pos=(0.0, 0.0, 0.0),
        end_pos=(0.0, 0.0, 0.0),
        frame="base",
        id=0,
        color=(0.0, 0.0, 1.0, 1.0),
        shaft_diameter=0.02,
        head_diameter=0.04,
        head_length=0.04,
        ns="arrow",
    ):
        self.publish_marker(
            self.get_arrow_marker(
                start_pos=start_pos,
                end_pos=end_pos,
                frame=frame,
                id=id,
                color=color,
                shaft_diameter=shaft_diameter,
                head_diameter=head_diameter,
                head_length=head_length,
                ns=ns,
            )
        )

    def get_ball_marker(
        self,
        position=(0.0, 0.0, 0.0),
        radius=0.02,
        marker_id=0,
        frame="base",
        color=(0.0, 1.0, 0.0, 1.0),
        ns="ball",
    ):
        diameter = radius * 2.0
        return self._create_marker(
            marker_type=Marker.SPHERE,
            frame=frame,
            ns=ns,
            marker_id=marker_id,
            position=position,
            scale=(diameter, diameter, diameter),
            color=color,
        )

    def publish_ball(
        self,
        position=(0.0, 0.0, 0.0),
        radius=0.02,
        marker_id=0,
        frame="base",
        color=(0.0, 1.0, 0.0, 1.0),
        ns="ball",
    ):
        self.publish_marker(
            self.get_ball_marker(
                position=position,
                radius=radius,
                marker_id=marker_id,
                frame=frame,
                color=color,
                ns=ns,
            )
        )

    def get_box_marker(
        self,
        position=(0.0, 0.0, 0.0),
        orientation=(0.0, 0.0, 0.0, 1.0),
        dimensions=(1.0, 1.0, 1.0),
        frame="base",
        color=(0.0, 1.0, 0.0, 1.0),
        id=0,
        ns="cube",
    ):
        return self._create_marker(
            marker_type=Marker.CUBE,
            frame=frame,
            ns=ns,
            marker_id=id,
            position=position,
            orientation=orientation,
            scale=dimensions,
            color=color,
        )

    def publish_box(
        self,
        position=(0.0, 0.0, 0.0),
        orientation=(0.0, 0.0, 0.0, 1.0),
        dimensions=(1.0, 1.0, 1.0),
        frame="base",
        color=(0.0, 1.0, 0.0, 1.0),
        id=0,
        ns="cube",
    ):
        self.publish_marker(
            self.get_box_marker(
                position=position,
                orientation=orientation,
                dimensions=dimensions,
                frame=frame,
                color=color,
                id=id,
                ns=ns,
            )
        )

    def get_text_marker(
        self,
        text="forgot to write smthng",
        position=(0.0, 0.0, 0.0),
        orientation=(0.0, 0.0, 0.0, 1.0),
        dimensions=(1.0, 1.0, 1.0),
        frame="base",
        color=(1.0, 1.0, 1.0, 1.0),
        id=0,
        ns="text",
    ):
        scale = (0.0, 0.0, float(dimensions)) if np.ndim(dimensions) == 0 else dimensions
        text_marker = self._create_marker(
            marker_type=Marker.TEXT_VIEW_FACING,
            frame=frame,
            ns=ns,
            marker_id=id,
            position=position,
            orientation=orientation,
            scale=scale,
            color=color,
        )
        text_marker.text = str(text)
        return text_marker

    def publish_text(
        self,
        text="forgot to write smthng",
        position=(0.0, 0.0, 0.0),
        orientation=(0.0, 0.0, 0.0, 1.0),
        dimensions=(1.0, 1.0, 1.0),
        frame="base",
        color=(1.0, 1.0, 1.0, 1.0),
        id=0,
        ns="text",
    ):
        self.publish_marker(
            self.get_text_marker(
                text=text,
                position=position,
                orientation=orientation,
                dimensions=dimensions,
                frame=frame,
                color=color,
                id=id,
                ns=ns,
            )
        )

    def get_marker_array_from_points(
        self,
        points=(),
        marker_type=Marker.SPHERE,
        radius=0.01,
        frame="base",
        color=(1.0, 0.0, 0.0, 1.0),
        ns="points",
        id_offset=0,
    ):
        diameter = radius * 2.0
        scale = (diameter, diameter, diameter)
        marker_array = MarkerArray()
        marker_array.markers = [
            self._create_marker(
                marker_type=marker_type,
                frame=frame,
                ns=ns,
                marker_id=id_offset + i,
                position=point,
                scale=scale,
                color=color,
            )
            for i, point in enumerate(points)
        ]
        return marker_array

    def publish_marker_array_from_points(
        self,
        points=(),
        marker_type=Marker.SPHERE,
        radius=0.01,
        frame="base",
        color=(1.0, 0.0, 0.0, 1.0),
        ns="points",
        id_offset=0,
    ):
        self.publish_marker_array(
            self.get_marker_array_from_points(
                points=points,
                marker_type=marker_type,
                radius=radius,
                frame=frame,
                color=color,
                ns=ns,
                id_offset=id_offset,
            )
        )
        
    def prepare_log_plots(self):
        self.figure_index = 0

        if hasattr(self, 'freqs') and len(self.freqs) > 0:    
            self.freqs = np.array(self.freqs[10:])
            plt.figure(self.figure_index)
            self.figure_index += 1
            plt.plot(self.freqs)
            plt.title("Loop Frequency Over Time")
            plt.xlabel("Time Step")
            plt.ylabel("Frequency (Hz)")    
            # Add statistics text to the plot
            average_freq = np.mean(self.freqs)
            standard_deviation_freq = np.std(self.freqs)
            outliers_freq = self.freqs[np.abs(self.freqs - average_freq) > 2 * standard_deviation_freq]    
            stats_text = (
                f"Amount of frequency measurements: {len(self.freqs)}\n"
                f"Average loop frequency: {average_freq:.2f} Hz\n"
                f"Standard deviation: {standard_deviation_freq:.2f} Hz\n"
                f"Amount of outliers: {len(outliers_freq)}\n"
                f"Percentage of outliers: {len(outliers_freq) / len(self.freqs) * 100:.2f}%\n"
                f"Max frequency: {np.max(self.freqs):.2f} Hz\n"
                f"Min frequency: {np.min(self.freqs):.2f} Hz"
            )    
            plt.text(0.98, 0.97, stats_text, transform=plt.gca().transAxes,
                    fontsize=10, verticalalignment='top', horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            #plt.show(block=False)
            
        if hasattr(self, 'end_effector_poses') and len(self.end_effector_poses) > 0:
            self.end_effector_poses = np.array(self.end_effector_poses)
            positions = self.end_effector_poses
            #positions = np.array([pose[0] for pose in self.end_effector_poses])
            #orientations = np.array([pose[1] for pose in self.end_effector_poses])
            
            plt.figure(self.figure_index)
            self.figure_index += 1
            plt.plot(positions[:, 0], label="X")        
            plt.plot(positions[:, 1], label="Y")
            plt.plot(positions[:, 2], label="Z")
            plt.title("End Effector Position Over Time")
            plt.xlabel("Time Step")
            plt.ylabel("Position (m)")
            plt.legend()
            stats_text = (
                f"Amount of position measurements: {len(positions)}\n"
                f"Max X position: {np.max(positions[:, 0]):.4f} m\n"
                f"Min X position: {np.min(positions[:, 0]):.4f} m\n"
                f"Max Y position: {np.max(positions[:, 1]):.4f} m\n"
                f"Min Y position: {np.min(positions[:, 1]):.4f} m\n"
                f"Max Z position: {np.max(positions[:, 2]):.4f} m\n"
                f"Min Z position: {np.min(positions[:, 2]):.4f} m"
            )
            plt.text(0.02, 0.02, stats_text, transform=plt.gca().transAxes,
                    fontsize=10, verticalalignment='bottom', horizontalalignment='left',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            #plt.show(block=False)

        if hasattr(self, 'joint_velocities_sent') and len(self.joint_velocities_sent) > 0:        
            self.joint_velocities_sent = np.array(self.joint_velocities_sent)
            self.joint_velocities_real = np.array(self.joint_velocities_real)
            for i in range(self.joint_velocities_sent.shape[1]):
                plt.figure(self.figure_index)
                self.figure_index += 1
                plt.subplot(2, 1, 1)
                plt.plot(self.joint_velocities_sent[:, i], label=f"Sent Joint {i+1}")
                plt.title("Sent Joint Velocities Over Time")
                plt.xlabel("Time Step")
                plt.ylabel("Velocity (rad/s)")
                plt.legend()
                plt.subplot(2, 1, 2)
                plt.plot(self.joint_velocities_real[:, i], label=f"Real Joint {i+1}", color='orange')
                plt.title("Real Joint Velocities Over Time")
                plt.xlabel("Time Step")
                plt.ylabel("Velocity (rad/s)")
                plt.legend()
                plt.tight_layout()
                #plt.show(block=False)

        if hasattr(self, 'eef_velocities_sent') and len(self.eef_velocities_sent) > 0:        
            self.eef_velocities_sent = np.array(self.eef_velocities_sent)
            plt.figure(self.figure_index)
            self.figure_index += 1
            eef_velocity_magnitudes = np.linalg.norm(self.eef_velocities_sent, axis=1)
            plt.plot(eef_velocity_magnitudes, label="EEF Velocity Magnitude")
            plt.title("End Effector Velocity Magnitude Over Time")
            plt.xlabel("Time Step")
            plt.ylabel("Velocity (m/s or rad/s)")
            plt.legend()
            #plt.show(block=False)

    def show_log_plots(self):
        self.prepare_log_plots()
        
        if self.figure_index > 0:
            plt.show()
        
    
    def scale_speeds(self, scale=1.0):
        self.speed = self.max_speed * scale
        self.speed_scale = scale
        
    def start_controller(self, speed=0.3, go_home=True):
        self.speed = speed
        self.max_speed = speed
        self.speed_scale = 1.0
        
        self.get_logger().info(f"Controller started with speed: {self.speed}")
        
        if go_home:
            self.get_logger().info("Going to home position...")
            self.go_to_home_pos(speed=self.speed)
            self.get_logger().info("Home position reached.")
    
    
    def shutdown_controller(self):
        self.get_logger().info(f"Stopping {self.get_name()} controller...")
        self.get_logger().info(f"Final position: {self.get_current_coordinate()}")
        
        self.stop_movement()
        self.show_log_plots()
        self.get_logger().info('Shutting down node...')
        self.destroy_node()


def spin_thread(node, executor=None):
    
    try:
        rclpy.spin(node, executor=executor)
    except Exception as e:
        print("Error in spin_thread: ", traceback.format_exc())


def main(args=None):

    try:
        rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)    
        new_controller = NewController()
        
        controller_spin_thread = threading.Thread(target=spin_thread, args=(new_controller,))
        controller_spin_thread.start()
        
        new_controller.start_controller(speed=0.3)
        
        speed_input = float(input("Enter speed for cubic spline movement (e.g., 0.05): "))
        
        new_controller.go_to_pose_in_base_with_cubic_spline(
            desired_coordinate = np.array([0.713, -0.155, 0.24]),
            start_derivative = np.array([1.0, -1.0, 1.0]),
            end_derivative = np.array([0.0, 0.0, -1.0]),
            desired_orientation = np.array([0.92388, 0.38268, 0.0, 0.0]),
            speed=speed_input
        )

        new_controller.stop_movement()
    except KeyboardInterrupt:
        new_controller.stop_movement()
        print("KeyboardInterrupt received, shutting down...")
    except Exception as e:    
        print("Error in main: ", traceback.format_exc())   
        pass
    
    new_controller.shutdown_controller()
    
    rclpy.try_shutdown()
    controller_spin_thread.join()
    
    print("\n take care of yourself \n")