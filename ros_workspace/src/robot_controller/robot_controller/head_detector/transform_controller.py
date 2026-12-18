import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup, MutuallyExclusiveCallbackGroup

from tf2_ros import TransformBroadcaster, Buffer, TransformListener
from geometry_msgs.msg import TransformStamped

from scipy.spatial.transform import Rotation as R    
import numpy as np

import sys
import tty
import termios
import threading

import utilities.linear_algebra as linalg_utils

class TransformController(Node):
    def __init__(self):
        super().__init__('transform_controller')
        
        self.declare_parameter("controlled_frame", "mock_hand")
        self.declare_parameter("parent_of_controlled_frame", "world")
        self.declare_parameter("start_position", [1.1, 0.0, 1.0])
        self.declare_parameter("start_orientation_quat", [-0.26430327, 0.27674969, 0.65393444, 0.65262787])
        
        self.broadcaster = TransformBroadcaster(self)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        self.controlled_frame = self.get_parameter("controlled_frame").value
        self.parent_of_controlled_frame = self.get_parameter("parent_of_controlled_frame").value
        self.world_frame = 'world'
        
        self.parent_to_world_transform = None
        while self.parent_to_world_transform is None:
            try:
                self.parent_to_world_transform = self.tf_buffer.lookup_transform(self.world_frame, self.parent_of_controlled_frame, rclpy.time.Time())
            except Exception as e:
                self.get_logger().info(f"Waiting for transform from {self.parent_of_controlled_frame} to {self.world_frame}. Error: {e}")
                rclpy.spin_once(self, timeout_sec=1.0)
        
        self.parent_to_world_matrix = linalg_utils.transform_to_matrix(self.parent_to_world_transform)
        
        
        self.position = self.get_parameter("start_position").value # x, y, z
        self.relative_orientation_quat = self.get_parameter("start_orientation_quat").value # xyzw format
        self.change_wrt_world = [0.0, 0.0, 0.0]
        
        self.stdin_fd = sys.stdin.fileno()
        self.translation_step = 0.00001  #0.0001
        self.translation_delta = 0.00001 #0.0001
        self.rotation_step = 0.0001
            
        self.publish_timer = self.create_timer(0.1, self.publish_tf)

    def publish_tf(self):
        current_orientation = R.from_quat(self.relative_orientation_quat).as_matrix()
        current_orientation = self.parent_to_world_matrix[:3, :3] @ current_orientation
        current_orientation = R.from_euler('XYZ', self.change_wrt_world).as_matrix() @ current_orientation
        current_orientation = self.parent_to_world_matrix[:3, :3].T @ current_orientation
        
        orientation_quat = R.from_matrix(current_orientation).as_quat()  # Convert to xyzw format
        
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = self.parent_of_controlled_frame
        t.child_frame_id = self.controlled_frame
        t.transform.translation.x = self.position[0]
        t.transform.translation.y = self.position[1]
        t.transform.translation.z = self.position[2]
        t.transform.rotation.x = orientation_quat[0]
        t.transform.rotation.y = orientation_quat[1]
        t.transform.rotation.z = orientation_quat[2]
        t.transform.rotation.w = orientation_quat[3]
        self.broadcaster.sendTransform(t)
        
        #print(f'position={self.position}, orientation_quat={orientation_quat}', end='\r')  # Print on the same line
        
def read_input(self):
    while rclpy.ok():
        if sys.stdin.isatty():
            
            old_settings = termios.tcgetattr(self.stdin_fd)
            try:
                tty.setraw(self.stdin_fd)
                ch = sys.stdin.read(1)
                termios.tcsetattr(self.stdin_fd, termios.TCSADRAIN, old_settings)                
                
                if ch == 'w':
                    self.position[0] += self.translation_step
                elif ch == 's':
                    self.position[0] -= self.translation_step
                elif ch == 'a':
                    self.position[1] += self.translation_step
                elif ch == 'd':
                    self.position[1] -= self.translation_step
                elif ch == 'q':
                    self.position[2] -= self.translation_step
                elif ch == 'e':
                    self.position[2] += self.translation_step
                elif ch == 'r':
                    self.change_wrt_world[0] += self.rotation_step
                elif ch == 'f':
                    self.change_wrt_world[0] -= self.rotation_step
                elif ch == 't':
                    self.change_wrt_world[1] += self.rotation_step
                elif ch == 'g':
                    self.change_wrt_world[1] -= self.rotation_step
                elif ch == 'y':
                    self.change_wrt_world[2] += self.rotation_step
                elif ch == 'h':
                    self.change_wrt_world[2] -= self.rotation_step
                elif ch == 'u':
                    self.translation_step += self.translation_delta
                elif ch == 'j':
                    self.translation_step = max(self.translation_delta, self.translation_step - self.translation_delta)
                elif ch == 'ı':
                    self.rotation_step += 0.0001
                elif ch == 'k':
                    self.rotation_step = max(0.0001, self.rotation_step - 0.0001)        
                    
                elif ch == 'x':
                    rclpy.shutdown()        
            except:
                termios.tcsetattr(self.stdin_fd, termios.TCSADRAIN, old_settings)    
    
    
def main(args=None):
    rclpy.init(args=args)
    node = TransformController()
    
    input_thread = threading.Thread(target=read_input, args=(node,))
    input_thread.daemon = True
    input_thread.start()
    
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()