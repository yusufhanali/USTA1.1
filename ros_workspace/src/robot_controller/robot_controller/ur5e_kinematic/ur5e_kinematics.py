# DH parameter for UR5e obtained from: https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/

import numpy as np
from math import sin, cos
from math import atan

NUM_OF_JOINTS = 6

JOINT_LIMITS = np.array([
            [-2*np.pi, 2*np.pi],  # Joint 1 limits
            [-3.6, 0.15],  # Joint 2 limits
            [-2.6, 2.5],  # Joint 3 limits
            [-2*np.pi, 2*np.pi], # Joint 4 limits
            [-140*np.pi/180, 140*np.pi/180],  # Joint 5 limits
            [-2*np.pi + 0.05, 2*np.pi - 0.05]   # Joint 6 limits
        ])

JOINT_VELOCITY_LIMITS = np.array([
            3,  # Joint 1 velocity limits
            2,  # Joint 2 velocity limits
            2,  # Joint 3 velocity limits
            3,  # Joint 4 velocity limits
            3,  # Joint 5 velocity limits
            3   # Joint 6 velocity limits
        ])

# Standard UR5e DH parameters: [d, a, alpha]
DH_PARAMS = [
    [0.1625,  0.0,     np.pi/2],   # Joint 1: Base -> Shoulder
    [0.0,    -0.425,   0.0],       # Joint 2: Shoulder -> Elbow (Upper Arm)
    [0.0,    -0.3922,  0.0],       # Joint 3: Elbow -> Wrist 1 (Forearm)
    [0.1333,  0.0,     np.pi/2],   # Joint 4: Wrist 1 -> Wrist 2
    [0.0997,  0.0,    -np.pi/2],   # Joint 5: Wrist 2 -> Wrist 3
    [0.0996,  0.0,     0.0]        # Joint 6: Wrist 3 -> Flange
]


def wrist1_to_base_transformation(joint_pos):
    theta1 = joint_pos[0]
    theta2 = joint_pos[1]
    theta3 = joint_pos[2]
    theta4 = joint_pos[3]
    theta5 = joint_pos[4]
    th23 = theta2 + theta3
    th234 = theta2 + theta3 + theta4
    _c0 = cos(th234)
    _c1 = cos(theta1)
    _c2 = sin(th234)
    _c3 = _c1 * _c2
    _c4 = sin(theta1)
    _c5 = 0.3922 * cos(th23)
    _c6 = 0.425 * cos(theta2)
    _c7 = _c2 * _c4
    b_t_w1 = np.zeros((4, 4))
    b_t_w1[0, 0] = _c0 * _c1
    b_t_w1[0, 1] = -_c3
    b_t_w1[0, 2] = _c4
    b_t_w1[0, 3] = -_c1 * _c5 - _c1 * _c6 + 0.0997 * _c3 + 0.1333 * _c4
    b_t_w1[1, 0] = _c0 * _c4
    b_t_w1[1, 1] = -_c7
    b_t_w1[1, 2] = -_c1
    b_t_w1[1, 3] = -0.1333 * _c1 - _c4 * _c5 - _c4 * _c6 + 0.0997 * _c7
    b_t_w1[2, 0] = _c2
    b_t_w1[2, 1] = _c0
    b_t_w1[2, 2] = 0
    b_t_w1[2, 3] = -0.0997 * _c0 - 0.3922 * sin(th23) - 0.425 * sin(theta2) + 0.1625
    b_t_w1[3, 0] = 0
    b_t_w1[3, 1] = 0
    b_t_w1[3, 2] = 0
    b_t_w1[3, 3] = 1
    return b_t_w1


def wrist1_to_base_rotation(joint_pos):
    theta1 = joint_pos[0]
    theta2 = joint_pos[1]
    theta3 = joint_pos[2]
    theta4 = joint_pos[3]
    theta5 = joint_pos[4]
    th234 = theta2 + theta3 + theta4
    _c0 = cos(th234)
    _c1 = cos(theta1)
    _c2 = sin(th234)
    _c3 = sin(theta1)
    b_t_w1 = np.zeros((3, 3))
    b_t_w1[0, 0] = _c0 * _c1
    b_t_w1[0, 1] = -_c1 * _c2
    b_t_w1[0, 2] = _c3
    b_t_w1[1, 0] = _c0 * _c3
    b_t_w1[1, 1] = -_c2 * _c3
    b_t_w1[1, 2] = -_c1
    b_t_w1[2, 0] = _c2
    b_t_w1[2, 1] = _c0
    b_t_w1[2, 2] = 0
    return b_t_w1


def base_to_wrist1_transformation(joint_pos):
    theta1 = joint_pos[0]
    theta2 = joint_pos[1]
    theta3 = joint_pos[2]
    theta4 = joint_pos[3]
    theta5 = joint_pos[4]
    th23 = theta2 + theta3
    th234 = theta2 + theta3 + theta4
    _c0 = cos(th234)
    _c1 = cos(theta1)
    _c2 = sin(theta1)
    _c3 = sin(th234)
    _c4 = sin(th23)
    _c5 = 0.3922 * _c3
    _c6 = sin(theta2)
    _c7 = 0.425 * _c3
    _c8 = cos(th23)
    _c9 = 0.3922 * _c0
    _c10 = cos(theta2)
    _c11 = 0.425 * _c0
    w1_t_b = np.zeros((4, 4))
    w1_t_b[0, 0] = _c0 * _c1
    w1_t_b[0, 1] = _c0 * _c2
    w1_t_b[0, 2] = _c3
    w1_t_b[0, 3] = _c10 * _c11 - 0.1625 * _c3 + _c4 * _c5 + _c6 * _c7 + _c8 * _c9
    w1_t_b[1, 0] = -_c1 * _c3
    w1_t_b[1, 1] = -_c2 * _c3
    w1_t_b[1, 2] = _c0
    w1_t_b[1, 3] = -0.1625 * _c0 - _c10 * _c7 + _c11 * _c6 + _c4 * _c9 - _c5 * _c8
    w1_t_b[2, 0] = _c2
    w1_t_b[2, 1] = -_c1
    w1_t_b[2, 2] = 0
    w1_t_b[2, 3] = -0.1333
    w1_t_b[3, 0] = 0
    w1_t_b[3, 1] = 0
    w1_t_b[3, 2] = 0
    w1_t_b[3, 3] = 1
    return w1_t_b


def base_to_wrist2_transformation(joint_pos):
    theta1 = joint_pos[0]
    theta2 = joint_pos[1]
    theta3 = joint_pos[2]
    theta4 = joint_pos[3]
    theta5 = joint_pos[4]
    th23 = theta2 + theta3
    th234 = theta2 + theta3 + theta4
    _c0 = sin(theta1)
    _c1 = sin(theta5)
    _c2 = _c0 * _c1
    _c3 = cos(th234)
    _c4 = cos(theta1)
    _c5 = cos(theta5)
    _c6 = _c4 * _c5
    _c7 = _c1 * _c4
    _c8 = _c0 * _c5
    _c9 = sin(th234)
    _c10 = _c5 * _c9
    _c11 = 0.3922 * sin(th23)
    _c12 = 0.425 * sin(theta2)
    _c13 = 0.3922 * cos(th23)
    _c14 = _c3 * _c5
    _c15 = 0.425 * cos(theta2)
    _c16 = _c1 * _c9
    _c17 = _c1 * _c3
    w2_t_b = np.zeros((4, 4))
    w2_t_b[0, 0] = _c2 + _c3 * _c6
    w2_t_b[0, 1] = _c3 * _c8 - _c7
    w2_t_b[0, 2] = _c10
    w2_t_b[0, 3] = -0.1333 * _c1 + _c10 * _c11 + _c10 * _c12 - 0.1625 * _c10 + _c13 * _c14 + _c14 * _c15
    w2_t_b[1, 0] = -_c3 * _c7 + _c8
    w2_t_b[1, 1] = -_c2 * _c3 - _c6
    w2_t_b[1, 2] = -_c16
    w2_t_b[1, 3] = -_c11 * _c16 - _c12 * _c16 - _c13 * _c17 - _c15 * _c17 + 0.1625 * _c16 - 0.1333 * _c5
    w2_t_b[2, 0] = _c4 * _c9
    w2_t_b[2, 1] = _c0 * _c9
    w2_t_b[2, 2] = -_c3
    w2_t_b[2, 3] = -_c11 * _c3 - _c12 * _c3 + _c13 * _c9 + _c15 * _c9 + 0.1625 * _c3
    w2_t_b[3, 0] = 0
    w2_t_b[3, 1] = 0
    w2_t_b[3, 2] = 0
    w2_t_b[3, 3] = 1
    return w2_t_b


def base_to_shoulder_transformation(joint_pos):
    theta_1 = joint_pos[0]
    _c0 = cos(theta_1)
    _c1 = sin(theta_1)
    b_t_s = np.zeros((4, 4))
    b_t_s[0, 0] = _c0
    b_t_s[0, 1] = _c1
    b_t_s[0, 2] = 0
    b_t_s[0, 3] = 0
    b_t_s[1, 0] = -_c1
    b_t_s[1, 1] = _c0
    b_t_s[1, 2] = 0
    b_t_s[1, 3] = 0
    b_t_s[2, 0] = 0
    b_t_s[2, 1] = 0
    b_t_s[2, 2] = 1
    b_t_s[2, 3] = -0.1625
    b_t_s[3, 0] = 0
    b_t_s[3, 1] = 0
    b_t_s[3, 2] = 0
    b_t_s[3, 3] = 1
    return b_t_s


def get_jacobian(joint_pos):
    theta1 = joint_pos[0]
    theta2 = joint_pos[1]
    theta3 = joint_pos[2]
    theta4 = joint_pos[3]
    theta5 = joint_pos[4]
    th23 = theta2 + theta3
    th234 = theta2 + theta3 + theta4
    _c0 = cos(theta1)
    _c1 = sin(theta1)
    _c2 = sin(th234)
    _c3 = 0.0997 * _c2
    _c4 = 0.3922 * cos(th23)
    _c5 = 0.425 * cos(theta2)
    _c6 = cos(theta5)
    _c7 = _c0 * _c6
    _c8 = sin(theta5)
    _c9 = _c1 * _c8
    _c10 = cos(th234)
    _c11 = 0.2793 * _c10
    _c12 = _c2 * _c8
    _c13 = 0.0997 * _c10 + 0.2793 * _c12
    _c14 = _c13 + 0.3922 * sin(th23)
    _c15 = _c14 + 0.425 * sin(theta2)
    _c16 = _c1 * _c6
    _c17 = _c0 * _c8
    _c18 = -_c11 * _c8 + _c3
    _c19 = _c18 - _c4
    _c20 = -_c0
    J = np.zeros((6, 6))
    J[0, 0] = 0.1333 * _c0 - _c1 * _c3 + _c1 * _c4 + _c1 * _c5 + _c11 * _c9 + 0.2793 * _c7
    J[0, 1] = _c0 * _c15
    J[0, 2] = _c0 * _c14
    J[0, 3] = _c0 * _c13
    J[0, 4] = -0.2793 * _c10 * _c7 - 0.2793 * _c9
    J[0, 5] = 0
    J[1, 0] = _c0 * _c3 - _c0 * _c4 - _c0 * _c5 + 0.1333 * _c1 - _c11 * _c17 + 0.2793 * _c16
    J[1, 1] = _c1 * _c15
    J[1, 2] = _c1 * _c14
    J[1, 3] = _c1 * _c13
    J[1, 4] = -0.2793 * _c10 * _c16 + 0.2793 * _c17
    J[1, 5] = 0
    J[2, 0] = 0
    J[2, 1] = _c19 - _c5
    J[2, 2] = _c19
    J[2, 3] = _c18
    J[2, 4] = -0.2793 * _c2 * _c6
    J[2, 5] = 0
    J[3, 0] = 0
    J[3, 1] = _c1
    J[3, 2] = _c1
    J[3, 3] = _c1
    J[3, 4] = _c0 * _c2
    J[3, 5] = -_c10 * _c17 + _c16
    J[4, 0] = 0
    J[4, 1] = _c20
    J[4, 2] = _c20
    J[4, 3] = _c20
    J[4, 4] = _c1 * _c2
    J[4, 5] = -_c10 * _c9 - _c7
    J[5, 0] = 1
    J[5, 1] = 0
    J[5, 2] = 0
    J[5, 3] = 0
    J[5, 4] = -_c10
    J[5, 5] = -_c12
    return J


def get_ee_position(joint_pos):
    theta1 = joint_pos[0]
    theta2 = joint_pos[1]
    theta3 = joint_pos[2]
    theta4 = joint_pos[3]
    theta5 = joint_pos[4]
    th23 = theta2 + theta3
    th234 = theta2 + theta3 + theta4
    _c0 = sin(theta1)
    _c1 = cos(theta1)
    _c2 = sin(th234)
    _c3 = 0.0997 * _c2
    _c4 = 0.2793 * cos(theta5)
    _c5 = 0.3922 * cos(th23)
    _c6 = 0.425 * cos(theta2)
    _c7 = cos(th234)
    _c8 = 0.2793 * sin(theta5)
    _c9 = _c7 * _c8
    crd = np.zeros(3)
    crd[0] = _c0 * _c4 + 0.1333 * _c0 + _c1 * _c3 - _c1 * _c5 - _c1 * _c6 - _c1 * _c9
    crd[1] = _c0 * _c3 - _c0 * _c5 - _c0 * _c6 - _c0 * _c9 - _c1 * _c4 - 0.1333 * _c1
    crd[2] = -_c2 * _c8 - 0.0997 * _c7 - 0.3922 * sin(th23) - 0.425 * sin(theta2) + 0.1625
    return crd


def get_ee_orientation(joint_pos):
    theta1 = joint_pos[0]
    theta2 = joint_pos[1]
    theta3 = joint_pos[2]
    theta4 = joint_pos[3]
    theta5 = joint_pos[4]
    theta6 = joint_pos[5]
    th23 = theta2 + theta3
    th234 = theta2 + theta3 + theta4
    _c0 = cos(theta6)
    _c1 = sin(theta1)
    _c2 = sin(theta5)
    _c3 = _c1 * _c2
    _c4 = cos(theta1)
    _c5 = cos(theta5)
    _c6 = _c4 * _c5
    _c7 = cos(th234)
    _c8 = _c0 * _c7
    _c9 = sin(th23) ** 2
    _c10 = sin(theta6)
    _c11 = sin(th234)
    _c12 = _c11 * _c4
    _c13 = _c10 * _c12
    _c14 = cos(th23) ** 2
    _c15 = _c10 * _c7
    _c16 = _c0 * _c12
    _c17 = _c1 * _c5
    _c18 = _c2 * _c4
    _c19 = _c1 * _c11
    _c20 = _c10 * _c19
    _c21 = _c0 * _c19
    _c22 = _c11 * _c5
    orientation = np.zeros((3, 3))
    orientation[0, 0] = _c0 * _c3 - _c13 * _c14 - _c13 * _c9 + _c6 * _c8
    orientation[0, 1] = -_c10 * _c3 - _c14 * _c16 - _c15 * _c6 - _c16 * _c9
    orientation[0, 2] = _c17 - _c18 * _c7
    orientation[1, 0] = -_c0 * _c18 - _c14 * _c20 + _c17 * _c8 - _c20 * _c9
    orientation[1, 1] = _c10 * _c18 - _c14 * _c21 - _c15 * _c17 - _c21 * _c9
    orientation[1, 2] = -_c3 * _c7 - _c6
    orientation[2, 0] = _c0 * _c22 + _c15
    orientation[2, 1] = -_c10 * _c22 + _c8
    orientation[2, 2] = -_c11 * _c2
    return orientation


def get_ee_transformation(joint_pos):
    theta1 = joint_pos[0]
    theta2 = joint_pos[1]
    theta3 = joint_pos[2]
    theta4 = joint_pos[3]
    theta5 = joint_pos[4]
    theta6 = joint_pos[5]
    th23 = theta2 + theta3
    th234 = theta2 + theta3 + theta4
    _c0 = cos(theta6)
    _c1 = sin(theta1)
    _c2 = sin(theta5)
    _c3 = _c1 * _c2
    _c4 = cos(theta1)
    _c5 = cos(theta5)
    _c6 = _c4 * _c5
    _c7 = cos(th234)
    _c8 = _c0 * _c7
    _c9 = sin(th23)
    _c10 = _c9 ** 2
    _c11 = sin(theta6)
    _c12 = sin(th234)
    _c13 = _c12 * _c4
    _c14 = _c11 * _c13
    _c15 = cos(th23)
    _c16 = _c15 ** 2
    _c17 = _c11 * _c7
    _c18 = _c0 * _c13
    _c19 = _c1 * _c5
    _c20 = _c2 * _c4
    _c21 = _c20 * _c7
    _c22 = 0.0997 * _c12
    _c23 = 0.3922 * _c15
    _c24 = 0.425 * cos(theta2)
    _c25 = _c1 * _c12
    _c26 = _c11 * _c25
    _c27 = _c0 * _c25
    _c28 = _c3 * _c7
    _c29 = _c12 * _c5
    _c30 = _c12 * _c2
    eef_to_base = np.zeros((4, 4))
    eef_to_base[0, 0] = _c0 * _c3 - _c10 * _c14 - _c14 * _c16 + _c6 * _c8
    eef_to_base[0, 1] = -_c10 * _c18 - _c11 * _c3 - _c16 * _c18 - _c17 * _c6
    eef_to_base[0, 2] = _c19 - _c21
    eef_to_base[0, 3] = 0.1333 * _c1 + 0.2793 * _c19 - 0.2793 * _c21 + _c22 * _c4 - _c23 * _c4 - _c24 * _c4
    eef_to_base[1, 0] = -_c0 * _c20 - _c10 * _c26 - _c16 * _c26 + _c19 * _c8
    eef_to_base[1, 1] = -_c10 * _c27 + _c11 * _c20 - _c16 * _c27 - _c17 * _c19
    eef_to_base[1, 2] = -_c28 - _c6
    eef_to_base[1, 3] = _c1 * _c22 - _c1 * _c23 - _c1 * _c24 - 0.2793 * _c28 - 0.1333 * _c4 - 0.2793 * _c6
    eef_to_base[2, 0] = _c0 * _c29 + _c17
    eef_to_base[2, 1] = -_c11 * _c29 + _c8
    eef_to_base[2, 2] = -_c30
    eef_to_base[2, 3] = -0.2793 * _c30 - 0.0997 * _c7 - 0.3922 * _c9 - 0.425 * sin(theta2) + 0.1625
    eef_to_base[3, 0] = 0
    eef_to_base[3, 1] = 0
    eef_to_base[3, 2] = 0
    eef_to_base[3, 3] = 1
    return eef_to_base


def get_link_transforms(joint_pos):
    """Computes cumulative link frames."""
    T = np.eye(4)
    transforms = [T]
    for i, (d, a, alpha) in enumerate(DH_PARAMS):
        theta = joint_pos[i]
        ct, st = np.cos(theta), np.sin(theta)
        ca, sa = np.cos(alpha), np.sin(alpha)
        dh_matrix = np.array([
            [ct, -st*ca,  st*sa, a*ct],
            [st,  ct*ca, -ct*sa, a*st],
            [0,   sa,     ca,    d],
            [0,   0,      0,     1]
        ])
        T = T @ dh_matrix
        transforms.append(T)
    return transforms


def get_inverse_ee_transformation(joint_pos):
    theta1 = joint_pos[0]
    theta2 = joint_pos[1]
    theta3 = joint_pos[2]
    theta4 = joint_pos[3]
    theta5 = joint_pos[4]
    theta6 = joint_pos[5]
    th23 = theta2 + theta3
    th234 = theta2 + theta3 + theta4
    _c0 = sin(theta1)
    _c1 = cos(theta6)
    _c2 = sin(theta5)
    _c3 = _c1 * _c2
    _c4 = cos(th234)
    _c5 = _c1 * _c4
    _c6 = cos(theta1)
    _c7 = cos(theta5)
    _c8 = _c6 * _c7
    _c9 = sin(th23)
    _c10 = _c9 ** 2
    _c11 = sin(theta6)
    _c12 = sin(th234)
    _c13 = _c11 * _c12
    _c14 = _c13 * _c6
    _c15 = cos(th23)
    _c16 = _c15 ** 2
    _c17 = _c0 * _c7
    _c18 = _c0 * _c13
    _c19 = _c11 * _c4
    _c20 = _c12 * _c7
    _c21 = _c1 * _c20
    _c22 = _c4 ** 2
    _c23 = 0.0997 * _c22
    _c24 = 0.3922 * _c9
    _c25 = 0.425 * sin(theta2)
    _c26 = _c0 ** 2
    _c27 = 0.1333 * _c3
    _c28 = _c6 ** 2
    _c29 = _c12 * _c2
    _c30 = 0.0996 * _c29
    _c31 = _c19 * _c30
    _c32 = 0.0997 * _c20
    _c33 = _c32 * _c5
    _c34 = _c12 ** 2
    _c35 = 0.0996 * _c7
    _c36 = _c3 * _c35
    _c37 = _c26 * _c36
    _c38 = _c28 * _c36
    _c39 = 0.3922 * _c15 ** 3
    _c40 = _c13 * _c39
    _c41 = 0.3922 * _c15
    _c42 = _c5 * _c7
    _c43 = _c41 * _c42
    _c44 = 0.425 * cos(theta2)
    _c45 = _c42 * _c44
    _c46 = 0.0997 * _c34
    _c47 = _c11 * _c46
    _c48 = _c26 * _c47
    _c49 = _c10 * _c28
    _c50 = _c16 * _c28
    _c51 = _c13 * _c41
    _c52 = _c10 * _c26
    _c53 = _c13 * _c44
    _c54 = _c16 * _c26
    _c55 = _c11 * _c2
    _c56 = _c1 * _c12
    _c57 = _c56 * _c6
    _c58 = _c0 * _c56
    _c59 = _c11 * _c20
    _c60 = 0.1333 * _c55
    _c61 = _c30 * _c5
    _c62 = _c19 * _c32
    _c63 = _c35 * _c55
    _c64 = _c26 * _c63
    _c65 = _c28 * _c63
    _c66 = _c39 * _c56
    _c67 = _c19 * _c7
    _c68 = _c41 * _c67
    _c69 = _c44 * _c67
    _c70 = _c1 * _c46
    _c71 = _c26 * _c70
    _c72 = _c41 * _c56
    _c73 = _c44 * _c56
    _c74 = _c2 * _c4
    base_to_eef = np.zeros((4, 4))
    base_to_eef[0, 0] = _c0 * _c3 - _c10 * _c14 - _c14 * _c16 + _c5 * _c8
    base_to_eef[0, 1] = -_c10 * _c18 - _c16 * _c18 + _c17 * _c5 - _c3 * _c6
    base_to_eef[0, 2] = _c19 + _c21
    base_to_eef[0, 3] = _c10 * _c48 + _c11 * _c23 + _c16 * _c48 + _c19 * _c24 + _c19 * _c25 - 0.1625 * _c19 + _c21 * _c24 + _c21 * _c25 - 0.1625 * _c21 + _c22 * _c37 + _c22 * _c38 - _c26 * _c27 - _c26 * _c33 - _c26 * _c40 + _c26 * _c43 + _c26 * _c45 - _c27 * _c28 - _c28 * _c33 - _c28 * _c40 + _c28 * _c43 + _c28 * _c45 - _c31 * _c49 - _c31 * _c50 - _c31 * _c52 - _c31 * _c54 + _c31 + _c33 + _c34 * _c36 - _c37 - _c38 + _c47 * _c49 + _c47 * _c50 - _c49 * _c51 - _c49 * _c53 - _c50 * _c53 - _c51 * _c52 - _c52 * _c53 - _c53 * _c54
    base_to_eef[1, 0] = -_c0 * _c55 - _c10 * _c57 - _c16 * _c57 - _c19 * _c8
    base_to_eef[1, 1] = -_c10 * _c58 - _c16 * _c58 - _c17 * _c19 + _c55 * _c6
    base_to_eef[1, 2] = _c5 - _c59
    base_to_eef[1, 3] = _c1 * _c23 + _c10 * _c71 + _c16 * _c71 - _c22 * _c64 - _c22 * _c65 + _c24 * _c5 - _c24 * _c59 + _c25 * _c5 - _c25 * _c59 + _c26 * _c60 + _c26 * _c62 - _c26 * _c66 - _c26 * _c68 - _c26 * _c69 + _c28 * _c60 + _c28 * _c62 - _c28 * _c66 - _c28 * _c68 - _c28 * _c69 - _c34 * _c63 - _c49 * _c61 + _c49 * _c70 - _c49 * _c72 - _c49 * _c73 - 0.1625 * _c5 - _c50 * _c61 + _c50 * _c70 - _c50 * _c73 - _c52 * _c61 - _c52 * _c72 - _c52 * _c73 - _c54 * _c61 - _c54 * _c73 + 0.1625 * _c59 + _c61 - _c62 + _c64 + _c65
    base_to_eef[2, 0] = _c17 - _c6 * _c74
    base_to_eef[2, 1] = -_c0 * _c74 - _c8
    base_to_eef[2, 2] = -_c29
    base_to_eef[2, 3] = -_c24 * _c29 - _c25 * _c29 + 0.1625 * _c29 - _c41 * _c74 - _c44 * _c74 - 0.1333 * _c7 - 0.0996
    base_to_eef[3, 0] = 0
    base_to_eef[3, 1] = 0
    base_to_eef[3, 2] = 0
    base_to_eef[3, 3] = 1
    return base_to_eef


def shoulder_to_base_translation(joint_pos):
    theta2 = joint_pos[1]
    theta3 = joint_pos[2]
    th23 = theta2 + theta3
    Tr = np.zeros(3)
    Tr[0] = -0.3922 * cos(th23) - 0.425 * cos(theta2)
    Tr[1] = 0
    Tr[2] = -0.3922 * sin(th23) - 0.425 * sin(theta2) + 0.1625
    return Tr


def shoulder_to_base_translation_x_z(joint_pos):
    theta2 = joint_pos[1]
    theta3 = joint_pos[2]
    th23 = theta2 + theta3
    Tr = np.zeros(2)
    Tr[0] = -0.3922 * cos(th23) - 0.425 * cos(theta2)
    Tr[1] = -0.3922 * sin(th23) - 0.425 * sin(theta2) + 0.1625
    return Tr


def shoulder_to_base_rotation(joint_pos):
    theta2 = joint_pos[1]
    theta3 = joint_pos[2]
    th23 = theta2 + theta3
    _c0 = cos(th23)
    _c1 = sin(th23)
    Rr = np.zeros((3, 3))
    Rr[0, 0] = _c0
    Rr[0, 1] = -_c1
    Rr[0, 2] = 0
    Rr[1, 0] = 0
    Rr[1, 1] = 0
    Rr[1, 2] = -1
    Rr[2, 0] = _c1
    Rr[2, 1] = _c0
    Rr[2, 2] = 0
    return Rr


def shoulder_to_base_jacobian(joint_pos):
    """

        ONLY TRANSLATIONAL OF X AND Z AXIS IS CONSIDERED FOR BREATHING CALCULATIONS
    
    """
    theta2 = joint_pos[1]
    theta3 = joint_pos[2]
    th23 = theta2 + theta3
    _c0 = 0.3922 * sin(th23)
    _c1 = 0.3922 * cos(th23)
    J = np.zeros((2, 2))
    J[0, 0] = _c0 + 0.425 * sin(theta2)
    J[0, 1] = _c0
    J[1, 0] = -_c1 - 0.425 * cos(theta2)
    J[1, 1] = -_c1
    return J
