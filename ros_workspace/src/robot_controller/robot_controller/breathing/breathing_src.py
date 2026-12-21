import time
import numpy as np

import ur5e_kinematic.ur5e_kinematics as ur5e_kinematics
import utilities.control_and_filters as control_and_filters


class Breather:

    def __init__(self, breathe_dict, joint_positions) -> None:
        assert "control_rate" in breathe_dict.keys(), "Control rate is not added into the breathe_dict."
        self.control_rate = breathe_dict["control_rate"]

        self.breathe_vec = np.array([0.0, 1.0])  # Breathing in just x and z axis

        assert "f" in breathe_dict.keys(), "f function for breathing velocity profile does not exist in breathe dictionary."
        self.f = np.asarray(breathe_dict["f"], dtype=float)

        # Precompute 8-harmonic zero-mean Fourier coefficients for C^inf velocity and exact position integral
        n_pts = len(self.f)
        n_harmonics = min(8, (n_pts - 1) // 2)
        F_fft = np.fft.rfft(self.f)
        self.k_2pi = 2.0 * np.pi * np.arange(1, n_harmonics + 1, dtype=float)
        self.a_k = (2.0 / n_pts) * np.real(F_fft[1 : n_harmonics + 1])
        self.b_k = -(2.0 / n_pts) * np.imag(F_fft[1 : n_harmonics + 1])
        self.pos_sin_k = self.a_k / self.k_2pi
        self.pos_cos_k = -self.b_k / self.k_2pi
        self.pos_offset = float(np.sum(self.b_k / self.k_2pi))

        if "freq" in breathe_dict:
            self.freq = float(breathe_dict["freq"])
        else:
            self.freq = 0.25
            print(f"freq is not given in the breathe dict. It is set to {self.freq}")
        self.freq_initial = self.freq
        self.target_freq = self.freq

        if "amplitude" in breathe_dict:
            self.amplitude = float(breathe_dict["amplitude"])
        else:
            self.amplitude = 2.0
            print(f"amplitude is not given in the breathe dict. It is set to {self.amplitude}")
        self.amplitude_initial = self.amplitude
        self.target_amplitude = self.amplitude

        self.param_tau = 0.15  # smooths 30 Hz observer freq updates in adaptive mode

        self.initial_wrist_position = np.array([0.37, 0.33])
        self.difference_x_filter = control_and_filters.LinearFilter(alpha=0.1)
        self.difference_z_filter = control_and_filters.LinearFilter(alpha=0.1)
        self.correction_factor_x = 3.0
        self.correction_factor_z = 1.5
        self.correction_z = 0.0

        self.reset()

    def step_breathe(self, joint_positions, forward_movement=0.0):
        angles = self.k_2pi * self.phase
        c, s = np.cos(angles), np.sin(angles)
        velocity_magnitude = float(np.dot(self.a_k, c) + np.dot(self.b_k, s))
        pos_integral = float(self.pos_offset + np.dot(self.pos_sin_k, s) + np.dot(self.pos_cos_k, c))

        current_xz = ur5e_kinematics.shoulder_to_base_translation_x_z(joint_positions)

        difference_x = (self.initial_wrist_position[0] + forward_movement) - current_xz[0]
        difference_x = self.difference_x_filter.filter(difference_x)

        z_target = self.initial_wrist_position[1] + self.amplitude * pos_integral
        difference_z = self.difference_z_filter.filter(z_target - current_xz[1])
        self.correction_z = float(np.clip(difference_z * self.correction_factor_z, -0.25, 0.25))

        velocity_task = self.breathe_vec * (velocity_magnitude * self.amplitude * self.freq)
        velocity_task[1] += self.correction_z
        velocity_task[0] += difference_x * self.correction_factor_x

        jacobian = ur5e_kinematics.shoulder_to_base_jacobian(joint_positions)
        inv_jacobian = np.linalg.pinv(jacobian, rcond=1e-15)
        velocity_command = inv_jacobian @ velocity_task

        return velocity_command, velocity_task, difference_x

    def reset(self):
        self.phase = 0.0
        self.prev_phase = 0.0
        self.breathe_count = 0
        self.last_step_time = None
        self.difference_x_filter.reset()
        self.difference_z_filter.reset()
        self.correction_z = 0.0

    def step(self, joint_positions, forward_movement=0.0):
        now = time.perf_counter()
        if self.last_step_time is None or (now - self.last_step_time) > 0.05:
            dt = 1.0 / self.control_rate
        else:
            dt = max(1e-4, now - self.last_step_time)
        self.last_step_time = now

        alpha_param = dt / (self.param_tau + dt)
        self.freq += alpha_param * (self.target_freq - self.freq)
        self.amplitude += alpha_param * (self.target_amplitude - self.amplitude)

        velocity_command, velocity_task, corr = self.step_breathe(joint_positions, forward_movement)

        self.phase = (self.phase + self.freq * dt) % 1.0
        if self.phase < self.prev_phase:
            self.breathe_count += 1
        self.prev_phase = self.phase

        return velocity_command, velocity_task, corr, self.correction_z

    def set_frequency(self, freq):
        self.target_freq = float(freq)

    def scale_frequency(self, scale):
        self.target_freq = self.freq_initial * float(scale)

    def set_only_frequency(self, freq):
        self.target_freq = float(freq)

    def set_amplitude(self, amplitude):
        self.target_amplitude = float(amplitude)