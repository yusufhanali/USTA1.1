# Understanding the UR5e Breathing & Gazing Fixes: Physics, Mathematics, and Code Guide

This guide (written by Gemini 4 Carbon High) explains **every problem (Gemini 4 Carbon High) uncovered and every change (Gemini 4 Carbon High) made** across the kinematics, watchdog, controller, breathing generator, and gaze tracker—comparing the **old (`master`) code** against the **new code**, deriving the **mathematics** step-by-step, and giving the **physical intuition** behind why each piece works.

---

## 1. The Core Physical Paradox: Why Did Motion Look Smooth While the Robot Ground and Buzzed?

At first glance, the original behavior felt contradictory:
1. **Pick-and-place / handover trajectories** ([CubicSplineController](../../ros_workspace/src/robot_controller/robot_controller/robot_control/new_controller.py#L65-L376)) sounded quiet and smooth.
2. **Breathing + gazing** looked visually smooth from across the room, yet the UR5e emitted an audible mechanical grinding/buzzing noise.

### The Physics: Integration Hides Noise, Differentiation Amplifies It

Your ROS 2 pipeline drives the UR5e through `ur_robot_driver`'s **`forward_velocity_controller/commands`** topic ([watchdog.py](../../ros_workspace/src/robot_controller/robot_controller/robot_control/watchdog.py#L46)). Unlike `scaled_joint_trajectory_controller` (which fits smooth quintic splines internally), `forward_velocity_controller` streams raw joint velocity targets $\dot{\mathbf{q}}_{\text{cmd}}(t)$ straight into the UR5e control box's **500 Hz Real-Time Data Exchange (RTDE) `speedj` loop** with **no internal low-pass filter** and high servo acceleration gain (~$40\text{ rad/s}^2$).

Consider what happens when a clean breathing velocity $\dot{q}_0(t)$ is corrupted by a tiny high-frequency ripple $\varepsilon \sin(2\pi f t)$ of amplitude $\varepsilon = 0.004\text{ rad/s}$ at $f = 100\text{ Hz}$ ($\omega = 2\pi f \approx 628\text{ rad/s}$):

- **What your eyes see (Joint Position $q = \int \dot{q}\,dt$):**
  $$\Delta q(t) = \int \varepsilon \sin(\omega t)\,dt = -\frac{\varepsilon}{\omega}\cos(\omega t) \implies |\Delta q|_{\max} = \frac{0.004}{628} \approx 6.4 \times 10^{-6}\text{ rad} \approx 0.00036^\circ$$
  Integration divides by $\omega$, acting as a **low-pass filter**. A $0.00036^\circ$ vibration is completely invisible to the human eye.

- **What the motors & gears feel (Joint Torque $\tau \propto I\ddot{q} = I\frac{d\dot{q}}{dt}$):**
  $$\Delta \ddot{q}(t) = \frac{d}{dt}\big(\varepsilon \sin(\omega t)\big) = \varepsilon \omega \cos(\omega t) \implies |\Delta \ddot{q}|_{\max} = 0.004 \times 628 \approx 2.51\text{ rad/s}^2$$
  Differentiation **multiplies by $\omega$**, acting as a **high-pass amplifier**. Every 2 ms step, staircase, or deadband jump in $\dot{q}_{\text{cmd}}$ becomes a sharp torque pulse hammering the UR5e's **strain-wave (harmonic drive) gears**, whose structural/acoustic resonances sit right in the **15–250 Hz** audio band—turning the hollow cylindrical Upper Arm and Forearm tubes into acoustic speakers.

> [!NOTE]
> **Why didn't pick-and-place (`CubicSplineController`) buzz?** During cubic-spline cruise, velocity comes from an analytic polynomial ($C^\infty$ smooth), $\ddot{q} \approx 0$ over most of the path, `/tf` is not polled at 500 Hz, and the $\pm 0.03\text{ rad/s}$ gaze deadbands are inactive. During breathing + gazing, all 6 joints continuously accelerate at low speeds while **five separate high-frequency distortion sources** were active at the same time.

### Pipeline Architecture: Before vs. After

```mermaid
flowchart LR
    subgraph Old["BEFORE (master)"]
        direction TB
        OB["Breather: 332-pt linear np.interp + fixed dt + z_PID step"] --> OC["Combine 6 Vels"]
        OTF["500 Hz Raw TF Lookup (120 Hz ZOH, unfiltered quat)"] --> OG["Gazer: Hard ±0.03 Deadbands + Wrong delta_in_w1"]
        OO["30 Hz Observer (unfiltered freq steps)"] -.-> OB
        OO -.-> OG
        OG --> OC
        OC --> OF["filter_joint_velocities (90% Cliff at 0.0035)"]
        OF -- "Async Topic (Queue 10, ZOH #1)" --> OW["Watchdog 500 Hz Polling Loop (3x 200-digit BigInt Jacobian + /tf GIL)"]
        OW -- "Async Topic (Queue 10, ZOH #2)" --> OU["UR5e 500.0 Hz RTDE speedj"]
    end
```

```mermaid
flowchart LR
    subgraph New["AFTER (All Fixes Applied)"]
        direction TB
        NB["Breather: 8-Harmonic C∞ Fourier Series + Exact Integral Z + Wall-Clock dt"] --> NC["Combine 6 Vels"]
        NTF["500 Hz TF + Seeded Pos LPF + Hemisphere Quat NLERP"] --> NG["Gazer: Soft Deadzones + Exact Kinematic wrist1_ff"]
        NO["30 Hz Observer"] -. "tau = 0.15s LPF" .-> NB
        NB -- "Exact q2_dot, q3_dot, vx, vz" --> NG
        NG --> NC
        NC -- "Event-Driven Topic (Queue 1)" --> NW["Event-Driven Watchdog Callback (1x Fast CSE Jacobian + Continuous LPF & Accel Clamp)"]
        NW -- "Immediate Forward (Queue 1)" --> NU["UR5e 500.0 Hz RTDE speedj"]
    end
```

---

## 2. Fix 1A: Event-Driven Watchdog & Eliminating Asynchronous 500 Hz ZOH Beating

**Files modified:** [watchdog.py](../../ros_workspace/src/robot_controller/robot_controller/robot_control/watchdog.py#L31-L223), [new_controller.py](../../ros_workspace/src/robot_controller/robot_controller/robot_control/new_controller.py#L468-L486)

### What the Problem Was

In `master`, **three separate ~500 Hz loops** ran asynchronously without a shared clock:
1. `experiment_optitrack` ran a `while rclpy.ok():` loop sleeping via `self.ros_rate.sleep()` (~2 ms, plus Python GIL and `/tf` callback jitter).
2. `UR5eWatchdog` saved incoming commands into `self.current_velocity_command` and ran its **own separate 500 Hz `while rclpy.ok():` polling loop** (`watchdog.loop()`) on another thread that repeatedly re-constrained and re-published `self.current_velocity_command`.
3. `ur_robot_driver` sampled `forward_velocity_controller/commands` on its hardware-clocked **500.000 Hz** RTDE interrupt.

### Intuition & Mathematics of Zero-Order-Hold (ZOH) Beating

Imagine two metronomes both set to ~500 BPM, but one jitters by $\pm 0.45\text{ ms}$ because Python's `SingleThreadedExecutor` is busy unpacking `/tf` messages and multiplying 200-digit integers:
- Whenever Watchdog wakes up **twice** before a new controller message arrives (or RTDE ticks twice before Watchdog publishes), RTDE reads **the exact same velocity twice in a row**:
  $$v_k = v_{k-1} \implies \ddot{q}_k = \frac{v_k - v_{k-1}}{\Delta t} = 0$$
  For that 2 ms slice, `speedj` thinks the robot stopped accelerating and applies braking torque!
- On the very next tick, **two updates arrive before the next sample**, so the velocity jumps by $2\times$ (or $3\times$ across two async ZOH hops):
  $$v_{k+1} \approx v_{k-1} + 2\dot{v}\,\Delta t \implies \ddot{q}_{k+1} = \frac{v_{k+1} - v_k}{\Delta t} \approx 2\ddot{q}_{\text{true}} \text{ to } 3\ddot{q}_{\text{true}}$$

Even if you feed a **mathematically pure sine wave** into two jittery 500 Hz ZOH stages, **~21.3% of all RTDE cycles receive duplicate zero-acceleration plateaus** followed immediately by $2\times\text{–}3\times$ acceleration spikes (left panels of Figure 1 below).

![Fix 1 Async ZOH Beating and Fix 2 Velocity Cliff Comparison](figures/fig1_async_zoh_and_filter_cliff.png)

### How the Fix Works

1. **Event-Driven Watchdog ([watchdog.py](../../ros_workspace/src/robot_controller/robot_controller/robot_control/watchdog.py#L210-L223), [line 620](../../ros_workspace/src/robot_controller/robot_controller/robot_control/watchdog.py#L620)):**
   We deleted `watchdog.loop()` and `watchdog_spin_thread`. Watchdog now runs `rclpy.spin(watchdog)` and constrains + forwards each command **the instant it arrives** inside `velocity_command_receiver_callback` (also computing a single monotonic `self.current_past_dt` per incoming message alongside a jitter-free `self.lookahead_dt = 1 / self.control_rate` for spatial lookahead checks [the changes inside of these parenthesis were added by me! alihahn]). That completely removes the middle asynchronous 500 Hz ZOH stage.
2. **Queue Depth `1` (`KEEP_LAST(1)`) ([watchdog.py](../../ros_workspace/src/robot_controller/robot_controller/robot_control/watchdog.py#L34-L47), [new_controller.py](../../ros_workspace/src/robot_controller/robot_controller/robot_control/new_controller.py#L471-L481)):**
   Changed `joint_states` and velocity command topics from depth `10` to `1`. In real-time velocity control, if a callback is delayed by 1 ms, you always want the **newest** velocity—never a burst of 3 stale queued velocities replayed back-to-back.
3. **Unregistering `/tf` After Startup ([watchdog.py](../../ros_workspace/src/robot_controller/robot_controller/robot_control/watchdog.py#L92-L105)):**
   Watchdog only needed TF once at startup to look up the static `wrist_3_link -> wrist_yifan_camera_link` offset. Previously, `TransformListener` stayed subscribed forever, waking Watchdog's executor hundreds of times per second on OptiTrack `/tf` traffic! Now `init_camera_parameters()` caches `self.cam_local_points`, calls `self.tfListener.unregister()`, and deletes the buffer.
4. **Eliminating Redundant Kinematics Calls in Watchdog ([watchdog.py](../../ros_workspace/src/robot_controller/robot_controller/robot_control/watchdog.py#L214-L216), [lines 390–396](../../ros_workspace/src/robot_controller/robot_controller/robot_control/watchdog.py#L390-L396)):**
   - `self.current_jacobian_inverse` now reuses `np.linalg.pinv(self.current_jacobian)` instead of recomputing `get_jacobian()` a second time.
   - `singularity_constraint` previously computed a third lookahead `get_jacobian(q_next)` + SVD on **every** tick, even though its result was only checked inside `if sigma_current <= self.sigma_critical_threshold:`. Moving that lookahead inside the `elif sigma_current <= self.sigma_critical_threshold:` branch avoids an unnecessary $6\times 6$ Jacobian + SVD 99.9% of the time.

---

## 3. Fix 1B: Symbolic Precomputation of `ur5e_kinematics.py` (88x Speedup)

**Files:** [ur5e_kinematics_old.py](../../ros_workspace/src/robot_controller/robot_controller/ur5e_kinematic/ur5e_kinematics_old.py), [kinematic_simplifier.py](../../ros_workspace/src/robot_controller/robot_controller/ur5e_kinematic/kinematic_simplifier.py), [ur5e_kinematics.py](../../ros_workspace/src/robot_controller/robot_controller/ur5e_kinematic/ur5e_kinematics.py)

### Why Were There 70-to-200-Digit Integers in `ur5e_kinematics_old.py`?

Look at line 47 and line 58 of [ur5e_kinematics_old.py](../../ros_workspace/src/robot_controller/robot_controller/ur5e_kinematic/ur5e_kinematics_old.py#L47-L58):
```python
# BEFORE (ur5e_kinematics_old.py):
b_t_w1[0,0] = (81129638414606686663546605165575*cos(theta1 + theta2 + theta3 + theta4))/162259276829213363391578010288128 \
            + (81129638414606676728031405122553*cos(theta2 - theta1 + theta3 + theta4))/162259276829213363391578010288128
...
b_t_w1[2,3] = 10695779622587839811249459322228381271712948047271278495705623226069 / 65820182292848241686198767302294020199309434625343194533944360960000 - ...
```

Those giant numbers came from **two quirks of MATLAB's Symbolic Math Toolbox** when the kinematics were originally exported:
1. **Floating-point $\pi/2$ converted to exact binary fractions:** In IEEE-754 double precision, `float(pi/2)` is slightly off from true $\pi/2$, so $\cos(\text{float}(\pi/2)) = 6.123233995736766 \times 10^{-17} \approx 2^{-54}$ instead of $0$. MATLAB converted `0.1625`, `-0.3922`, and $6.123\times 10^{-17}$ into exact rational fractions $p / 2^k$ and multiplied six $4\times 4$ DH matrices together—producing 69-digit numerators and denominators just to represent **`0.1625`**!
2. **Product-to-sum expansion (`combine(..., 'sincos')`):** MATLAB rewrote $\cos\theta_1 \cos\theta_{234}$ using:
   $$\cos\theta_1 \cos\theta_{234} = \frac{1}{2}\cos(\theta_1 + \theta_{234}) + \frac{1}{2}\cos(\theta_{234} - \theta_1)$$
   Notice those two 32-digit fractions in `b_t_w1[0,0]` above:
   $$\frac{81129638414606686663546605165575}{162259276829213363391578010288128} = 0.5 + 3.06\times 10^{-17}, \qquad \frac{81129638414606676728031405122553}{162259276829213363391578010288128} = 0.5 - 3.06\times 10^{-17}$$
   At runtime in Python, every integer $> 2^{63}$ is heap-allocated as an arbitrary-precision `PyLong` object, and `numpy.sin`/`numpy.cos` wraps every scalar float in a NumPy array dispatch. Simply calling `get_jacobian` + `get_inverse_ee_transformation` took **`0.496 ms`**—burning **25% of an entire 2 ms 500 Hz control cycle** just on big-integer division!

### How [kinematic_simplifier.py](../../ros_workspace/src/robot_controller/robot_controller/ur5e_kinematic/kinematic_simplifier.py) Simplifies It Safely

1. **Exact `Fraction` AST Folding:** Parses the Python AST and folds integer ratios using Python's exact `fractions.Fraction(numerator, denominator)` *before* converting to `float`, avoiding `OverflowError` on 200-digit integers.
2. **Parallel-Axis Substitution & Angle-Sum Collapse (`TR10`):** On a UR5e, Joints 2, 3, and 4 (Shoulder, Elbow, Wrist 1) have **parallel axes**, so their angles naturally appear as $\theta_{23} = \theta_2 + \theta_3$ and $\theta_{234} = \theta_2 + \theta_3 + \theta_4$. Applying SymPy's `TR10` trigonometric identity expands $\cos(\theta_1 \pm \theta_{234})$, causing all $(0.5 \pm 3.06\times 10^{-17})$ terms to cancel back into clean products $\cos\theta_1 \cos\theta_{234}$, while snapping $< 10^{-13}$ IEEE-754 $\cos(\pi/2)$ ghosts to exact `0` and `0.162500000000000005` to `0.1625`.
3. **Common Subexpression Elimination (`sympy.cse`):** Extracts every repeated `sin(...)`, `cos(...)`, and product into local variables `_c0, _c1, ...` so each trig call happens **once** per function instead of 15+ times.
4. **C-level `math.sin` / `math.cos`:** Replaces `numpy.sin`/`cos` with Python's built-in `math.sin`/`cos` (~10x faster for scalar floats).

```python
# AFTER (ur5e_kinematics.py):
th234 = theta2 + theta3 + theta4
_c0 = cos(th234)
_c1 = cos(theta1)
...
b_t_w1[0, 0] = _c0 * _c1
b_t_w1[2, 3] = -0.0997 * _c0 - 0.3922 * sin(th23) - 0.425 * sin(theta2) + 0.1625
```

**Result:** Verified across all 15 functions $\times$ 500 random 6-DOF poses with **maximum error $9.99 \times 10^{-16}$** (machine epsilon) and an **87.8x speedup** (`0.496 ms` $\to$ `0.0056 ms`).

---

## 4. Fix 2: Replacing the `0.0035` Velocity Cliff with a Continuous LPF + Acceleration Constraint in Watchdog

**Files modified:** [new_controller.py](../../ros_workspace/src/robot_controller/robot_controller/robot_control/new_controller.py#L640-L654), [watchdog.py](../../ros_workspace/src/robot_controller/robot_controller/robot_control/watchdog.py#L86-L90), [lines 492–555](../../ros_workspace/src/robot_controller/robot_controller/robot_control/watchdog.py#L492-L555)

### What Was Wrong with `NewController.filter_joint_velocities`?

In `master`, `NewController` filtered outgoing velocities with:
```python
# BEFORE (new_controller.py):
change = joint_velocities[j] - self.prev_velocities[j]
if abs(change) > 0.0035:
    joint_velocities[j] = self.prev_velocities[j] * 0.9 + joint_velocities[j] * 0.1
```

Look at the transfer function of the applied step $\Delta v_{\text{out}} = v_{\text{out}} - v_{\text{prev}}$ as a function of requested step $\Delta v_{\text{in}} = v_{\text{in}} - v_{\text{prev}}$ (top-right panel of Figure 1 above):
$$\Delta v_{\text{out}}(\Delta v_{\text{in}}) = \begin{cases} \Delta v_{\text{in}}, & |\Delta v_{\text{in}}| \le 0.0035 \\ 0.1\,\Delta v_{\text{in}}, & |\Delta v_{\text{in}}| > 0.0035 \end{cases}$$

This function has a **90% downward discontinuity ("cliff")** at $|\Delta v_{\text{in}}| = 0.0035\text{ rad/s}$ ($= 1.75\text{ rad/s}^2$ at 500 Hz):
1. At $\Delta v_{\text{in}} = 0.00349$, the joint steps by **$0.00349\text{ rad/s}$** (100%).
2. At $\Delta v_{\text{in}} = 0.00351$, the joint steps by only **$0.000351\text{ rad/s}$** (10%)! Because it only advances 10% of the way each tick, `self.prev_velocities` lags behind the true breathing curve during the steep part of inhalation/exhalation.
3. **The Snap-Back Spike:** As soon as the raw velocity curve rounds its peak and $|v_{\text{in}} - v_{\text{prev}}|$ drops from $0.00351$ to $0.00349$, the `if` condition turns **OFF** and `v_out` jumps **100% of the accumulated gap in a single 2 ms tick**—producing the razor-sharp acceleration needles visible at $t = 0.87\text{ s}$ and $t = 1.46\text{ s}$ in the bottom-right panel of Figure 1 ($>1050\text{ rad/s}^3$ jerk!).

### How `UR5eWatchdog.joint_acceleration_constraint` Works

Moving velocity smoothing and acceleration limiting into [watchdog.py](../../ros_workspace/src/robot_controller/robot_controller/robot_control/watchdog.py#L492-L517) solves both the discontinuity and two architectural issues:
- **Every controller node** passing through Watchdog is protected uniformly.
- **Phase coherence across all 6 joints:** Filtering all 6 joints together with the exact same time constant $\tau$ guarantees that Shoulder/Elbow breathing ($\dot{q}_2, \dot{q}_3$) and Wrist 1 gaze compensation ($\dot{q}_4$) experience the **exact same phase delay**, so gaze never lags behind breathing.

The new constraint has two **strictly continuous** stages using real monotonic elapsed time $\Delta t = t_k - t_{k-1}$:

1. **Time-Consistent Exponential Low-Pass Filter ($\tau = 0.01\text{ s}$):**
   Starting from the continuous-time first-order LPF differential equation $\tau \dot{v}_f(t) + v_f(t) = v_{\text{cmd}}(t)$, Backward-Euler discretization $\dot{v}_f \approx \frac{v_{f,k} - v_{f,k-1}}{\Delta t}$ yields:
   $$\tau \frac{v_{f,k} - v_{f,k-1}}{\Delta t} + v_{f,k} = v_{\text{cmd},k} \implies v_{f,k} = \alpha\, v_{\text{cmd},k} + (1 - \alpha)\, v_{f,k-1}, \qquad \alpha(\Delta t) = \frac{\Delta t}{\tau + \Delta t}$$
   - Unlike a fixed-$\alpha$ filter, computing $\alpha(\Delta t) = \frac{\Delta t}{\tau + \Delta t}$ keeps the physical cutoff frequency
     $$f_c = \frac{1}{2\pi \tau} = \frac{1}{2\pi (0.01)} \approx 15.9\text{ Hz}$$
     completely invariant even if ROS callback spacing fluctuates between $1.5\text{ ms}$ and $2.5\text{ ms}$.
   - A $0.25\text{–}0.5\text{ Hz}$ breathing wave passes through a $15.9\text{ Hz}$ LPF with $>99.95\%$ amplitude fidelity, while 50–250 Hz discretization/ZOH noise is smoothly rolled off across *all* speeds with zero threshold cliff.

2. **Continuous Slew-Rate (Acceleration) Clamp:**
   $$\Delta v_{\max,j} = a_{\max,j}\,\Delta t, \qquad v_{\text{out},k} = v_{\text{prev},k-1} + \operatorname{clip}\!\big(v_{f,k} - v_{\text{prev},k-1},\; -\Delta v_{\max},\; +\Delta v_{\max}\big)$$
   Because $\operatorname{clip}(x, -M, M)$ equals $x$ inside $[-M, M]$ and saturates continuously at $\pm M$ (green dashed line in Figure 1 top-right), there is **zero jump** at the boundary, while guaranteeing $|\ddot{q}_j| \le a_{\max,j}$ (`[5, 4, 4, 6, 6, 6] rad/s^2`).

3. **Anti-Windup, `robot_braked` State & Instant Full-Stop Pass-Through ([watchdog.py](../../ros_workspace/src/robot_controller/robot_controller/robot_control/watchdog.py#L494-L503), [lines 537–546](../../ros_workspace/src/robot_controller/robot_controller/robot_control/watchdog.py#L537-L546)):**
   - `self.prev_velocities = vels.copy()` is recorded **after** downstream `joint_velocity_constraint` and `joint_limit_constraint` run, so `prev_velocities` always reflects what was *actually* sent to the robot.
   - Intentional zero commands (`[0, 0, 0, 0, 0, 0]`, from `stop_movement()` or downstream clamps) bypass the LPF, reset `self.filtered_velocities`, and latch `self.robot_braked = True` until a non-zero velocity is published—ensuring stops remain immediate and the first motion tick after any pause cleanly uses `dt = 1.0 / self.control_rate`.

---

## 5. Fix 3: Direct $C^\infty$ Fourier Breathing Series, Exact Analytical Position Integral & Adaptive Frequency Smoothing

**File modified:** [breathing_src.py](../../ros_workspace/src/robot_controller/robot_controller/breathing/breathing_src.py)

### Four Problems in the Original `Breather`

1. **50–166 Hz Staircase Acceleration from `np.interp`:**
   `breathe_data.npy` contains $N = 332$ velocity samples. Linear interpolation (`np.interp`) connects points with straight line segments ($C^0$ continuous), meaning its derivative—**commanded acceleration**—is a **piecewise-constant staircase** jumping to a new step $332 \times \text{freq}$ times per second (`166 Hz` in `"fast"` mode, `83 Hz` in `"slow"` mode)—right in the middle of the harmonic-drive resonance band!
2. **Artifacts Baked Into `breathe_data.npy`:**
   Inspecting the raw array revealed that indices `f[44:135]` were hard-clipped flat at `0.35114` (creating sharp acceleration corners at indices 44 and 135) and index `179` had a sharp slope kink at the inhale-to-exhale zero crossing.
3. **Off-by-One Wrap-Around Spike (`+5.9 rad/s^2` clunk every breath):**
   The old code created `self.indices = np.linspace(1, 332, 332)` (starting at **`1.0`**), while `self.loop_index % 332` wrapped back to **`[0.0, 1.0)`**. Because `np.interp` clamps any query $< 1.0$ to `f[0] = 0.00873`, every breath wrap jumped instantaneously from `f[331] = 0` to `0.00873` (**a $+5.9\text{ rad/s}^2$ single-tick spike** at $t = 2.0\text{ s}$ in Figure 2 below!), flatlined for several ticks while `loop_index < 1.0`, and then kinked upward again at `1.0`.
4. **Once-Per-Breath `z_PID` Step + 30 Hz Unfiltered `observer` Staircase:**
   - `self.correction_z` only updated once per breath (`if crossed_zero:`), injecting a step jump in Z velocity at every breath boundary (and `z_PID` was initialized with `dt = 0.002` instead of breath period $T \approx 2\text{–}6\text{ s}$).
   - In `"adaptive"` mode, the background `observer` thread ([exp_src_optitrack.py](../../ros_workspace/src/robot_controller/robot_controller/experiment/exp_src_optitrack.py#L813-L838)) mutated `breathe_controller.freq` directly at **30 Hz**, stepping `velocity_task` across the arm 30 times a second whenever mocap distance jittered.

![Fix 3 Breathing Waveform and Shoulder Acceleration Comparison](figures/fig2_breathing_profile_before_after.png)

### Mathematics & Intuition of the New `Breather`

#### 1. Direct 8-Harmonic Zero-Mean $C^\infty$ Fourier Synthesis ([breathing_src.py](../../ros_workspace/src/robot_controller/robot_controller/breathing/breathing_src.py#L19-L29), [lines 58–62](../../ros_workspace/src/robot_controller/robot_controller/breathing/breathing_src.py#L58-L62))
A periodic human breathing waveform is naturally a smooth low-frequency signal: over **99.3%** of `breathe_data.npy`'s energy lives in its first 8 Fourier harmonics! Taking the Real Fast Fourier Transform (`F_fft = np.fft.rfft(self.f)` for $N = 332$ samples), the inverse DFT of harmonics $k = 1, \dots, 8$ is simply a finite trigonometric series over normalized phase $\phi \in [0, 1)$:
$$a_k = \frac{2}{N}\operatorname{Re}\big(F[k]\big), \qquad b_k = -\frac{2}{N}\operatorname{Im}\big(F[k]\big)$$
$$f(\phi) = \sum_{k=1}^{8} \Big(a_k \cos(2\pi k \phi) + b_k \sin(2\pi k \phi)\Big)$$
*(The minus sign on $b_k$ comes from $\operatorname{Re}\big((x + iy)(\cos\theta + i\sin\theta)\big) = x\cos\theta - y\sin\theta$.)*

[gemini's version used to fit cubic splines to the result of the fft, I suggested using the fft coefficients directly! alihahn]
Evaluating these 8 `sin`/`cos` harmonics directly—rather than transforming back to a discrete table and fitting a piecewise cubic spline—wins on every front:
- **Omitting the DC term ($k = 0$) enforces exact zero drift:** Since $\int_0^1 \cos(2\pi k\phi)\,d\phi = \int_0^1 \sin(2\pi k\phi)\,d\phi = 0$ for every integer $k \ge 1$, the net vertical displacement over one full breath is **identically zero** ($\int_0^1 f(\phi)\,d\phi = 0$).
- **Dropping harmonics $k \ge 9$ strips table artifacts:** Removes the clipped corners at indices 44 & 135 and the slope kink at 179 while preserving the human waveform to `0.0022` RMS (top panel of Figure 2).
- **$C^\infty$ smooth & inherently periodic:** Unlike a `CubicSpline` (which is only $C^2$, still leaving jerk steps at the 332 grid knots, and stores 2,656 polynomial coefficients), this 8-term Fourier series is **infinitely differentiable ($C^\infty$)** across every derivative, **automatically 1-periodic** across $\phi = 1 \to 0$ with no boundary conditions needed, uses just **16 floats**, runs **2x faster** (~`2.8 µs`/tick), and needs **no `scipy` dependency**!

#### 2. The Exact Closed-Form Position Integral $F(\phi)$ ([breathing_src.py](../../ros_workspace/src/robot_controller/robot_controller/breathing/breathing_src.py#L26-L28), [lines 61–70](../../ros_workspace/src/robot_controller/robot_controller/breathing/breathing_src.py#L61-L70))
How do we prevent vertical Z drift *continuously on every 2 ms tick* (like X does) without fighting the breathing oscillation—even when `freq(t)` changes dynamically in `"adaptive"` mode?

Look at the relationship between vertical breathing velocity $\dot{z}_{\text{breathe}}(t)$ and phase rate $\dot{\phi}(t)$:
$$\dot{z}_{\text{breathe}}(t) = A \cdot \text{freq}(t) \cdot f\big(\phi(t)\big), \qquad \dot{\phi}(t) = \text{freq}(t)$$
By the chain rule, `freq(t)` cancels out completely:
$$\frac{dz_{\text{breathe}}}{d\phi} = \frac{\dot{z}_{\text{breathe}}(t)}{\dot{\phi}(t)} = A \cdot f(\phi) \implies z_{\text{target}}(\phi) = z_0 + A \int_0^\phi f(u)\,du = z_0 + A \cdot F(\phi)$$
Integrating the 8-term Fourier series term-by-term from $0$ to $\phi$ gives an **exact closed-form position integral**:
$$F(\phi) = \int_0^\phi f(u)\,du = \sum_{k=1}^{8} \left[\frac{a_k}{2\pi k}\sin(2\pi k \phi) + \frac{b_k}{2\pi k}\big(1 - \cos(2\pi k \phi)\big)\right]$$
- Notice that $F(\phi)$ reuses the **exact same** $\cos(2\pi k\phi)$ and $\sin(2\pi k\phi)$ values already computed for $f(\phi)$—zero extra trig calls!
- Because every term vanishes at $\phi = 0$ and $\phi = 1$, $F(0) = F(1) = 0$ is **strictly periodic and $C^\infty$-smooth** (green dashed curve in Figure 2 top).
- Differentiating $z_0 + A \cdot F(\phi(t))$ with respect to $t$ gives back $A \cdot f(\phi(t)) \cdot \dot{\phi}(t) = A \cdot \text{freq}(t) \cdot f(\phi(t))$ **even if $\text{freq}(t)$ varies continuously mid-breath**!
- That allows `Breather` to compute smooth proportional Z tracking on **every** tick:
  $$e_z = z_{\text{target}}(\phi) - z_{\text{current}}, \qquad v_{z,\text{corr}} = \operatorname{clip}\!\big(K_{p,z}\,\text{LPF}(e_z),\; -0.25,\; +0.25\big)$$
  eliminating the once-per-breath `z_PID` step jump, preventing drift over arbitrarily long runs, and smoothly guiding the arm back to $z_0 = 0.33\text{ m}$ after placing an object (`go_home=False`).

#### 3. Monotonic Wall-Clock Phase & `param_tau = 0.15 s` Smoothing ([breathing_src.py](../../ros_workspace/src/robot_controller/robot_controller/breathing/breathing_src.py#L91-L109))
- Phase advances via real elapsed wall-clock time `dt = now - self.last_step_time` (`time.perf_counter()`), so if Python pauses 1 ms for garbage collection, phase advances to the true physical time $t$ instead of stretching/compressing the waveform.
- `scale_frequency(scale)` now updates `self.target_freq`, while `step()` smoothly filters `self.freq` toward `self.target_freq` with $\tau_{\text{param}} = 0.15\text{ s}$—turning 30 Hz `observer` steps into a silky ramp.

---

## 6. Fix 4A: Why Z-Axis Gaze Missed During Fast Breathing & Deriving the Exact Kinematic Feedforward (`wrist1_ff`)

**File modified:** [breathe_and_gazing.py](../../ros_workspace/src/robot_controller/robot_controller/breathing_gazing/breathe_and_gazing.py#L140), [lines 178–230](../../ros_workspace/src/robot_controller/robot_controller/breathing_gazing/breathe_and_gazing.py#L178-L230), [lines 304–305](../../ros_workspace/src/robot_controller/robot_controller/breathing_gazing/breathe_and_gazing.py#L304-L305)

### Why Did Z-Axis Gaze Miss by 28 cm (23°) During Fast Breathing?

Imagine trying to keep a flashlight pointed at someone's face while riding a fast glass elevator **and** someone is simultaneously tilting your forearm up and down at $60^\circ/\text{s}$:
- On the UR5e, Joints 2, 3, and 4 (Shoulder $q_2$, Elbow $q_3$, Wrist 1 $q_4$) all pitch in the **same vertical arm plane**, so the world pitch angle of `wrist_1_link` is:
  $$\theta_{234} = q_2 + q_3 + q_4$$
- During `"fast"` breathing ($T = 2.0\text{ s}, A = 1.5$), Shoulder + Elbow tilt the forearm at $\omega_{23} = \dot{q}_2 + \dot{q}_3 \in [-1.09,\; +0.77]\text{ rad/s}$, **and** translate `wrist_1_link` vertically at up to $-0.375\text{ m/s}$ (which shifts the line-of-sight elevation angle to a target $1.1\text{ m}$ away by another $+0.34\text{ rad/s}$ in the *same* direction!).
- Just to hold the gaze ray stationary on the target, Wrist 1 ($q_4$) must move at up to **`1.38 rad/s` even when the gaze error is zero**!

In the old code, three bugs prevented Wrist 1 from keeping up:
1. **No forearm-pitch velocity feedforward:** Wrist 1 had no $-(\dot{q}_2 + \dot{q}_3)$ term, so a pure proportional feedback controller ($\dot{q}_4 = K_p e_{w1}$) produces **$0\text{ rad/s}$ when $e_{w1} = 0$**—it *cannot* output $1.38\text{ rad/s}$ until it has already fallen behind by $e_{w1} = 1.38 / K_p$!
2. **Inverted gain scaling:** The old lines `self.gaze_multiplier = ((2.5)*dist + 1.7) / (freq * 3)` **divided $K_p$ by `freq * 3`**, dropping $K_p$ from `7.03` (at `0.166 Hz` adaptive) down to **`2.48`** at `0.50 Hz`—making gaze 3x *slower* right when breathing moved 3x *faster*!
3. **Frame & units mismatch in `delta_in_w1`:** The old code tried to anticipate translation by subtracting `breathing_task` (a velocity in $\text{m/s}$, expressed in the 2D shoulder frame without rotating by waist angle $q_1$) directly from `target_in_w1` (a position in $\text{m}$), and then passed the result through `gaze_filter` ($\alpha = 0.05 \implies 38\text{ ms}$ phase lag behind `breathe_velocities`).

![Fix 4A Z-Axis Gaze Error and Exact Wrist 1 Feedforward Decomposition](figures/fig3_gaze_pitch_feedforward.png)

### Step-by-Step Derivation of Exact `wrist1_ff`

Let's derive lines 191–229 of [breathe_and_gazing.py](../../ros_workspace/src/robot_controller/robot_controller/breathing_gazing/breathe_and_gazing.py#L191-L229) from scratch so every symbol is transparent:

#### Step 1: What Does the `wrist1` Error Formula Measure?
In `wrist_1_link` coordinates, let the target's projection onto the pitch plane ($x_{w1}, y_{w1}$) be $(p_x, p_y)$ with distance $r = \sqrt{p_x^2 + p_y^2}$. Because the UR5e's optical/end-effector axis (`wrist_3_link` $+Z$) is offset from `wrist_1_link`'s origin by the DH link length $d_0 = d_5 = 0.0997\text{ m}$ along $-y_{w1}$ and points along $-x_{w1}$ (for $p_x < 0$):
- When the gaze ray hits the target, the perpendicular distance from `wrist_1` origin to the ray is $-p_y = d_0$, so $\arccos(-p_y / r) = \arccos(d_0 / r)$.
- Therefore, the exact angular pitch error of `wrist_1` is:
  $$e_{w1} = \underbrace{\arccos\!\left(\frac{d_0}{r}\right)}_{\psi(r)} - \underbrace{\arccos\!\left(\frac{-p_y}{r}\right)}_{\phi(p_x, p_y)}$$

#### Step 2: Expressing Wrist 1's Breathing Translation in `wrist_1_link` Frame
`Breather` commands a 2D translational velocity $(v_{x,\text{sh}}, v_{z,\text{sh}})$ of `wrist_1_link`'s origin in the **vertical shoulder plane** (radial outward $x_{\text{sh}}$ and vertical $z_{\text{sh}}$). Notice that both the shoulder plane and `wrist_1_link` rotate together with the waist ($q_1$), so $q_1$ drops out! Rotating $(v_{x,\text{sh}}, v_{z,\text{sh}})$ into `wrist_1_link`'s $(x_{w1}, y_{w1})$ axes is simply a 2D rotation by $\theta_{234} = q_2 + q_3 + q_4$ (compare `wrist1_to_base_rotation` in [ur5e_kinematics.py](../../ros_workspace/src/robot_controller/robot_controller/ur5e_kinematic/ur5e_kinematics.py#L85-L94)):
$$\begin{bmatrix} v_{x,w1} \\ v_{y,w1} \end{bmatrix} = \begin{bmatrix} \cos\theta_{234} & \sin\theta_{234} \\ -\sin\theta_{234} & \cos\theta_{234} \end{bmatrix} \begin{bmatrix} v_{x,\text{sh}} \\ v_{z,\text{sh}} \end{bmatrix}$$

#### Step 3: Differentiating $(p_x, p_y)$ When $(q_2, q_3, q_4)$ Move
For a stationary target, $(p_x, p_y)$ sits in a frame (`wrist_1_link`) that is **translating** at $(v_{x,w1}, v_{y,w1})$ and **rotating** about $z_{w1}$ at total angular rate $\omega_{\text{total}} = \omega_{23} + \dot{q}_4$, where $\omega_{23} = \dot{q}_2 + \dot{q}_3$. By rigid-body relative velocity ($\dot{\mathbf{p}} = -\boldsymbol{\omega}\times\mathbf{p} - \mathbf{v}$):
$$\dot{p}_x = \omega_{\text{total}}\,p_y - v_{x,w1}, \qquad \dot{p}_y = -\omega_{\text{total}}\,p_x - v_{y,w1}$$

Now compute the time derivatives of the two angles in $e_{w1} = \psi(r) - \phi(p_x, p_y)$:
1. **Rate of target bearing angle:** In the forward-gazing half-plane ($p_x < 0$), $\phi = \operatorname{atan2}(-p_x, -p_y)$, whose derivative is:
   $$\dot{\phi} = \frac{p_y \dot{p}_x - p_x \dot{p}_y}{r^2} = \frac{p_y(\omega_{\text{total}} p_y - v_{x,w1}) - p_x(-\omega_{\text{total}} p_x - v_{y,w1})}{r^2} = \omega_{23} + \dot{q}_4 + \frac{p_x v_{y,w1} - p_y v_{x,w1}}{r^2}$$
   *(Notice how cleanly $p_x^2 + p_y^2 = r^2$ factors out $\omega_{\text{total}} = \omega_{23} + \dot{q}_4$!)*
2. **Rate of offset parallax angle $\psi = \arccos(d_0 / r)$:** Since $r\dot{r} = p_x\dot{p}_x + p_y\dot{p}_y = -(p_x v_{x,w1} + p_y v_{y,w1})$ (rotation does not change distance $r$!):
   $$\dot{\psi} = \frac{d_0}{r^2\sqrt{1 - (d_0/r)^2}}\frac{\dot{r}}{1} = -\frac{d_0}{r^2\sqrt{r^2 - d_0^2}}\big(p_x v_{x,w1} + p_y v_{y,w1}\big)$$

#### Step 4: Solve for $\dot{q}_{4,\text{ff}}$ (`wrist1_ff`) So That $\dot{e}_{w1} = \dot{\psi} - \dot{\phi} = 0$
Setting $\dot{\psi} - \dot{\phi} = 0$ (with $s_{p_x} = -1$ for $p_x < 0$, $+1$ for $p_x \ge 0$) immediately gives the exact kinematic feedforward velocity on lines 225–229:
$$\dot{q}_{4,\text{ff}} = \underbrace{-(\dot{q}_2 + \dot{q}_3)}_{\text{cancels forearm pitch tilt}} + \underbrace{\frac{-p_x v_{y,w1} + p_y v_{x,w1}}{r^2}}_{\text{cancels target elevation shift}} + \underbrace{s_{p_x}\frac{d_0}{r^2\sqrt{r^2 - d_0^2}}\big(p_x v_{x,w1} + p_y v_{y,w1}\big)}_{\text{cancels 9.97 cm wrist-offset parallax}}$$

Look at the right panel of Figure 3 above:
- The **orange dashed curve** ($-(\dot{q}_2 + \dot{q}_3)$, up to $+1.04\text{ rad/s}$) counter-rotates Wrist 1 by the exact opposite angle that Shoulder + Elbow tilt the forearm.
- The **purple dotted curve** (up to $+0.35\text{ rad/s}$) pitches Wrist 1 slightly further up as the arm inhales downward and slightly down as the arm rises, keeping the ray locked onto the target at distance $r$.
- **Adding `wrist1_ff` *after* `self.gaze_filter.filter(...).copy()` ([lines 304–305](../../ros_workspace/src/robot_controller/robot_controller/breathing_gazing/breathe_and_gazing.py#L304-L305)):** Because `wrist1_ff` is computed from smooth `Breather` commands (not noisy mocap finite differences!), bypassing `gaze_filter` avoids a 38 ms phase lag relative to `breathe_velocities`, dropping peak-to-peak Z gaze error from **28.0 cm** down to **`< 0.9 cm`** (left panel of Figure 3).

> [!IMPORTANT]
> Notice `.copy()` on `gazing_velocities = self.gaze_filter.filter(gazing_velocities).copy()` ([line 304](../../ros_workspace/src/robot_controller/robot_controller/breathing_gazing/breathe_and_gazing.py#L304)): in [control_and_filters.py](../../ros_workspace/src/robot_controller/robot_controller/utilities/control_and_filters.py#L48-L50), `LinearFilter.filter()` returns a direct reference to `self.filtered_value`. Mutating `gazing_velocities[1]` in place without `.copy()` would corrupt the filter's internal state and integrate `wrist1_ff` unboundedly!

---

## 7. Fix 4B: Continuous Soft Deadzones & Hemisphere-Aware Quaternion NLERP Smoothing

**File modified:** [breathe_and_gazing.py](../../ros_workspace/src/robot_controller/robot_controller/breathing_gazing/breathe_and_gazing.py#L62-L66), [lines 120–125](../../ros_workspace/src/robot_controller/robot_controller/breathing_gazing/breathe_and_gazing.py#L120-L125), [lines 365–396](../../ros_workspace/src/robot_controller/robot_controller/breathing_gazing/breathe_and_gazing.py#L365-L396)

### 1. Why Hard `±0.03 rad/s` Deadbands Caused PWM Chattering

In `master`, all four gaze joints (`waist`, `wrist1`, `wrist2`, `wrist3`) used a hard cutoff:
```python
# BEFORE:
elif abs(gazing_velocities[i]) < 0.03:
    gazing_velocities[i] = 0
```
Suppose breathing or slow human sway causes the target angle on `wrist3` or `waist` to drift at **$0.012\text{ rad/s}$**. With a hard cutoff at $0.03\text{ rad/s}$, **it is mathematically impossible for the controller to command $0.012\text{ rad/s}$**:
- The joint sits frozen at $0.00\text{ rad/s}$ while error builds up past the threshold ($0.03 / 4 = 0.0075\text{ rad}$).
- The next tick, velocity **jumps discontinuously** from $0.00$ to $0.03\text{ rad/s}$ ($15\text{ rad/s}^2$ raw impulse!).
- Moving at $0.03\text{ rad/s}$ (faster than the $0.012\text{ rad/s}$ drift!) immediately pulls the error back below $0.0075\text{ rad}$, snapping velocity back to $0.00$—repeating in a **Pulse-Width Modulation (PWM) limit cycle** over a hundred times every few seconds (red curve in Figure 4 right).

![Fix 4B Soft Deadzone Transfer Function and Wrist 3 Mocap Chatter Suppression](figures/fig4_deadband_chatter_and_tf_smoothing.png)

Replacing the hard cutoff with `_soft_deadzone_and_clamp` ([lines 120–125](../../ros_workspace/src/robot_controller/robot_controller/breathing_gazing/breathe_and_gazing.py#L120-L125)):
$$v_{\text{out}}(v) = \begin{cases} 0, & |v| \le d \\ \operatorname{clip}\!\big(\operatorname{sign}(v)\,(|v| - d),\; -v_{\max},\; +v_{\max}\big), & |v| > d \end{cases} \qquad (d = 0.03)$$
shifts the sloped lines inward to meet the horizontal axis continuously at $\pm 0.03$ (green curve in Figure 4 left):
- Now when $K_p e$ crosses $0.0301$, the commanded speed is **$0.0001\text{ rad/s}$**—and to track a $0.012\text{ rad/s}$ drift, the error simply settles smoothly at $K_p e = 0.042\text{ rad/s}$ ($v_{\text{out}} = 0.042 - 0.03 = 0.012\text{ rad/s}$) with **zero oscillation**!
- Inside $|v| \le 0.03$, `total_error[i]` is still zeroed so `while np.linalg.norm(total_error) > 0.01:` in [exp_src_optitrack.py](../../ros_workspace/src/robot_controller/robot_controller/experiment/exp_src_optitrack.py#L308) terminates identically.

### 2. Filtering 120 Hz TF Lookups at 500 Hz & Quaternion Hemisphere Alignment

`gaze_step()` queries `tfBuffer.lookup_transform(..., rclpy.time.Time())` at **500 Hz**, while OptiTrack publishes at ~100–120 Hz (`transform_controller` at 10 Hz, camera detector at 15 Hz). Between TF updates, `lookup_transform` returns the exact same pose for 4–50 ticks and then steps instantaneously:

1. **First-Sample-Seeded Position LPF ($\alpha = 0.04$, $f_c \approx 3.3\text{ Hz}$) ([lines 370–373](../../ros_workspace/src/robot_controller/robot_controller/breathing_gazing/breathe_and_gazing.py#L370-L373)):**
   Lowering `target_position_smoother` from $\alpha = 0.2$ ($16\text{ Hz}$) to $\alpha = 0.04$ ($3.3\text{ Hz}$) easily tracks real human head movement ($< 2\text{ Hz}$) while smoothing out 120 Hz mocap staircase steps. Seeding `set_value(target_position_raw)` on the first valid TF frame prevents the filter from ramping up from its default `[0, 0, 0]` floor origin when `set_breathing_gazing()` starts.

2. **Hemisphere-Aware Quaternion NLERP ($\alpha = 0.03$, $f_c \approx 2.4\text{ Hz}$) ([lines 378–396](../../ros_workspace/src/robot_controller/robot_controller/breathing_gazing/breathe_and_gazing.py#L378-L396)):**
   Previously, `target_orientation` had **no filter at all**, feeding raw mocap orientation noise straight into `wrist3 * 4`. However, you cannot blindly apply a standard vector `LinearFilter` to quaternions because of **quaternion double-cover on $S^3$**:
   - Every 3D rotation matrix $\mathbf{R} \in SO(3)$ corresponds to **two antipodal unit quaternions**, $\mathbf{q}$ and $-\mathbf{q}$ (rotating by angle $\theta$ around $\hat{\mathbf{u}}$ is identical to rotating by $2\pi - \theta$ around $-\hat{\mathbf{u}}$).
   - Near $\pm 180^\circ$ (such as `home_pos` where $q_6 = -\pi$!), sensor/conversion routines can flip sign between $\mathbf{q}$ and $-\mathbf{q}$ on consecutive frames. A naive linear average $0.03(-\mathbf{q}) + 0.97\mathbf{q}$ interpolates *through the origin* along the long $360^\circ$ path, causing a violent $360^\circ$ wrist spin!
   - **The Hemisphere Check:** Checking the 4D dot product:
     $$\text{if } \mathbf{q}_{\text{raw}} \cdot \mathbf{q}_{\text{filt}} < 0 \implies \mathbf{q}_{\text{raw}} \leftarrow -\mathbf{q}_{\text{raw}}$$
     projects $\mathbf{q}_{\text{raw}}$ onto the **same hemisphere** of the 4D unit sphere ($< 90^\circ$ geodesic distance), after which normalized linear interpolation (**NLERP**):
     $$\mathbf{q}_{\text{filt},k} = \frac{\alpha\,\mathbf{q}_{\text{raw}} + (1 - \alpha)\,\mathbf{q}_{\text{filt},k-1}}{\big\|\alpha\,\mathbf{q}_{\text{raw}} + (1 - \alpha)\,\mathbf{q}_{\text{filt},k-1}\big\|}$$
     is an exact, singularity-free first-order low-pass filter on $SO(3)$!

---

## 8. Before-vs-After Summary & Practical Tuning Reference

### Closed-Loop Simulation Benchmark (`"fast"` 2.0 s Breathing + 120 Hz Noisy Mocap Gazing)

| Metric | Before (`master` / unfixed fast) | After (Fixes 1–4) | Improvement |
| :--- | :---: | :---: | :---: |
| **`ur5e_kinematics` CPU time (`get_jacobian` + `inv_ee`)** | `0.496 ms` (~25% of 2 ms budget) | **`0.0056 ms`** (< 0.3% of budget) | **87.8x faster** |
| **Async Watchdog duplicate ZOH RTDE cycles** | `21.3%` of ticks ($\ddot{q}=0$ / $3\times$ spikes) | **`0%`** (event-driven callback) | **Eliminated** |
| **Shoulder RMS Joint Jerk** | `95.4 rad/s³` (raw) / `45.5 rad/s³` | **`5.6 rad/s³`** | **8x – 17x smoother** |
| **Elbow RMS Joint Jerk** | `67.0 rad/s³` (raw) / `59.5 rad/s³` | **`7.1 rad/s³`** | **8.4x – 9.5x smoother** |
| **Wrist 2 RMS Joint Jerk (mocap noise)** | `9.9 rad/s³` | **`0.11 rad/s³`** | **90x smoother** |
| **Wrist 3 RMS Joint Jerk (mocap noise)** | `108.6 rad/s³` (154 deadband flips) | **`1.56 rad/s³`** | **70x smoother** |
| **Z-Axis Gaze Peak-to-Peak Error at Target** | `28.0 cm` (~`23°` pitch lag) | **`0.91 cm`** (`< 0.8°`) | **30x more accurate** |

### Quick Tuning Cheat-Sheet

> [!TIP]
> If you ever want to adjust the feel of the robot for future experiments, these are the clean single-point knobs:
> - **Overall servo smoothness vs. crispness ([watchdog.py](../../ros_workspace/src/robot_controller/robot_controller/robot_control/watchdog.py#L87-L88)):**
>   - `self.vel_lpf_tau = 0.01` (`10 ms` $\approx 16\text{ Hz}$ cutoff). Raise to `0.015–0.020` for an even softer, cushioned feel; set to `0.0` for pure acceleration clamping with zero LPF lag.
>   - `self.max_joint_accel = np.array([5.0, 4.0, 4.0, 6.0, 6.0, 6.0])` ($\text{rad/s}^2$).
>   - Remember to set `self.log_joint_velocities = False` ([watchdog.py](../../ros_workspace/src/robot_controller/robot_controller/robot_control/watchdog.py#L183)) before multi-hour experiment sessions so log arrays do not accumulate in RAM.
> - **Breathing speed transitions & posture stiffness ([breathing_src.py](../../ros_workspace/src/robot_controller/robot_controller/breathing/breathing_src.py#L46-L53)):**
>   - `self.param_tau = 0.15` (`s`): how quickly breathing rate ramps when a participant walks closer/farther in `"adaptive"` mode.
>   - `self.correction_factor_x = 3.0`, `self.correction_factor_z = 1.5`: how briskly the arm returns to `[0.37, 0.33]` after handover/placing.
> - **Gaze responsiveness vs. sensor noise rejection ([breathe_and_gazing.py](../../ros_workspace/src/robot_controller/robot_controller/breathing_gazing/breathe_and_gazing.py#L62-L63), [line 121](../../ros_workspace/src/robot_controller/robot_controller/breathing_gazing/breathe_and_gazing.py#L121)):**
>   - `self.target_pos_alpha = 0.04`, `self.target_quat_alpha = 0.03`: raise slightly (e.g. `0.08`) if tracking very rapid head motions; lower (e.g. `0.02`) if using a noisier 15 Hz camera face detector (`detected_face`).
>   - `deadband = 0.03` in `_soft_deadzone_and_clamp`: size of the quiet zone when the head is completely still.
