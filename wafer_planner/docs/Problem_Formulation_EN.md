# Chapter 3: System Modeling and Problem Formulation

This chapter establishes a rigorous mathematical and physical foundation for this thesis. Focusing on a differential-drive Autonomous Mobile Robot (AMR), this chapter first introduces the research scope from an academic perspective, providing both an intuitive and formal description of the core problem. It systematically derives the second-order state transition equations, actuator performance bounds, anti-slip dynamic conditions, and geometric collision-free spaces. Finally, the overall planning goal is formulated into a continuous-time Constrained Optimal Control Problem (OCP) characterized by an enforced zero-terminal-velocity condition.

---

## 3.1 Problem Overview and Scope

### 3.1.1 Scope in Current Literature

In the field of autonomous mobile robot motion planning, conventional literature (e.g., standard A*, RRT*, or Dynamic Window Approach [DWA]) often simplifies the vehicle into a point-mass or a first-order kinematic unicycle model operating on a 2D plane, targeting shortest geometric path length or angular steerability. Under such simplified formulations, existing studies focus primarily on geometric obstacle avoidance, frequently neglecting actuator jerk impacts, high-speed lateral slip limits, and the critical requirement of precise zero-velocity terminal stopping.

### 3.1.2 Intuitive Problem Statement

In intuitive terms, this research addresses the following challenge: to command a differential-drive mobile robot—possessing physical inertia and second-order dynamic constraints—to navigate through a complex environment of arbitrary geometric obstacles, reaching the goal pose along a smooth, comfortable, and time-optimal trajectory, while guaranteeing zero lateral skidding and zero collisions during high-speed aggressive maneuvers, and terminating precisely at rest without overshooting the destination.

### 3.1.3 Key Differences and Gaps

Compared with prevailing formulations in the literature, this thesis introduces three fundamental distinctions:

1. **Control Dimension Elevated from Velocity to Acceleration**: While conventional approaches directly command velocity $\mathbf{u} = [v, \omega]^T$ (which often induces discontinuous step jumps), this work elevates the control input to acceleration $\mathbf{u} = [a, \alpha]^T$, enforcing strict second-order trajectory continuity ($C^2$ smoothness).
2. **Dynamic Lateral Slip Prevention via Tire Friction Limits**: Classical planners only impose decoupled scalar limits on linear and angular velocities. In contrast, this research derives a hyperbolic coupled velocity-angular velocity boundary from the lateral tire friction limit to actively prevent skidding during high-speed cornering.
3. **Strict Zero-Velocity Terminal Rest Enforced**: Standard planning models constrain only terminal geometric coordinates $(p_x, p_y, \theta)$ while ignoring terminal velocities. This research strictly enforces vanishing terminal linear and angular velocities, eliminating overshoot risks.

The primary mathematical symbols and physical quantities utilized throughout this chapter are summarized in Table 3.1.

Table 3.1: Nomenclature and Mathematical Definitions

| Category             | Symbol                                | Physical Definition                                            | Unit                    |
| :------------------- | :------------------------------------ | :------------------------------------------------------------- | :---------------------- |
| **State Variables**  | $\mathbf{x}(t)$                       | 5D system state vector $[p_x, p_y, \theta, v, \omega]^T$       | -                       |
|                      | $p_x(t), p_y(t)$                      | Planar coordinates in the global inertial frame                | $\text{m}$              |
|                      | $\theta(t)$                           | Vehicle heading angle relative to the global x-axis            | $\text{rad}$            |
|                      | $v(t)$                                | Longitudinal linear velocity in the body-fixed frame           | $\text{m/s}$            |
|                      | $\omega(t)$                           | Rotational angular velocity                                    | $\text{rad/s}$          |
| **Control Inputs**   | $\mathbf{u}(t)$                       | 2D acceleration control vector $[a, \alpha]^T$                 | -                       |
|                      | $a(t)$                                | Longitudinal linear acceleration                               | $\text{m/s}^2$          |
|                      | $\alpha(t)$                           | Rotational angular acceleration                                | $\text{rad/s}^2$        |
| **Physical Geometry**| $L, W$                                | Outer bounding length and wheel track width                    | $\text{m}$              |
|                      | $m$                                   | Total vehicle mass                                             | $\text{kg}$             |
|                      | $\mu$                                 | Lateral tire-ground friction coefficient                       | -                       |
|                      | $g$                                   | Standard gravitational acceleration ($9.81$)                   | $\text{m/s}^2$          |
|                      | $\mathcal{W}_{\text{obs}}$            | Obstacle occupied region within the 2D workspace               | -                       |
|                      | $d_{\text{safe}}$                     | Minimum safety margin to obstacle boundaries                   | $\text{m}$              |

---

## 3.2 System State Transition and Kinematics

This research models the differential-drive AMR as a continuous controlled dynamic system. Given the system state $\mathbf{x}(t)$ and control input vector $\mathbf{u}(t)$ at time $t \in [0, T]$, the continuous-time State Transition Equation is defined as:

$$
\dot{\mathbf{x}}(t) = \mathbf{f}(\mathbf{x}(t), \mathbf{u}(t)) \tag{3.1}
$$

where $\mathbf{f}: \mathcal{X} \times \mathcal{U} \to \mathbb{R}^5$ denotes the nonlinear dynamic state transition mapping. In the discrete graph search of the planning algorithm, (3.1) is discretized into $\mathbf{x}_{k+1} = \mathbf{f}_d(\mathbf{x}_k, \mathbf{u}_k, \Delta t)$ via numerical integration.

### 3.2.1 Control and State Space Definition

To eliminate torque spikes and discontinuous velocity jumps in the actuators, this research defines the control vector $\mathbf{u}(t)$ at the second-order acceleration level:

$$
\mathbf{u}(t) = \begin{bmatrix} a(t) \\ \alpha(t) \end{bmatrix} \in \mathcal{U} \subset \mathbb{R}^2 \tag{3.2}
$$

In (3.2), $a(t) \in \mathbb{R}$ represents the longitudinal linear acceleration, $\alpha(t) \in \mathbb{R}$ represents the rotational angular acceleration, and $\mathcal{U}$ is the compact admissible control space.

To comprehensively capture the dynamic evolution of the second-order system, the state vector is augmented with velocity states, forming a **5-Dimensional Continuous State Space (5D State Space)** $\mathcal{X}$:

$$
\mathbf{x}(t) = \begin{bmatrix} p_x(t) \\ p_y(t) \\ \theta(t) \\ v(t) \\ \omega(t) \end{bmatrix} \in \mathcal{X} \subset \mathbb{R}^5 \tag{3.3}
$$

In (3.3), $(p_x, p_y) \in \mathbb{R}^2$ denotes the planar position of the vehicle geometric centroid in the inertial frame, $\theta \in [-\pi, \pi)$ is the vehicle heading angle, $v \in \mathbb{R}$ denotes the instantaneous linear speed, and $\omega \in \mathbb{R}$ represents the angular velocity.

### 3.2.2 State Transition Function and Non-holonomic Constraints

The differential chassis utilizes independently driven left and right wheels. Under the ideal kinematic assumption of pure rolling without lateral tire slip, the lateral velocity perpendicular to the heading direction is identically zero, satisfying the Pfaffian non-holonomic constraint:

$$
-\dot{p}_x(t) \sin\theta(t) + \dot{p}_y(t) \cos\theta(t) = 0 \tag{3.4}
$$

Integrating the non-holonomic constraint in (3.4) with the second-order acceleration control in (3.2), the complete continuous-time state transition equation $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, \mathbf{u})$ in (3.1) is explicitly expanded into the following system of five first-order differential equations:

$$
\dot{\mathbf{x}}(t) = \begin{bmatrix}
\dot{p}_x(t) \\
\dot{p}_y(t) \\
\dot{\theta}(t) \\
\dot{v}(t) \\
\dot{\omega}(t)
\end{bmatrix} = \mathbf{f}(\mathbf{x}(t), \mathbf{u}(t)) = \begin{bmatrix}
v(t) \cos\theta(t) \\
v(t) \sin\theta(t) \\
\omega(t) \\
a(t) \\
\alpha(t)
\end{bmatrix} \tag{3.5}
$$

Equation (3.5) intrinsically guarantees that planned geometric paths exhibit second-derivative continuity ($C^2$ smoothness) across the temporal domain.

---

## 3.3 System Bounds and Physical Safety Constraints

During physical navigation, state trajectories and control commands must strictly comply with hardware actuator bounds and dynamic stability criteria.

### 3.3.1 Actuator Performance Bounds

Constrained by the peak output torque of onboard drive motors, gearbox reduction ratios, and maximum battery discharge rates, saturation bounds exist on both control accelerations and operational speeds:

$$
\mathcal{U} = \left\{ \mathbf{u} = \begin{bmatrix} a \\ \alpha \end{bmatrix} \;\middle|\; -a_{\max} \le a \le a_{\max}, \; -\alpha_{\max} \le \alpha \le \alpha_{\max} \right\} \tag{3.6}
$$

$$
\mathcal{X}_{\text{bound}} = \left\{ \mathbf{x} \in \mathcal{X} \;\middle|\; v_{\min} \le v \le v_{\max}, \; -\omega_{\max} \le \omega \le \omega_{\max} \right\} \tag{3.7}
$$

In (3.6), $a_{\max} > 0$ and $\alpha_{\max} > 0$ denote the maximum permissible linear and angular accelerations, respectively. In (3.7), $v_{\min} < 0$ defines the maximum reverse driving velocity, $v_{\max} > 0$ limits the forward cruising speed, and $\omega_{\max} > 0$ bounds the rotational angular velocity.

### 3.3.2 Lateral Slip Prevention during Cornering

When a differential-drive mobile robot traverses a curve at elevated speed, the centripetal force required at the center of gravity must be supplied by lateral tire-ground friction. If the required force exceeds the maximum static friction the tires can provide, the vehicle skids laterally, causing the executed trajectory to deviate from the plan and potentially collide.

Let the total vehicle mass be $m$, the lateral tire-ground friction coefficient be $\mu$, and the gravitational acceleration be $g$. When the robot negotiates a curve with instantaneous linear speed $v$ and angular velocity $\omega$, the centripetal acceleration $a_c$ at the center of gravity is:

$$
a_c(t) = |v(t) \cdot \omega(t)| \tag{3.8}
$$

The lateral centripetal force required to sustain this motion is:

$$
F_c(t) = m a_c(t) = m |v(t) \cdot \omega(t)| \tag{3.9}
$$

Under the Coulomb friction model, the maximum lateral friction force is proportional to the normal force:

$$
F_{f,\max} = \mu N \tag{3.10}
$$

On a planar surface (Assumption 1 in Section 3.6.3), the normal force equals the vehicle weight:

$$
N = m g \tag{3.11}
$$

To prevent lateral wheel slip, the required centripetal force must not exceed the maximum friction force, i.e., (3.9) must remain less than or equal to (3.10):

$$
m |v(t) \cdot \omega(t)| \le \mu m g \tag{3.12}
$$

Cancelling the mass $m$ yields the critical centripetal acceleration limit $a_{c,\max}$:

$$
a_c(t) = |v(t) \cdot \omega(t)| \le a_{c,\max} \triangleq \mu g \tag{3.13}
$$

Equation (3.13) reveals a hyperbolic coupling between linear speed and angular velocity. Combining (3.7) with (3.13), the set of physically valid, slip-safe states is formalized as:

$$
\mathcal{X}_{\text{valid}} = \left\{ \mathbf{x} \in \mathcal{X}_{\text{bound}} \;\middle|\; |v \cdot \omega| \le \mu g \right\} \tag{3.14}
$$

**Remark 3.1 (Slip precedes rollover)**: A lateral moment balance gives the rollover threshold (with $h_{\text{cg}}$ the center-of-gravity height) $a_c \le g \cdot W / (2 h_{\text{cg}})$. Whenever $\mu < W / (2 h_{\text{cg}})$, lateral slip occurs before rollover, so the slip constraint (3.13) is the binding one. For the Clearpath Jackal ($W = 0.43\,\text{m}$, $h_{\text{cg}} \approx 0.125\,\text{m}$), the rollover threshold is about $16.9\,\text{m/s}^2$, which exceeds the largest $|v \omega| = v_{\max}\omega_{\max} = 8.0\,\text{m/s}^2$ permitted by the velocity bounds; rollover can therefore never occur on this platform. With $\mu = 0.6$, by contrast, $\mu g \approx 5.89\,\text{m/s}^2 < 8.0\,\text{m/s}^2$, so the slip constraint does trim the feasible state space. The value of $\mu$ will be measured on the test surface or chosen conservatively in Chapter 5.

---

## 3.4 Footprint Representation and Collision-Free Space

### 3.4.1 Robot Footprint Representation

Physical mobile robots possess non-negligible spatial dimensions and cannot be abstracted as dimensionless points. In the 2D planar workspace, the outer geometric perimeter of the robot chassis is conservatively enveloped by a bounding rectangle of length $L$ and width $W$. In the body-fixed coordinate frame $\{B\}$ centered at the chassis geometric centroid, the occupied point set $\mathcal{A}_B$ is defined as:

$$
\mathcal{A}_B = \left\{ \begin{bmatrix} q_x \\ q_y \end{bmatrix} \in \mathbb{R}^2 \;\middle|\; -\frac{L}{2} \le q_x \le \frac{L}{2}, \; -\frac{W}{2} \le q_y \le \frac{W}{2} \right\} \tag{3.15}
$$

When the robot occupies global configuration $\mathbf{x} = [p_x, p_y, \theta, v, \omega]^T$, its physical footprint $\mathcal{A}(\mathbf{x}) \subset \mathcal{W}$ in workspace $\mathcal{W} \subset \mathbb{R}^2$ is mapped via a special Euclidean group $\mathrm{SE}(2)$ rigid-body transformation:

$$
\mathcal{A}(\mathbf{x}) = \left\{ \begin{bmatrix} p_x \\ p_y \end{bmatrix} + \mathbf{R}(\theta) \mathbf{q} \;\middle|\; \mathbf{q} \in \mathcal{A}_B \right\}, \quad \mathbf{R}(\theta) = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix} \tag{3.16}
$$

### 3.4.2 Geometric Collision-Free Formulation

Let $\mathcal{W}_{\text{obs}} \subset \mathcal{W}$ denote the static obstacle region within the 2D workspace $\mathcal{W} \subset \mathbb{R}^2$, and let the passable free space be denoted as $\mathcal{W}_{\text{free}} = \mathcal{W} \setminus \mathcal{W}_{\text{obs}}$. The fundamental geometric requirement for configuration $\mathbf{x}$ to be collision-free is that the vehicle footprint does not intersect the obstacle set:

$$
\mathcal{A}(\mathbf{x}) \cap \mathcal{W}_{\text{obs}} = \emptyset \tag{3.17}
$$

To provide a sufficient safety margin against tracking errors and sensor uncertainties, the Euclidean set distance between the robot footprint $\mathcal{A}(\mathbf{x})$ and the obstacle set $\mathcal{W}_{\text{obs}}$ is defined as:

$$
\operatorname{dist}(\mathcal{A}(\mathbf{x}), \mathcal{W}_{\text{obs}}) \triangleq \min_{\mathbf{q} \in \mathcal{A}(\mathbf{x}), \, \mathbf{p}_{\text{obs}} \in \mathcal{W}_{\text{obs}}} \|\mathbf{q} - \mathbf{p}_{\text{obs}}\|_2 \tag{3.18}
$$

Given a prescribed safety margin $d_{\text{safe}} \ge 0$, the necessary and sufficient condition for collision-free navigation is that (3.18) strictly exceeds this margin:

$$
\operatorname{dist}(\mathcal{A}(\mathbf{x}), \mathcal{W}_{\text{obs}}) > d_{\text{safe}} \tag{3.19}
$$

Accordingly, combining (3.14) and (3.19), the collision-free valid state space $\mathcal{X}_{\text{free}}$ is defined as:

$$
\mathcal{X}_{\text{free}} = \left\{ \mathbf{x} \in \mathcal{X}_{\text{valid}} \;\middle|\; \operatorname{dist}(\mathcal{A}(\mathbf{x}), \mathcal{W}_{\text{obs}}) > d_{\text{safe}} \right\} \tag{3.20}
$$

**Remark 3.2**: Equations (3.18) and (3.19) establish a continuous-space geometric model. Directly computing minimum Euclidean distances between arbitrary polygonal obstacles and moving bounding boxes incurs high computational overhead. To address this in real time, Chapter 4 introduces a parallel evaluation framework utilizing discrete Signed Distance Fields (SDF) and GPU texture caching to achieve $O(1)$ constant-time collision queries.

---

## 3.5 Constrained Optimal Control Problem with Zero Terminal Velocity

### 3.5.1 Boundary Conditions

In autonomous navigation tasks, the robot departs from an initial configuration and, upon arriving at the destination, must halt precisely at the target pose without residual velocity overshooting the goal.

1. **Initial Boundary Condition**:

$$
\mathbf{x}(0) = \mathbf{x}_{\text{start}} = \begin{bmatrix} p_{x,0} \\ p_{y,0} \\ \theta_0 \\ v_0 \\ \omega_0 \end{bmatrix} \in \mathcal{X}_{\text{free}} \tag{3.21}
$$

2. **Terminal State Set (Enforced Complete Rest)**: Given target planar position $\mathbf{p}_{\text{goal}} = [p_{x,g}, p_{y,g}]^T$ and desired heading $\theta_{\text{goal}}$, the admissible goal region $\mathcal{X}_{\text{goal}} \subset \mathcal{X}_{\text{free}}$ is formalized as:

$$
\mathcal{X}_{\text{goal}} = \left\{ \mathbf{x} \in \mathcal{X}_{\text{free}} \;\middle|\; \begin{aligned}
&\| \begin{bmatrix} p_x \\ p_y \end{bmatrix} - \mathbf{p}_{\text{goal}} \|_2 \le \epsilon_p, \\
&|\mathrm{wrap}(\theta - \theta_{\text{goal}})| \le \epsilon_\theta, \\
&v = 0, \\
&\omega = 0
\end{aligned} \right\} \tag{3.22}
$$

In (3.22), $\epsilon_p > 0$ and $\epsilon_\theta > 0$ represent user-defined position and orientation tolerances, and $\mathrm{wrap}(\cdot) \in [-\pi, \pi)$ maps angular differences to the primary branch. Crucially, (3.22) forces both linear velocity and angular velocity to vanish completely at the terminal time.

### 3.5.2 Cost Functional

The objective of the trajectory planner is to systematically balance **travel time (Time Optimality)**, **control effort (Energy Efficiency)**, and **motion smoothness (Jerk Penalty)**. The cost functional is formulated as:

$$
J(\mathbf{x}(\cdot), \mathbf{u}(\cdot), T) = \int_0^T \mathcal{L}(\mathbf{x}(t), \mathbf{u}(t), \dot{\mathbf{u}}(t)) \, dt \tag{3.23}
$$

where running cost function $\mathcal{L}$ is defined as:

$$
\mathcal{L}(\mathbf{x}(t), \mathbf{u}(t), \dot{\mathbf{u}}(t)) = w_t + \mathbf{u}(t)^T \mathbf{R} \mathbf{u}(t) + w_{\text{jerk}} \|\dot{\mathbf{u}}(t)\|^2 \tag{3.24}
$$

The terms in (3.24) are specified as follows:

* $w_t > 0$ is a positive time weight, incentivizing fast mission completion;
* $\mathbf{u}(t)^T \mathbf{R} \mathbf{u}(t) = r_a a(t)^2 + r_\alpha \alpha(t)^2$ represents quadratic control effort penalties ($r_a, r_\alpha > 0$), curbing excessive acceleration commands;
* $w_{\text{jerk}} \|\dot{\mathbf{u}}(t)\|^2 = w_{\text{jerk}} (\dot{a}(t)^2 + \dot{\alpha}(t)^2)$ penalizes control jerk ($w_{\text{jerk}} \ge 0$), eliminating abrupt torque spikes and ensuring mechanical smoothness.

### 3.5.3 Overall Constrained OCP Formulation

Synthesizing (3.5), (3.6), (3.7), (3.13), (3.19), (3.21), (3.22), (3.23), and (3.24), the high-dimensional non-convex optimal trajectory planning problem investigated in this research is formalized as the following continuous-time Constrained Optimal Control Problem:

$$
\min_{\mathbf{u}(\cdot), T} \quad J = \int_0^T \left[ w_t + r_a a(t)^2 + r_\alpha \alpha(t)^2 + w_{\text{jerk}} \left( \dot{a}(t)^2 + \dot{\alpha}(t)^2 \right) \right] dt \tag{3.25}
$$

$$
\text{subject to:} \quad \begin{cases}
\mathbf{x}(0) = \mathbf{x}_{\text{start}}, & \text{(Initial boundary condition, see (3.21))} \\
\mathbf{x}(T) \in \mathcal{X}_{\text{goal}} \quad (v(T) = 0, \; \omega(T) = 0), & \text{(Terminal zero-velocity condition, see (3.22))} \\
\dot{\mathbf{x}}(t) = \mathbf{f}(\mathbf{x}(t), \mathbf{u}(t)), \quad \forall t \in [0, T], & \text{(Second-order state transition equations, see (3.5))} \\
\operatorname{dist}(\mathcal{A}(\mathbf{x}(t)), \mathcal{W}_{\text{obs}}) > d_{\text{safe}}, \quad \forall t \in [0, T], & \text{(Geometric collision-free condition, see (3.19))} \\
-a_{\max} \le a(t) \le a_{\max}, \quad \forall t \in [0, T], & \text{(Longitudinal acceleration bounds, see (3.6))} \\
-\alpha_{\max} \le \alpha(t) \le \alpha_{\max}, \quad \forall t \in [0, T], & \text{(Rotational acceleration bounds, see (3.6))} \\
v_{\min} \le v(t) \le v_{\max}, \quad \forall t \in [0, T], & \text{(Longitudinal speed envelope, see (3.7))} \\
-\omega_{\max} \le \omega(t) \le \omega_{\max}, \quad \forall t \in [0, T], & \text{(Angular velocity bounds, see (3.7))} \\
|v(t) \cdot \omega(t)| \le \mu g, \quad \forall t \in [0, T]. & \text{(Dynamic lateral anti-slip constraint, see (3.13))}
\end{cases} \tag{3.26}
$$

---

## 3.6 Model Characteristics, Limitations, and Assumptions

### 3.6.1 Strengths and Weaknesses of the Model

**Strengths (Pros)**:

1. **High Physical Fidelity**: By constructing a second-order 5D state space driven by acceleration control, planned trajectories inherently exhibit $C^2$ continuity, eliminating sudden velocity step discontinuities.
2. **Built-in Active Dynamic Safety**: Embedding friction-based centripetal acceleration limits directly into the optimization problem simultaneously ensures vehicle stability and collision avoidance during high-speed aggressive maneuvers.
3. **Guaranteed Terminal Zero-Velocity Stop**: Equation (3.22) forces both linear and angular velocities to vanish at the goal, resolving the chronic problem where traditional planners overshoot targets due to residual momentum.
4. **Massive Hardware Parallelism Compatibility**: All constraints in (3.26) can be evaluated point-wise and independently, naturally mapping to GPU Single Instruction Multiple Threads (SIMT) parallel architectures.

**Weaknesses (Cons)**:

1. **Curse of Dimensionality**: Expanding the state space to 5D causes the search volume to expand exponentially, imposing prohibitive computational latency on conventional serial CPU search algorithms.
2. **Kinodynamic Non-convexity**: Non-holonomic differential equality constraints and hyperbolic slip envelopes render the admissible state space highly non-convex, predisposing naive numerical optimizers to sub-optimal local traps.

### 3.6.2 Model Limitations

1. **Dependency on Motion Primitive Resolution**: This research subsequently discretizes (3.26) using a library of precomputed motion primitives. The richness and completeness of the planned trajectory are inherently bounded by the sampling diversity of this offline library.
2. **Omission of Microscopic Tire Slip Dynamics**: The model assumes ideal rolling without lateral tire slip, omitting non-linear tire friction ellipse dynamics. On icy or muddy surfaces with low friction coefficients, minor model mismatch may occur during trajectory tracking.

### 3.6.3 Fundamental Assumptions

To ensure theoretical tractability and numerical solvability, this research adopts four well-grounded engineering assumptions:

1. **Planar Surface Assumption**: The robot maneuvers on a flat 2D ground plane; pitch and roll degrees of freedom are neglected, and the gravity vector remains strictly normal to the surface.
2. **Pure Rolling without Lateral Slip**: Provided (3.13) holds, terrain friction suffices to uphold the Pfaffian non-holonomic constraint in (3.4) without gross wheel skidding.
3. **Rigid Body Mechanics**: The robot chassis and payload are treated as an unyielding rigid body, neglecting minute suspension deflections.
4. **Known Static Map**: Obstacles in the workspace are assumed known and static during each planning cycle.

### 3.6.4 Chapter Summary

This chapter has formulated a rigorous second-order 5D state transition model for differential-drive AMRs. By integrating friction-based lateral slip limits, geometric collision clearance, and an enforced zero-terminal-velocity boundary condition, a complete Constrained Optimal Control Problem (OCP) has been established in (3.25) and (3.26).

Because (3.26) exhibits high dimensionality, non-holonomic differential constraints, and non-convex geometric obstacles, classical CPU-based methods fail to achieve real-time convergence. Chapter 4 will introduce an end-to-end parallel motion planning algorithm tailored for GPU architectures, and will detail an efficient collision evaluation mechanism leveraging GPU texture caching and discrete Signed Distance Fields (SDF) to achieve millisecond-level solving speeds.
