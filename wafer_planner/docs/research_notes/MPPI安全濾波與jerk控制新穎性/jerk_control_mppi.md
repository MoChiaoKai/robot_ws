# Jerk-as-control MPPI: novelty of lifting accelerations into the state and sampling jerk

Thesis element under review: second-order unicycle (x, y, yaw, v, ω), with accelerations (a, α) moved into the state and MPPI sampling jerk (j_a, j_α) under a hard box bound (|j| ≤ 2 m/s³). Reported result: RMS jerk about 1.1 vs about 16 with acceleration-as-control, and 10–40% shorter duration than a Crocoddyl post-optimizer. Application: wafer-fab transport.

## Q1. SMPPI: verify the paper, and does it lift the input to its derivative?

### Takeaway
Yes. SMPPI is exactly an "input-lifting" MPPI: it samples the derivative of the action, integrates it into the action, treats the action as an augmented state, and adds an action-difference cost. The thesis applies the same mechanism one derivative order higher (accel → jerk), on a different robot and task. The bibliographic details in the brief were wrong: the authors are Kim, Park, Kwak, Bae, Lee, not "Kim, Hong, Kim".

### Cited Findings
- Title: "Smooth Model Predictive Path Integral Control without Smoothing". Authors: Taekyung Kim, Gyuhyun Park, Kiho Kwak, Jihwan Bae, Wonsuk Lee. Published in IEEE RA-L and presented at IROS 2022; arXiv:2112.09988 — [arXiv](https://arxiv.org/abs/2112.09988)
- Bibliographic data: IEEE RA-L vol. 7, no. 4, pp. 10406–10413, 2022 (as cited in π-MPPI's reference list). The MPPI-Generic paper cites the same volume and pages but gives the year as 2021, which is inconsistent with vol. 7 — [π-MPPI PDF](https://arxiv.org/pdf/2504.10962); [MPPI-Generic PDF](https://arxiv.org/pdf/2409.07563)
- Mechanism: "we suggest the lifting of the control variables as derivative actions". Noise is added to the derivative action, and the action is integrated as a_t = a_{t-1} + u_t·Δt. The action is treated as an augmented state, so the cost can penalize action changes without breaking MPPI's information-theoretic derivation. An action-smoothing cost Ω(A) = Σ (a_t − a_{t−1})ᵀ ω (a_t − a_{t−1}) is added — [arXiv HTML v8](https://arxiv.org/html/2112.09988v8)
- Bounds in the paper: box constraints are imposed by clamping the actions. For the derivative, the paper says only that "the variance of the injected noise is adjusted according to the physical limit of the input rate of change". No explicit clipping of the derivative is described — [arXiv HTML v8](https://arxiv.org/html/2112.09988v8)
- Experiments: pendulum swing-up and autonomous driving with neural-network dynamics. SMPPI outperforms MPPI baselines that use external smoothing filters — [arXiv](https://arxiv.org/abs/2112.09988)
- In the reference implementation (pytorch_mppi `SMPPI`), `u_min/u_max` bound the derivative (`_bound_d_action` clamps the sampled derivative) and separate `action_min/action_max` clamp the integrated action (`action_sequence += U * delta_t`). So a hard rate bound through control bounds already exists in open-source SMPPI — [pytorch_mppi mppi.py](https://github.com/UM-ARM-Lab/pytorch_mppi/blob/master/src/pytorch_mppi/mppi.py)

### Inferences
- If the thesis's base model is acceleration-controlled (a, α), then "accel in state + jerk as MPPI input + box clamp on jerk" is structurally SMPPI with action := acceleration and derivative := jerk. The lifting idea is not new.
- What is plausibly new is the application and the evidence. That covers a differential-drive / unicycle AMR rather than a pendulum or a car with neural dynamics, a physically meaningful jerk bound (comfort and payload limits in wafer transport), a quantitative RMS-jerk comparison against accel-as-control, and an end-to-end comparison against a gradient post-optimizer (Crocoddyl).

### Gaps
- I did not verify the published IEEE DOI page directly; the volume and pages come from two citing papers.

## Q2. KMPPI and pytorch_mppi smoothing options

### Takeaway
pytorch_mppi (UM-ARM-Lab) has offered SMPPI and KMPPI since v0.8.0 (Aug 2024). KMPPI smooths by sampling a few control knots and interpolating them with a time kernel. Neither method samples jerk on a second-order unicycle.

### Cited Findings
- README: "From version 0.8.0 onwards, you can use MPPI variants that smooth the control signal. We've implemented SMPPI as well our own kernel interpolation MPPI (KMPPI)". Increasing `lambda_` also smooths, but at the cost of optimality — [pytorch_mppi README](https://github.com/UM-ARM-Lab/pytorch_mppi)
- KMPPI samples `num_support_pts` control points and interpolates the rest of the horizon with a `TimeKernel` (e.g., RBF; a B-spline kernel gives B-spline smoothing). "The kernel is applied to the control signal, not the state signal." The README cites the RUMI paper (arXiv 2408.10450) as the reference until a dedicated KMPPI paper exists — [pytorch_mppi README](https://github.com/UM-ARM-Lab/pytorch_mppi); [RUMI arXiv](https://arxiv.org/abs/2408.10450)
- Related smoothing families: Spline-interpolated MPPI (arXiv 2404.10395), and LP-MPPI (arXiv 2503.11717), which low-pass filters the sampled perturbations and was tested on F1TENTH — [SCP-MPPI](https://arxiv.org/html/2404.10395v1); [LP-MPPI](https://arxiv.org/html/2503.11717v3)

### Inferences
- KMPPI, splines and LP filtering yield smooth controls but do not give a hard per-step bound on the derivative. Only lifting (SMPPI or the thesis) or projection (π-MPPI) gives a hard derivative bound.

### Gaps
- I did not read the KMPPI equations in RUMI in detail.

## Q3. MPPI-Generic and Nav2 MPPI: how do they handle smoothness?

### Takeaway
Nav2 MPPI uses a post-hoc Savitzky-Golay filter on the control sequence plus acceleration clamping on velocity commands; it has no jerk limit. MPPI-Generic (CUDA) includes Smooth-MPPI as one of its sampling distributions, so SMPPI-style lifting is already available in a GPU MPPI library.

### Cited Findings
- Nav2 `Optimizer` calls `utils::savitskyGolayFilter(control_sequence_, control_history_, settings_)` (9-point window). `applyControlSequenceConstraints()` clamps successive velocity commands by `ax_max·dt` and `az_max·dt` (`clampVelocityByAccel`). The controls are velocities (vx, vy, wz). The README's velocity/acceleration parameters include no jerk parameter — [Nav2 optimizer.cpp](https://github.com/ros-navigation/navigation2/blob/main/nav2_mppi_controller/src/optimizer.cpp); [utils.hpp](https://github.com/ros-navigation/navigation2/blob/main/nav2_mppi_controller/include/nav2_mppi_controller/tools/utils.hpp); [Nav2 MPPI README](https://github.com/ros-navigation/navigation2/blob/main/nav2_mppi_controller/README.md)
- π-MPPI explicitly describes the Savitzky-Golay approach (citing the Nav2-style smoothing) as "post-hoc smoothing … which fails to bound control derivatives" — [π-MPPI arXiv](https://arxiv.org/abs/2504.10962)
- MPPI-Generic: Vlahov, Gibson, Gandhi, Theodorou, "MPPI-Generic: A CUDA Library for Stochastic Trajectory Optimization", arXiv:2409.07563 (2024; v4 Feb 2026). "The current sampling distributions implemented are Gaussian, Colored Noise, Normal log-Normal (NLN) noise, and Smooth-MPPI [Kim et al.]" — [arXiv](https://arxiv.org/abs/2409.07563); [PDF](https://arxiv.org/pdf/2409.07563)

### Inferences
- Relative to Nav2, the thesis moves from velocity control with an acceleration clamp and a post-filter to jerk control with a hard jerk clamp. That is a meaningful practical difference for AMRs, but it is SMPPI-style lifting, not a new algorithm.
- Because MPPI-Generic already ships Smooth-MPPI on GPU, a "GPU jerk MPPI" claim is not novel by itself.

### Gaps
- I did not inspect MPPI-Generic's Smooth-MPPI source to see whether it clamps the derivative.

## Q4. The standard Δu / input-lifting formulation in MPC (citable source)

### Takeaway
Augmenting the state with the previous input and optimizing Δu (an embedded integrator) is textbook linear MPC. Cite L. Wang (2009), Springer, Ch. 1 "state-space models with embedded integrator"; Maciejowski (2002) is an alternative.

### Cited Findings
- L. Wang, *Model Predictive Control System Design and Implementation Using MATLAB*, Springer (Advances in Industrial Control), 2009, ISBN 978-1-84882-331-0 — [MathWorks book page](https://au.mathworks.com/support/books/book49024.html)
- A paper following Wang builds the augmented model from Δx_m and y, with input Δu, giving the augmented triplet (A, B, C), and cites Wang's book — [Essahafi, arXiv 1404.1498](https://arxiv.org/pdf/1404.1498)
- Di Ruscio (2013) describes the common practice of "augmenting the plant model with an integrator u_k = u_{k−1} + Δu_k" for integral action — [MIC 2013](https://www.mic-journal.no/PDF/2013/MIC-2013-3-2.pdf)
- π-MPPI calls SMPPI "artificially increasing the degree of the system": MPPI is performed in the space of control derivatives, with the controls as extra states — [π-MPPI PDF](https://arxiv.org/pdf/2504.10962)

### Inferences
- The thesis should present jerk-as-control as an instance of this standard input-lifting / integrator-augmentation idea, used inside MPPI as in SMPPI.

### Gaps
- I could not open Springer to confirm the exact section title in Wang's Ch. 1 ("State-space Models with Embedded Integrator" is from memory). Maciejowski, *Predictive Control with Constraints* (Prentice Hall, 2002), is also commonly cited for the Δu formulation; I did not verify it here.

## Q5. Jerk as the control input in (non-MPPI) MPC/planning for mobile robots and transport

### Takeaway
Jerk input with acceleration in the state is an established MPC modeling choice. The closest analog is Heins & Schoellig (RA-L 2023), which uses jerk-input MPC for an object-transporting mobile manipulator. Minimum-jerk velocity planning for mobile robots is also established. I found no AGV/AMR MPPI using jerk input.

### Cited Findings
- Heins & Schoellig, "Keep it Upright: Model Predictive Control for Nonprehensile Object Transportation with Obstacle Avoidance on a Mobile Manipulator", IEEE RA-L 2023 (DOI 10.1109/LRA.2023.3324520). The state is x = [q, v, v̇] and "we include acceleration in the state and take the input u to be jerk, which ensures a continuous acceleration profile". The input is double-integrated to velocity commands. The solver is gradient-based (SQP) NMPC, not sampling — [arXiv 2305.17484](https://arxiv.org/abs/2305.17484)
- "Minimum-Jerk Velocity Planning for Mobile Robot Applications", IEEE T-RO (2013), DOI 10.1109/TRO.2013.2262744. It plans velocity under velocity/acceleration bounds and minimizes maximum jerk — [ACM DL entry](https://dl.acm.org/doi/abs/10.1109/TRO.2013.2262744). The authors are not verified here (believed to be Lepetič/Lini et al. — uncertain).
- "Time-Optimal Path Tracking for Jerk Controlled Robots" treats jerk as the control input. It notes that bounding only the input change leaves acceleration piecewise constant, with theoretically infinite jerk — [ResearchGate](https://www.researchgate.net/publication/334617431_Time-Optimal_Path_Tracking_for_Jerk_Controlled_Robots). Authors and venue are not verified (believed to be Kaserer, Gattringer, Müller, RA-L 2019 — uncertain).

### Inferences
- "Jerk as input with accel in state" for transport tasks is established in gradient MPC (Heins & Schoellig). The thesis's difference is the sampling-based solver (MPPI) with a hard jerk clamp, plus the comparison against a gradient post-optimizer.

### Gaps
- I did not find a wafer-fab / OHT / AMR-specific jerk-input MPC paper in this pass. Domain papers likely exist (OHT jerk-limited speed profiles), but I did not verify any.

## Q6. MPPI work explicitly enforcing hard jerk / control-derivative limits

### Takeaway
π-MPPI (RA-L 2025) is the closest. It enforces hard bounds on control magnitude and higher-order derivatives in MPPI via a QP projection filter, on fixed-wing UAVs. SMPPI, especially the pytorch_mppi implementation, gives hard rate bounds by clamping the lifted input. I found no MPPI paper that explicitly frames the sampled variable as jerk for a differential-drive AMR.

### Cited Findings
- π-MPPI: Andrejev, Manoharan, Unt, Singh (Univ. of Tartu), "π-MPPI: A Projection-based Model Predictive Path Integral Scheme for Smooth Optimal Control of Fixed-Wing Aerial Vehicles", arXiv 2504.10962. The arXiv page says it was submitted to and published in IEEE RA-L (2025). A projection filter π (a QP solved with a neural-accelerated custom optimizer) "minimally correct[s] control samples, ensuring bounds on control magnitude and higher-order derivatives". The paper critiques SMPPI's lifting for the cost-tuning difficulty it introduces. Code: github.com/edvinmandrejev/Pi-MPPI — [arXiv](https://arxiv.org/abs/2504.10962)
- 4WIDS switching-sampling-space MPPI (Aoki, Honda, Okuda, Suzuki, arXiv 2409.08648, 2024) switches among multiple sampling spaces online. Its abstract does not mention jerk — [arXiv](https://arxiv.org/abs/2409.08648)
- MPPI-IPDDP (arXiv 2208.02439) uses MPPI for a coarse trajectory and IPDDP for smooth refinement of mobile-robot trajectories. This hybrid sampling→gradient pipeline is related to the thesis's Crocoddyl baseline — [arXiv](https://arxiv.org/html/2208.02439v2)

### Inferences
- Suggested classification: **Apply** (or at most "Revise/adapt"), not Contribution. The mechanism is SMPPI input lifting (plus the classic Δu augmentation), applied one order higher on a second-order unicycle. Hard derivative bounds in MPPI already exist (SMPPI clamp in pytorch_mppi; π-MPPI projection).
- What can be claimed as the thesis's own contribution is the empirical part: (1) quantified RMS-jerk reduction (about 16 → about 1.1) versus accel-as-control under the same MPPI; (2) jerk-feasible-by-construction output removes the need for a gradient post-optimizer, with 10–40% shorter duration than Crocoddyl post-optimization; (3) the integration in a wafer-fab transport pipeline.
- Do not claim: "first MPPI with jerk/rate control", "novel input lifting", "first hard jerk limit in MPPI", or that post-hoc smoothing (SG) cannot be bounded "in any prior MPPI". π-MPPI already makes that critique and solves it differently.
- A fair comparison would include SMPPI (action = accel) and/or Nav2-style SG smoothing as baselines; the current comparison is against accel-as-control MPPI only.

### Gaps
- Searches for "MPPI jerk" returned no AMR-specific work, but there are many 2025–2026 MPPI variants and coverage is not exhaustive. A Google Scholar sweep for "MPPI jerk" / "jerk-constrained sampling MPC" is advisable before submission.
