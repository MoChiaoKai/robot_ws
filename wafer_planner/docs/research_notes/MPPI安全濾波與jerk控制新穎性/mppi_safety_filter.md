# MPPI safety filters, braking-lookahead, and output verification: prior work and novelty assessment

Thesis element under review (jerk-controlled diff-drive robot):
(1) Braking-lookahead safety filter inside the MPPI dynamics. It predicts v_stop = v + a|a|/(2J) and ω_stop. If no-reverse (v_stop < 0) or lateral slip (max(|v|,|v_stop|)·|ω_stop| > 0.98 μg) would be violated, it overrides jerk toward braking, so jerk limits are kept.
(2) Exact continuous collision verification of the output: a rotated-rectangle vs AABB SAT test every 1 cm. On failure it retries with a larger margin, else reports failure. It never outputs an unverified trajectory.
Result: 97/97 OK, vs 50–77% of DB-A* + Crocoddyl trajectories violating at least one constraint, all collisions occurring between waypoints.

---

## Q1: Closest prior work for element (1): safety filters / CBFs inside MPPI, and braking-based safety

### Takeaway
"Embed a safety filter inside MPPI rollouts so every sample is safe" is established. GS-MPPI (2024/25) does it with a closed-form CBF law inside the dynamics; Shield-MPPI and BR-MPPI use DCBFs. "Predict the state after a maximal braking maneuver and intervene/keep it feasible" is a classic pattern (braking ICS, RSS, RTD fail-safe braking, Pek & Althoff fail-safe trajectories, Schouwenaars loiter backup, gatekeeper / backup CBF / MPS). I found no paper with the specific combination: a closed-form, jerk-limited stop-state predictor (v_stop = v + a|a|/(2J)) used as an in-rollout filter for no-reverse and lateral slip (|v·ω| ≤ μg) constraints in MPPI. That specific combination is at most an engineering contribution ("Revise"), not a conceptual one.

### Cited Findings
**MPPI + CBF / safe sampling**
- Shield-MPPI: Ji Yin, Charles Dawson, Chuchu Fan, Panagiotis Tsiotras, "Shield Model Predictive Path Integral: A Computationally Efficient Robust MPC Approach Using Control Barrier Functions", arXiv 2302.11719 (Feb 2023), IEEE RA-L 2023 (DOI 10.1109/LRA.2023.3315211). Tested on an autonomous racing platform with fewer samples on a CPU — [arXiv](https://arxiv.org/abs/2302.11719); [MIT AeroAstro news](https://aeroastro.mit.edu/news-impact/shield-model-predictive-path-integral-a-computationally-efficient-robust-mpc-method-using-control-barrier-functions); [NSF PAR](https://par.nsf.gov/servlets/purl/10480201)
  - Mechanism: (a) a DCBF penalty in the rollout cost, C·max{−h(x_k)+αh(x_{k−1}),0}; (b) a "local repair" shield that runs BFGS on the output control sequence to reduce DCBF violation, for a fixed number of iterations. The paper admits "the MPPI optimization process is not guaranteed to find a solution with zero CBF violation" and calls the shield "an effective heuristic", so it gives no formal guarantee. Section VI-D says "always maintains zero crash rate" while Table I shows a 0.02 crash rate, which is internally inconsistent — [ar5iv full text](https://ar5iv.labs.arxiv.org/html/2302.11719)
- NS-VIMPC: Ji Yin, Oswin So, Eric Yang Yu, Chuchu Fan, Panagiotis Tsiotras, "Safe Beyond the Horizon: Efficient Sampling-based MPC with Neural Control Barrier Functions", RSS 2025, arXiv 2502.15006. Uses a learned approximate DCBF in VI-MPC and claims no formal recursive-feasibility guarantee — [arXiv](https://arxiv.org/abs/2502.15006); [RSS proceedings](https://roboticsproceedings.org/rss21/p112.html)
- GS-MPPI: Pedram Rabiee, Jesse B. Hoagg, "Guaranteed-Safe MPPI Through Composite Control Barrier Functions for Efficient Sampling in Multi-Constrained Robotic Systems", arXiv 2410.02154 (Oct 2024; submitted to ACC 2025). It builds a composite CBF into a closed-form safe control law embedded in the system dynamics, so MPPI samples the safe closed-loop system and "all sampled trajectories are provably safe". Simulation only, on a nonholonomic ground robot with position and speed constraints — [arXiv](https://arxiv.org/abs/2410.02154)
  - **This is structurally closest to element (1)**: a filter inside the rollout dynamics, applied to every sample.
- BR-MPPI: "GPU-Accelerated Barrier-Rate Guided MPPI Control for Tractor-Trailer Systems", arXiv 2508.05773. Embeds CBF constraints in the path-integral update and runs above 100 Hz on a GPU (authors not verified by me) — [arXiv](https://arxiv.org/pdf/2508.05773)
- DBaS-Log-MPPI (arXiv 2504.06437) uses discrete barrier states; another paper (arXiv 2506.07325) augments the class-K parameter for MPPI — [arXiv 2504.06437](https://arxiv.org/abs/2504.06437v1); [arXiv 2506.07325](https://arxiv.org/pdf/2506.07325)
- CCS-MPPI: Isin M. Balci, Efstathios Bakolas, Bogdan Vlahov, Evangelos A. Theodorou, "Constrained Covariance Steering Based Tube-MPPI", ACC 2022, arXiv 2110.07744. Gives probabilistic (chance) constraint satisfaction for linear stochastic systems, so occasional violations remain possible. (Note: the user's "CC-MPPI" = this paper / CCS-MPPI.) — [arXiv](https://arxiv.org/pdf/2110.07744)

**Safety filters in general**
- Kai-Chieh Hsu, Haimin Hu, Jaime F. Fisac, "The Safety Filter: A Unified View of Safety-Critical Control in Autonomous Systems", Annu. Rev. Control Robot. Auton. Syst. 7:47–72 (2024), arXiv 2309.05837. Argues that safety filters share a modular structure: monitor plus intervention — [Annual Reviews](https://annualreviews.org/doi/abs/10.1146/annurev-control-071723-102940); [arXiv](https://arxiv.org/abs/2309.05837v1)
- Kim P. Wabersich, Melanie N. Zeilinger, "A predictive safety filter for learning-based control of constrained nonlinear dynamical systems", Automatica 129 (2021) 109597. The filter modifies a proposed input only when necessary, using a predicted backup trajectory — [Málaga listing](https://babel.isa.uma.es/kipr/?p=1363); [ETH](https://research-collection.ethz.ch/handle/20.500.11850/534919?show=full)

**Braking / backup-maneuver safety (the "predict state after maximal braking" pattern)**
- Fraichard & Asama, "Inevitable collision states — a step towards safer robots?", Advanced Robotics 18(10):1001–1024, 2004 (DOI 10.1163/1568553042674662) — [HAL/related](https://hal.archives-ouvertes.fr/hal-00733913)
- Bouraine, Fraichard et al. define **Braking ICS**: "whatever the future braking trajectory followed by the robot, a collision occurs before it is at rest". Passive motion safety follows from avoiding Braking ICS — [HAL](https://hal.archives-ouvertes.fr/hal-00733913) ("Provably Safe Navigation for Mobile Robots with Limited Field-of-Views in Dynamic Environments")
- Shalev-Shwartz, Shammah, Shashua, "On a Formal Model of Safe and Scalable Self-driving Cars" (RSS, Mobileye), arXiv 1708.06374, 2017. Its safe longitudinal distance is defined via worst-case braking. I did not verify the exact formula from the full text — [arXiv](https://arxiv.org/abs/1708.06374)
- Schouwenaars, How, Feron, ACC 2004. A receding-horizon MILP in which every plan must end in a feasible invariant "basis state" (a loiter circle for a UAV), which gives safety against future obstacles — [ACC04 PDF](https://skoge.folk.ntnu.no/prost/proceedings/acc04/Papers/0994_FrP12.4.pdf); [MIT thesis](https://dspace.mit.edu/handle/1721.1/35298)
- Kousik, Vaskov, Bu, Johnson-Roberson, Vasudevan, "Bridging the Gap Between Safety and Real-Time Performance in Receding-Horizon Trajectory Design for Mobile Robots" (RTD), arXiv 1809.06746 (IJRR 2020; venue inferred, not seen on page). Every parameterized trajectory ends with a fail-safe braking-to-stop maneuver. Hardware is a **differential-drive Segway** and a car-like Rover — [arXiv](https://www.arxiv.org/abs/1809.06746); [CMU RI](https://ri.cmu.edu/?p=130121)
- Pek & Althoff, "Fail-safe Motion Planning for Online Verification of Autonomous Vehicles Using Convex Optimization". Intended trajectories run only if verified, with a fail-safe trajectory as backup — [via search excerpt; TUM mediatum](https://mediatum.ub.tum.de/doc/1379664/812859.pdf) (exact PDF identity uncertain)
- Backup-based filters: Gurriet, Mote, Ames, Feron, "An Online Approach to Active Set Invariance", CDC 2018; Chen, Jankovic, Santillo, Ames, "Backup Control Barrier Functions: Formulation and Comparative Study", CDC 2021; Bastani, "Safe RL with Nonlinear Dynamics via Model Predictive Shielding", ACC 2021; Agrawal, Chen, Panagou, "gatekeeper", IROS 2023 / IEEE T-RO 40:4358–4375 (2024). Unified in Kim, Menon, Trivedi, Panagou, "Backup-Based Safety Filters: A Comparative Review of Backup CBF, Model Predictive Shielding, and gatekeeper", arXiv 2604.02401 (2026) — [arXiv review](https://arxiv.org/html/2604.02401v2); [gatekeeper](https://arxiv.org/html/2211.14361v4)
- Jerk as control input in CBF filters: arXiv 2609.00079 ("The Space-Time Transform: Memory-Augmented CBFs") benchmarks jerk-input HOCBF/ECBF filters with jerk saturation. "Safe Interactive Industrial Robots using Jerk-based Safe Set Algorithm" (arXiv 2204.03038, 2022) is related — [2609.00079](https://arxiv.org/pdf/2609.00079); [2204.03038](https://arxiv.org/pdf/2204.03038)

### Inferences
- Element (1) is an instance of the known pattern "backup maneuver = maximal braking; intervene when the braking outcome would be unsafe" (Braking ICS / RTD / RSS / backup-CBF), placed inside the MPPI rollout dynamics as in GS-MPPI. What is specific to the thesis:
  - (a) The braking backup is in the jerk domain: a closed-form final velocity under max-jerk deceleration-to-zero, a + |a|/(2J) style.
  - (b) The constraints protected are **no-reverse and lateral slip (friction-limited |v·ω|)**, not obstacles. Most MPPI–CBF works protect obstacle and speed constraints.
  - (c) The filter respects input (jerk) bounds by construction, while CBF-QP filters often lose feasibility under input bounds (noted in arXiv 2608.22633).
- v_stop = v + a|a|/(2J) is elementary kinematics (the velocity reached while ramping a to zero at max jerk). It should not be presented as a new formula.
- The filter is a one-step lookahead on velocity/yaw-rate constraints. Without a proof that the override always keeps the state inside a control-invariant set (with jerk bounds), it is a heuristic "viability-style" filter, not a certified invariant-set guarantee. The 97/97 result is empirical.
- Recommended classification: **Revise** (adapting a known braking-backup / safety-filter pattern to jerk-level MPPI with slip + no-reverse). It could be argued as a minor **Contribution** only if a short invariance proof is added (e.g., show the set {v_stop ≥ 0, max(|v|,|v_stop|)|ω_stop| ≤ 0.98μg} is forward-invariant under the override).

### Gaps
- Could not verify the full RSS formula or Pek & Althoff paper text. Full-text checks of BR-MPPI authors were not done.
- No paper found that combines jerk-level braking lookahead with slip/no-reverse inside MPPI. This is absence of evidence from ~20 searches, not proof of absence.
- Did not find a dedicated "slip constraint in MPPI" paper; the lateral-acceleration limit vω ≤ μg is standard vehicle physics (no citation collected here).

---

## Q2: Closest prior work for element (2): continuous collision verification of the output, plus fallback

### Takeaway
Two things are well known: missed collisions between waypoints ("tunneling", corner cutting) and exact/continuous collision checking as the cure (Schwarzer–Saha–Latombe 2005; TrajOpt 2014 swept volumes; Guthrie CDC 2022). "Validate the MPPI output, otherwise fall back" is also emerging in 2026 MPPI papers (EXACT-MPPI, OA-MPPI) and in gatekeeper/MPS. The thesis' specific details (SAT for rotated rectangle vs AABB at 1 cm, margin-escalation retry, refuse-to-output) are an implementation choice. The **quantification** (50–77% of DB-A* + Crocoddyl outputs violate a constraint, all collisions between waypoints) is a useful empirical finding. I found no paper that quantifies this rate for an OCP solver's output.

### Cited Findings
- F. Schwarzer, M. Saha, J.-C. Latombe, "Adaptive Dynamic Collision Checking for Single and Multiple Articulated Robots in Complex Environments", IEEE Trans. Robotics 21(3):338–353, June 2005. Adapts sampling resolution using distance lower bounds vs motion-length upper bounds. "It never fails to detect collision", unlike fixed-resolution checking. Implemented in Stanford MPK — [Latombe pubs](https://ai.stanford.edu/~latombe/pub.htm); [MPK](https://ai.stanford.edu/~mitul/mpk/home.html)
- Schulman et al., "Motion Planning with Sequential Convex Optimization and Convex Collision Checking" (TrajOpt), IJRR 2014, DOI 10.1177/0278364914528132. Accounts for safety between time steps by using the swept-out volume between samples — [PDF](https://rll.berkeley.edu/~sachin/papers/Schulman-IJRR2014.pdf)
- James Guthrie, "A Differentiable Signed Distance Representation for Continuous Collision Avoidance in Optimization-Based Motion Planning", IEEE CDC 2022, pp. 7214–7221, arXiv 2302.09704. Argues discrete-pose constraints allow corner cutting and passing through obstacles. Qualitative examples only — [arXiv](https://arxiv.org/abs/2302.09704)
- Merkt et al., IROS 2019 (continuous-time collision avoidance in trajectory optimization): "collisions may still occur in the interpolation/transition between two valid states or in environments with thin obstacles". The paper also concedes no guarantee for continuous-time collision-free trajectories — [PDF](https://homepages.inf.ed.ac.uk/svijayak/publications/merkt-IROS2019.pdf)
- MoveIt/OMPL docs: longest_valid_segment_fraction "set too high and collisions will be missed around small or narrow objects". At that doc version, "no continuous collision checking is currently available in OMPL/MoveIt" (old Kinetic doc) — [MoveIt tutorial](https://docs.ros.org/en/kinetic/api/moveit_tutorials/html/doc/ompl_interface/ompl_interface_tutorial.html)
- A search-snippet source reports "4.60% of the cases fail for edge collisions ... inevitable outcome of the discretization". Its source paper could not be pinned down (likely one of the results for arXiv 1811.03073 / 1909.10857), so it is **uncertain**.
- "Improved Corner Cutting Constraints for Mixed-Integer Motion Planning of a Differential Drive Micro-Mobility Vehicle", arXiv 2505.09359. Proposes intersample collision constraints for a **differential-drive** vehicle — [arXiv](https://arxiv.org/pdf/2505.09359)
- EXACT-MPPI: Chen Peng, Zhikang Ge, Wenwu Lu, Haiming Gao, Stavros Vougioukas, Peng Wei, "EXACT-MPPI: Exact Signed-Distance Navigation for Arbitrary-Footprint Robots from Point Clouds via Path Integral Control", arXiv 2605.29663 (May/June 2026). Uses an exact polygon-footprint signed distance in rollouts, including diff-drive. After the update, the nominal trajectory is "rolled out once and validated" at discrete horizon steps h = 0..T−1. "If this validation fails, the controller executes a zero-velocity hold for the current cycle and reinitializes the nominal control sequence" — [arXiv HTML](https://arxiv.org/html/2605.29663)
  - **Closest MPPI precedent for (2)**. The difference is that it checks at discrete steps only, not continuously, and its fallback is a stop-and-reset, not margin escalation.
- OA-MPPI: Vittorio Palladino, Teaya Yang, Ruiqi Zhang, Mark W. Mueller, "OA-MPPI: Occlusion-Aware Model Predictive Path Integral Control for UAV Flight", arXiv 2609.28709 (Sep 2026). "By construction, MPPI enforces no hard safety constraint on its own"; "if two individually collision-free rollouts pass an obstacle on opposite sides ... their weighted average can point straight through it". It forward-simulates the averaged plan, checks every predicted state, and if the check fails, hovers at the last verified-safe state. Its collision term checks segments between consecutive positions, but whether the plan-validation step uses segments is unclear — [arXiv HTML](https://arxiv.org/html/2609.28709)
- gatekeeper (Agrawal, Chen, Panagou, IROS 2023 / T-RO 2024): commits only trajectories (nominal + backup) that are verified safe, and otherwise keeps the last committed one — [arXiv](https://arxiv.org/html/2211.14361v4)
- Pek & Althoff: "intended trajectories are only executed if they have been verified as safe", otherwise a fail-safe trajectory runs — [search excerpt; TUM](https://mediatum.ub.tum.de/doc/1379664/812859.pdf) (exact document uncertain)

### Inferences
- "Never output unverified" is the same principle as Pek & Althoff, gatekeeper, and EXACT-MPPI/OA-MPPI validate-or-fallback. It is not novel per se.
- Margin escalation on failure is a pragmatic retry heuristic. I found no citation for it specifically, and it is a minor design choice.
- A SAT test between an OBB and an AABB is textbook computational geometry. "Every 1 cm" is a fixed-resolution check, so it is **not** exact continuous collision detection in the Schwarzer et al. sense unless the margin covers the maximum displacement between checks: rotation adds displacement r·Δθ at the corners. The thesis should state the bound, e.g. "conservative given margin ≥ max corner displacement per 1 cm step", rather than calling it "exact continuous".
- Quantification: the inter-waypoint collision issue is known qualitatively (Guthrie 2022, Merkt 2019, TrajOpt, MoveIt docs). Systematic rates for OCP/DDP solvers (e.g., Crocoddyl) on BARN-like benchmarks were not found. The 50–77% figure, with all collisions between waypoints, is a legitimate empirical observation ("Apply" + evidence). It should be phrased as confirming a known issue in this setting, not discovering it.
- Recommended classification for (2): **Apply** (applying known continuous-check + verify-or-fallback practice). The comparative violation statistic can be presented as an empirical finding of the thesis.

### Gaps
- The exact source of the "4.60% edge collisions" statistic is unverified.
- I did not find a paper measuring how often a trajectory optimizer's output (Crocoddyl, TrajOpt, CHOMP) collides between knots on standard benchmarks.
- No MPPI paper found that does continuous OBB-vs-AABB verification with margin-escalation retry.

---

## Q3: Recommended classification, wording, and what NOT to claim

### Takeaway
(1) = Revise (adapting a known braking-backup safety-filter pattern to jerk-level MPPI with slip/no-reverse constraints). (2) = Apply (known continuous checking + verify-or-fallback), plus an empirical contribution in the measured comparison.

### Cited Findings
- Safety filters are a unified, well-established family (monitor + intervention) — [Hsu et al. 2024](https://arxiv.org/abs/2309.05837v1)
- Embedding safety filters in MPPI rollouts with guaranteed-safe samples already exists — [GS-MPPI](https://arxiv.org/abs/2410.02154); [Shield-MPPI](https://ar5iv.labs.arxiv.org/html/2302.11719)
- Braking-to-stop as a backup/fail-safe exists for diff-drive robots — [RTD](https://www.arxiv.org/abs/1809.06746); [Braking ICS](https://hal.archives-ouvertes.fr/hal-00733913)
- MPPI output validation with fallback exists (2026) — [EXACT-MPPI](https://arxiv.org/html/2605.29663); [OA-MPPI](https://arxiv.org/html/2609.28709)

### Inferences
- Suggested wording (1): "Following the backup-maneuver principle of safety filters [Hsu 2024; Wabersich 2021; Braking ICS; RTD], we embed a jerk-consistent braking-lookahead filter in the MPPI rollout dynamics (cf. GS-MPPI), so that every sampled trajectory satisfies the no-reverse and friction-limited lateral-slip constraints without violating jerk bounds."
- Suggested wording (2): "Because discrete-knot collision constraints admit inter-sample collisions [Guthrie 2022; Schulman 2014; Schwarzer 2005], we verify the final trajectory with a dense OBB–AABB separating-axis test and, as in verify-or-fallback schemes [Pek & Althoff; gatekeeper; EXACT-MPPI], never release an unverified trajectory."
- Do NOT claim:
  - "first safety filter for MPPI" or "first to guarantee MPPI safety" (Shield-MPPI, GS-MPPI, BR-MPPI, CCS-MPPI exist)
  - "first braking-based / stopping-based safety" (Braking ICS, RSS, RTD, Schouwenaars, backup CBF)
  - "provable / formal guarantee", unless an invariance proof is added; 97/97 is empirical
  - "exact continuous collision detection" for a 1 cm fixed-resolution check without an explicit rotational-displacement bound
  - "discovered that optimizers collide between waypoints" (known; say "quantified in our setting")
  - "MPPI output verification is new" (EXACT-MPPI 2026, OA-MPPI 2026)
- Safe to claim: the specific jerk-domain stop-state predictor applied to slip + no-reverse inside MPPI, which preserves jerk bounds; the end-to-end 97/97 vs 50–77% empirical comparison, with all baseline collisions occurring between waypoints.

### Gaps
- Novelty judgments are bounded by ~20 searches. A final check on IEEE Xplore for "jerk" + "MPPI" + "slip" before submission is advisable.
