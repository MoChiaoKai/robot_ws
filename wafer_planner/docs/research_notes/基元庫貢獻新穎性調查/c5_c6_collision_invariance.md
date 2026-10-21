# C5 / C6 Novelty: SDF-based exact (Lipschitz-stepping) collision checking of motion primitives, and SE(2) invariance of primitives

Scope note: ~22 tool calls. Items marked **[verified]** were checked against a primary source (paper PDF, publisher or bibliographic record, or source code) in this session. Items marked **[from memory, not re-verified]** are well-known facts that I did not re-check here; the report writer should treat them as lower confidence or verify them before citing.

## C6-Q1: Sphere tracing (Hart 1996): citation and core idea

### Takeaway
The citation is correct. Hart's sphere tracing is the canonical "step by the distance value" algorithm. It needs only a Lipschitz bound on the distance function, and it is the direct conceptual ancestor of C6's "jump d − r" step.

### Cited Findings
- [verified] John C. Hart, "Sphere Tracing: A Geometric Method for the Antialiased Ray Tracing of Implicit Surfaces," *The Visual Computer* 12(10):527–545, 1996, DOI 10.1007/s003710050084 — [Springer](https://link.springer.com/doi/10.1007/s003710050084); [dblp vc12](https://dblp.dagstuhl.de/db/journals/vc/vc12.html)
- The method steps along a ray in increments guaranteed not to cross the surface, and it requires only a bound on the magnitude of the derivative (a Lipschitz bound) — [UCSC copy of the manuscript](https://users.soe.ucsc.edu/~pang/160/s15/projects/darpeter/literature/rayCastingImplicitSurfaces.pdf); [bibsonomy](https://www.bibsonomy.org/bibtex/633571c4525c33c3104c6d2ccad89d1c)
- A 1993 SIGGRAPH course/precursor, "Sphere tracing: simple robust antialiased rendering of distance-based implicit surfaces," also exists. One web page gives the year as 1995, but the Springer and dblp records say 1996 — [SIGGRAPH history](https://history.siggraph.org/?p=164277)
- The step is safe only when the field's Lipschitz constant is bounded. Global bounds can force very small steps, and local Lipschitz bounds or segment tracing reduce the number of queries — [Seyb et al., Non-linear sphere tracing (Dartmouth PDF)](https://cs.dartmouth.edu/~wjarosz/publications/seyb19nonlinear.pdf)

### Inferences
- C6's step is sphere tracing applied to a curve (the circle-center path along an arc primitive) rather than to a ray, with the distance offset by the radius r. Sphere tracing is natively a GPU algorithm: shader-based SDF ray marching is ubiquitous, and warp divergence from per-ray step counts is a known property. C6's warp-divergence observation is therefore expected rather than new.
- Subtlety for the thesis: the guarantee needs a true 1-Lipschitz field. A grid ESDF with bilinear interpolation is 1-Lipschitz only approximately, and voxel quantization adds error. "Zero FN versus 1 cm dense checking" means exactness relative to the same discretized SDF, not to the true geometry, and the thesis should say so.

### Gaps
- I did not find a specific citable paper that measures warp divergence of sphere tracing on GPUs, though it is folklore in rendering.

## C6-Q2: Schwarzer, Saha & Latombe: exact titles, venues and the distance-bound method

### Takeaway
Both papers exist. Their Lemma 1 is the robotics-standard certificate: a segment is collision-free if the upper bound on the distance any robot point travels is less than η(q) + η(q′). The 2005 paper even names the "advance by increments from one end" variant that C6 uses. This is the single most important prior work for C6.

### Cited Findings
- [verified] F. Schwarzer, M. Saha, J.-C. Latombe, "Exact Collision Checking of Robot Paths," in *Algorithmic Foundations of Robotics V* (WAFR 2002), Springer Tracts in Advanced Robotics 7, 2004, pp. 25–41 — [Latombe publications](https://ai.stanford.edu/~latombe/pub.htm); [Semantic Scholar](https://www.semanticscholar.org/paper/Exact-Collision-Checking-of-Robot-Paths-Schwarzer-Saha/768e0a4945ec0235a63ddd3b819c8f68308cb845)
- [verified] F. Schwarzer, M. Saha, J.-C. Latombe, "Adaptive Dynamic Collision Checking for Single and Multiple Articulated Robots in Complex Environments," *IEEE Transactions on Robotics* 21(3):338–353, 2005. (Some listings say "Transactions on Robotics and Automation". The journal was renamed IEEE T-RO in 2004, so T-RO is correct for 2005.) — [full PDF](https://ai.stanford.edu/~latombe/papers/adaptive-bisection/final.pdf); [SFB/TR8 record](https://sfbtr8.spatial-cognition.de/aigaion/index.php/publications/show/2129.html)
- Abstract (verbatim, from the PDF): the common approach "is to sample paths at some fixed, prespecified resolution and statically test each sampled configuration. But this approach is not guaranteed to detect collision whenever one occurs... This method locally adjusts the sampling resolution by comparing lower bounds on distances between objects in relative motion with upper bounds on lengths of curves traced by points of these moving objects." — [PDF](https://ai.stanford.edu/~latombe/papers/adaptive-bisection/final.pdf)
- Lemma 1 (sufficient condition): two objects do not collide anywhere on the c-space segment (q, q′) if λ_A + λ_B < η(q) + η(q′), where η is a lower bound on the Euclidean distance between the objects and λ is an upper bound on the lengths of the curves traced by the points of each object. The ADAPTIVE-BISECTION algorithm bisects any segment that fails the inequality, per object pair, using a priority queue. It works with BVH distance lower bounds (greedy distance computation) — [PDF](https://ai.stanford.edu/~latombe/papers/adaptive-bisection/final.pdf); [slides](https://slideplayer.com/slide/5066950/); [MPK docs on lower-bound distance](https://ai.stanford.edu/~mitul/mpk/classes/mpkCollDistAlgo.html)
- Key quote for positioning (Sec. on alternatives to bisection): they discuss placing new configurations where the covering circles intersect the segment, noting "This could nevertheless be a useful strategy if one wanted to check a path by small increments from one end to the other, as is the case, for example, in haptic interaction ... and physical simulation in order to find the time of first contact [20], [21]." — [PDF](https://ai.stanford.edu/~latombe/papers/adaptive-bisection/final.pdf)
- The same certificate is still reused in 2025 trajectory refinement work: a segment is certified if the displacement bound is less than the sum of the endpoint clearances, and segments are subdivided until certified — [ART-TEB, arXiv 2510.26142](https://arxiv.org/html/2510.26142)
- Follow-ups: Feyeux & Landry (WIAS preprint, 2014) combine Schwarzer et al. with Lin–Canny distances for robots following given trajectories — [TIB](https://oa.tib.eu/renate/items/19c644d8-1601-4fab-a89c-831413840963/full). The LAAS/HAL paper "Exact collision detection along paths: optimization and proof of convergence" (dichotomy-based, no missed collisions; authors not retrieved because the HAL page failed to load) — [HAL](https://hal.laas.fr/hal-04056297)

### Inferences
- C6 is Lemma 1 specialized to a fixed (static) obstacle field with an exact distance field (η = SDF − r), a single moving circle per query, λ = the arc length of the circle center, and a forward-marching (sphere-tracing) schedule instead of bisection. Schwarzer et al. explicitly anticipated the forward-increment schedule. The differences are engineering: a 2D grid SDF in place of a BVH, curved unicycle arcs in place of linear c-space segments, a GPU batch setting, and binary feasibility output.

### Gaps
- I did not open the 2004 WAFR chapter full text. Its method is described as the same as the 2005 journal paper's, per the slides and the Semantic Scholar entry.

## C6-Q3: Conservative advancement (CA) for continuous collision detection

### Takeaway
CA uses distance divided by a motion bound to compute safe advancement steps toward the time of impact. It is a mature line of work (Mirtich 1996, then Zhang/Redon/Kim/Manocha, then C2A). C6's "jump by d − r" is exactly a CA step with a translational-only motion bound.

### Cited Findings
- [verified existence] Brian Mirtich, "Impulse-based Dynamic Simulation of Rigid Body Systems," PhD thesis, UC Berkeley, Dec 1996. He is credited with pioneering CA, which uses inter-body distance and velocities so that contacts are not missed — [Mirtich page](https://people.eecs.berkeley.edu/~jfc/mirtich/impulse.html); [arXiv 1608.02171 crediting Mirtich](https://arxiv.org/pdf/1608.02171)
- [verified] Min Tang, Young J. Kim, Dinesh Manocha, "C2A: Controlled Conservative Advancement for Continuous Collision Detection of Polygonal Models," *IEEE ICRA 2009*, pp. 849–854. It extends CA to general polygon soups with swept-sphere-volume hierarchies and controlled motion bounds, and reports CCD in a few ms on models with tens of thousands of triangles — [Ewha pure](https://pure.ewha.ac.kr/en/publications/csup2supa-controlled-conservative-advancement-for-continuous-coll-2/); [project page](https://graphics.ewha.ac.kr/C2A)
- [verified] M. Tang, D. Manocha, Y. J. Kim, "Hierarchical and Controlled Advancement for Continuous Collision Detection of Rigid and Articulated Models," *IEEE TVCG* 20(5), 2014 — [Ewha pure](https://pure.ewha.ac.kr/en/publications/hierarchical-and-controlled-advancement-for-continuous-collision-/)
- [verified existence] "Continuous collision detection for articulated models using Taylor models and temporal culling" (Zhang, Redon, Lee, Kim et al.; *ACM SIGGRAPH 2007 / TOG*) — [IP Paris record](https://researchportal.ip-paris.fr/en/publications/continuous-collision-detection-for-articulated-models-using-taylo/)
- [from memory, not re-verified] Redon, Kim, Lin, Manocha, "Fast continuous collision detection for articulated models," *ACM Symposium on Solid Modeling and Applications 2004* (journal version in JCISE 2005). This uses interval arithmetic rather than CA. Verify before citing.
- cuRobo's continuous checking is described by later authors as "a modified bisection and conservative advancement method" for sphere-approximated robots, run in parallel on GPUs — [Sui, Sentis, Bylard, arXiv 2409.09918 (ICRA 2025)](https://arxiv.org/abs/2409.09918) (the attribution comes from the search snippet of the PDF; the abstract page itself does not name cuRobo)

### Inferences
- In CA terms, C6 is CA for a point (circle center) moving along a known curve against a distance field, with motion bound = arc length. The CA literature makes "zero false negatives with few queries" a known property. C6's contribution is quantifying it for this specific setting.

### Gaps
- I could not confirm which section of Mirtich's thesis introduces CA.

## C6-Q4: ESDF-based planners (Voxblox, FIESTA, CHOMP, TrajOpt, cuRobo): any Lipschitz stepping along trajectories or primitives, especially on GPU?

### Takeaway
Yes, at least one does. cuRobo's open-source GPU swept-sphere kernel against voxel ESDFs already jumps along the interpolated sphere path by the queried signed distance (sphere tracing between timesteps). It is approximate (floored at the sphere radius, capped by `sweep_steps`, cost-oriented) rather than an exact feasibility certificate. CHOMP, TrajOpt and the ESDF mapping systems use distance fields for costs and gradients, not for Lipschitz-certified path checking.

### Cited Findings
- [verified, source code] cuRobo v0.7.8 `sphere_obb_kernel.cu`: in the swept-sphere voxel kernel, after querying `signed_distance` at the sphere at timestep t, it sets `jump_mid_distance = max(|signed_distance|, sphere.w)` and then loops `for j < sweep_steps`: interpolates the sphere toward t−1 / t+1 at fraction `curr_jump_distance/sphere_len`, re-queries the ESDF, and adds `max(temp_jump_distance, radius)` to `curr_jump_distance`, stopping at half the inter-timestep length. A helper `check_jump_distance` does the same for OBB obstacles (`curr_jump_distance += max(fabsf(distance), interpolated_sphere.w)`) — [cuRobo source, tag v0.7.8](https://github.com/NVlabs/curobo/blob/v0.7.8/src/curobo/curobolib/cpp/sphere_obb_kernel.cu)
  - Differences from C6: (a) the step floor is the sphere radius, so it can step past an obstacle when the distance is smaller than r, which makes it not exact; (b) the iteration cap `sweep_steps` limits coverage; (c) it uses straight-line interpolation between timesteps, not the true arc; (d) the output is a smoothed collision cost with gradients for trajectory optimization, not a binary certificate.
- cuRobo docs: it "implements a continuous collision checker to account for thin obstacles", takes sphere tensors `[batch, horizon, n, 4]`, uses spheres at neighboring timesteps, and "only requires a closest point function" — [curobo.org world collision](https://curobo.org/get_started/2c_world_collision.html)
- Another paper describes cuRobo's approach as discretizing trajectories into piecewise-linear segments and summing the penetration depths of spheres hitting the environment — [NeuralSVCD, arXiv 2509.00499](https://arxiv.org/pdf/2509.00499)
- GPU ESDF: cuRobo builds ESDFs from depth on GPU. cuRoboV2 uses 20 mm voxels and notes that 10 mm resolution suffices for 1–5 cm spheres — [NVlabs/curobo](https://github.com/NVlabs/curobo); [cuRoboV2 arXiv 2603.05493](https://arxiv.org/pdf/2603.05493)
- [from memory, not re-verified] cuRobo paper: B. Sundaralingam et al., "CuRobo: Parallelized Collision-Free Robot Motion Generation," ICRA 2023 (technical report arXiv 2310.17274).
- Using SDFs for planning: with a sphere-covered robot, each sphere needs one lookup, and CHOMP uses SDF gradients to push trajectory points out of collision — [Oleynikova et al., "Signed Distance Fields: A Natural Representation for Both Mapping and Planning," RSS 2016 workshop](https://helenol.github.io/publications/rss_2016_workshop.pdf)
- Safe Bubble Cover: one distance query certifies a ball of radius l(y)/L for any L-Lipschitz safety function (L = 1 for a distance field), and the bubbles replace per-configuration checks. Their PRM*/RRT* baselines still check edges densely at 0.05 m resolution — [Lee, Dai, Le Gentil, Wu, Atanasov, Vidal-Calleja, arXiv 2408.13377 (2024)](https://arxiv.org/html/2408.13377)
- [from memory, not re-verified] CHOMP: Ratliff et al., ICRA 2009; Zucker et al., IJRR 2013. TrajOpt: Schulman et al., RSS 2013 / IJRR 2014 (continuous-time collision via convex hulls of swept shapes, used as a cost). Voxblox: Oleynikova et al., IROS 2017. FIESTA: Han, Gao, Zhou, Shen, IROS 2019. These build or use ESDFs but do not use Lipschitz stepping for exact edge checks.

### Inferences
- The thesis must cite cuRobo's swept-sphere kernel as the closest GPU precedent. C6's distinguishing points against it: exactness (no radius floor, no step cap, a true d − r bound), checking along the true curved primitive, binary feasibility with zero FN/FP measured against dense ground truth, and the 2D lattice/db-A* setting.

### Gaps
- I did not verify whether cuRoboV2 changed the swept-sphere logic.

## C6-Q5: GPU / parallel collision checking of many trajectories

### Takeaway
Mass-parallel collision checking is well established: Pan & Manocha on GPU in 2010/2012, VAMP with SIMD in 2024, cuRobo, and ray-tracing-core CCD in 2024/25. These works mostly use fixed-resolution discrete checks or BVH/mesh CCD, not Lipschitz SDF marching of primitives. Warp divergence from adaptive loops is a known general GPU issue.

### Cited Findings
- [verified] Jia Pan, Dinesh Manocha, "GPU-based parallel collision detection for fast motion planning," *IJRR* 31(2):187–200, 2012. It uses clustering plus collision-packet traversal of many configurations at once and hierarchical workload balancing, with about 500k queries/s, and finds paths in under 100 ms. An earlier version is "GPU-based parallel collision detection for real-time motion planning," WAFR IX, STAR vol. 68, 2010/2011 — [HKU repository](https://hub.hku.hk/handle/10722/206263); [GAMMA](https://gamma.umd.edu/publication/397/); [CityU](https://scholars.cityu.edu.hk/en/publications/gpu-based-parallel-collision-detection-for-real-time-motion-plann/)
- [verified] W. Thomason, Z. Kingston, L. Kavraki, "Motions in Microseconds via Vectorized Sampling-Based Planning" (VAMP), ICRA 2024. It SIMD-vectorizes local motion validation, and `validate_motion()` checks configurations along the edge at a set resolution (a discrete check) — [arXiv 2309.14545](https://arxiv.org/pdf/2309.14545); [OMPL VAMP tutorial](https://ompl.kavrakilab.org/vampPlanningTutorial.html)
- [verified] S. Sui, L. Sentis, A. Bylard, "Hardware-Accelerated Ray Tracing for Discrete and Continuous Collision Detection on GPUs," arXiv 2409.09918 (ICRA 2025). It uses ray-traced swept-sphere-vs-mesh CCD and compares against a GPU sphere-based baseline — [arXiv](https://arxiv.org/abs/2409.09918)
- db-A* collision checks primitives with FCL broadphase, shifting each precomputed primitive structure. It does not use SDF stepping — [db-A*, arXiv 2203.11108](https://ar5iv.labs.arxiv.org/html/2203.11108)

### Inferences
- "Primitives in the same bin share the first lookup" corresponds to the trivial fact that all primitives from one start state share the start configuration. It is a reasonable engineering optimization, related in spirit to Pan & Manocha's collision packets (coherent queries), but too small to be a standalone contribution.
- I found no paper that reports per-primitive SDF lookup counts (5–9) and false-positive rates of fixed-stride or ball-mask conservative checks in BARN-like narrow mazes. That empirical characterization is the most defensible new piece.

### Gaps
- I did not find a published GPU kinodynamic lattice or primitive planner that does exact Lipschitz SDF marching per primitive. The absence of evidence here comes from about 4 targeted searches and is not exhaustive.

## C6 summary: closest prior works, novelty rating and positioning

### Takeaway
Novelty: **LOW for the method, MEDIUM-LOW for the system and empirical contribution.** Position C6 as "an application of the Schwarzer–Latombe / conservative-advancement certificate (equivalently, sphere tracing) to 2-circle unicycle primitives on a 2D ESDF in a GPU lattice planner, with an empirical study of exactness, cost and divergence". Do not present it as a new collision-checking algorithm.

### Cited Findings
Closest prior works (all cited above):
1. Schwarzer, Saha, Latombe, T-RO 2005 / WAFR 2002 (STAR 2004): the same sufficient condition (distance lower bound against motion-length upper bound). They even suggest the from-one-end increment schedule. C6 differs in using an SDF grid in place of a BVH, curved arcs, and GPU batch execution — [PDF](https://ai.stanford.edu/~latombe/papers/adaptive-bisection/final.pdf)
2. Hart 1996, sphere tracing: the identical step rule along a ray. C6 applies it to a curve with radius offset — [Springer](https://link.springer.com/doi/10.1007/s003710050084)
3. Mirtich 1996 / Tang-Kim-Manocha C2A 2009: conservative advancement for CCD. C6 is CA with a translation-only bound against a static field — [C2A](https://pure.ewha.ac.kr/en/publications/csup2supa-controlled-conservative-advancement-for-continuous-coll-2/)
4. cuRobo swept-sphere ESDF kernel (NVIDIA, 2023): GPU SDF jumping between timesteps, but approximate and cost-oriented — [source](https://github.com/NVlabs/curobo/blob/v0.7.8/src/curobo/curobolib/cpp/sphere_obb_kernel.cu)
5. Safe Bubble Cover 2024: Lipschitz distance balls certify free space for planning, used to build a graph rather than to check primitives — [arXiv](https://arxiv.org/html/2408.13377)

### Inferences
- Defensible claims: (i) the waypoint-only checks in the authors' planner miss 0.1–0.3% of collisions, a concrete motivating measurement; (ii) exact checking costs only 5–9 lookups per primitive, versus 27 in the current planner, so it is both safer and cheaper; (iii) fixed-stride and ball-mask conservative checks produce 42–94% false positives in narrow BARN passages, which explains why exact methods matter for narrow-maze benchmarks; (iv) a GPU warp-divergence analysis (warp-max of 14–24 lookups).
- Wording: say "exact with respect to the discretized SDF" (or "conservative and complete relative to the SDF"). Also state the assumption that the SDF is 1-Lipschitz, which interpolated grid ESDFs satisfy only approximately.

### Gaps
- None beyond those listed above.

## C5-Q1: Is position plus heading (SE(2)) invariance of primitives standard practice? (Pivtoraiko & Kelly, db-A*, lattice tooling)

### Takeaway
Yes. Translation invariance is foundational in state lattices and in db-A*, and rotational or reflection symmetry to reduce the stored or computed primitive set is common in lattice tooling and papers. Storing canonical yaw = 0 primitives and rotating them at use time is a standard implementation choice. **Novelty: LOW.** Present it as an implementation detail or design choice. The more interesting nuance is the thesis's continuous-yaw rotation in a db-A*-style framework where the baselines keep yaw in the primitive key.

### Cited Findings
- [verified] M. Pivtoraiko, R. A. Knepper, A. Kelly, "Differentially constrained mobile robot motion planning in state lattices," *Journal of Field Robotics* 26(3):308–333, 2009. Discrete states and the motions between them repeat at regular intervals to form a lattice, which makes the primitive set position-invariant — [CMU RI](https://ri.cmu.edu/?p=10176)
- [verified] Pivtoraiko & Kelly, CMU-RI-TR-07-15 (2007): "the implicit repetition of the resulting minimal control set throughout state space produces a reachability graph." Also Pivtoraiko & Kelly, "Generating near minimal spanning control sets for constrained motion planning in discrete state spaces," IROS 2005, and "Constrained motion planning in discrete state spaces," FSR 2005 — [CMU RI FSR 2005](https://www.ri.cmu.edu/publications/constrained-motion-planning-in-discrete-state-spaces); [TR PDF (could not open, TLS error)](https://rpal.cs.cornell.edu/docs/PivEtal_TR_2007.pdf)
- [verified] Heading discretization of N_θ = 16 with θ_k = atan2(j, i) for small integers, following Pivtoraiko et al. Sec. 4.1 — [Botros & Smith, IROS 2019](https://ece.uwaterloo.ca/~sl2smith/papers/2019IROS-Minimal_T_Spanning.pdf)
- [verified] "If the system is orientation invariant, rotational symmetries of the system can be exploited to reduce the number of OCPs that need to be solved." — lattice primitive optimization by Bergman, Ljungqvist, Axehill et al. — [arXiv 1810.07470](https://arxiv.org/pdf/1810.07470); [arXiv 1903.07900](https://arxiv.org/pdf/1903.07900); symmetry used for 2-trailer primitives — [arXiv 1703.03616](https://arxiv.org/pdf/1703.03616)
- [verified] The Nav2 Smac lattice primitive generator computes trajectories only for quadrant 1 and then exploits "symmetry across the axes and flip[s] the trajectories" for the other headings, recommending 16 headings (a multiple of 8) — [Nav2 docs](https://api.nav2.org/nav2-jazzy/html/md_nav2_smac_planner_lattice_primitives_README.html)
- [verified] db-A* (W. Hönig, J. Ortiz-Haro, M. Toussaint; arXiv 2203.11108, published in IEEE RA-L 2022 with ICRA presentation; the venue is from memory and only the arXiv was verified) targets "translation-invariant" systems (differential drive, car, airplane, multirotor). Primitives start at the origin and are applied by shifting with the state's translation. Orientation is not factored out and remains in the nearest-neighbor metric — [ar5iv db-A*](https://ar5iv.labs.arxiv.org/html/2203.11108)
- [verified] iDb-RRT: "by using translation invariance of mobile robots, we can translate a primitive to match the position components" — [arXiv 2403.10745](https://arxiv.org/html/2403.10745v1); iDb-A* — [arXiv 2311.03553](https://arxiv.org/pdf/2311.03553)

### Inferences
- In the db-A* family, only translation invariance is exploited. Exploiting yaw rotation (SE(2)) to shrink the library by about N_θ times and to allow continuous start headings is a modest but real extension within that family. Group-symmetry exploitation in lattices (Pivtoraiko and successors, Bergman et al., Nav2) is old and standard, so the general idea has no novelty.
- Closest prior works for C5: (1) Pivtoraiko, Knepper, Kelly 2009 (JFR) / Pivtoraiko & Kelly 2005, lattice position invariance with heading-indexed control sets; (2) Bergman/Ljungqvist/Axehill lattice primitive optimization exploiting rotational symmetry; (3) the Nav2 Smac lattice generator (quadrant-1 primitives plus symmetry); (4) db-A* / iDb-A* / iDb-RRT (translation invariance only); (5) the unicycle model's SE(2) equivariance itself, which is textbook (left-invariant dynamics on SE(2)).
- Suggested positioning: "Following standard lattice practice [Pivtoraiko 2009; Bergman 2019], we store primitives in a canonical frame (yaw = 0) and apply SE(2) transforms at expansion time. Unlike db-A*, which exploits only translation invariance, this reduces library size by about N_θ times and enables continuous headings." Present it as a design choice with an ablation (library size, coverage, success rate) rather than as a core contribution. The memory note says this is the `rotation_invariance` yaml flag, default off, and the ablation should compare it on and off.

### Gaps
- I did not verify the exact text in Pivtoraiko et al. about headings and rotational symmetry (the TR PDF failed to load). The SBPL `genmprim` scripts (Likhachev), which I believe generate primitives for a few base angles and rotate them, were not checked in this session.
- I did not confirm db-A*'s final publication venue from a primary source.
