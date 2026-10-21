# C7: Clearance-guided (SDF-scored, adaptive top-K) successor selection in motion-primitive db-A* — prior work & novelty

C7 recap: at each expansion, candidate primitives in the node's (v,ω) bin are scored by min(SDF(end),1 m) + straight-line progress to goal; only top-K are expanded; K is linearly interpolated from SDF d0 at the node (narrow -> more successors, open -> fewer). Reported 20–200x faster time-to-first-solution, equal or better cost. Target: GPU (one CUDA block per bin) + MPPI refinement.

## Q1. Hybrid A* (Dolgov et al.): does clearance only enter cost, or also prune/select successors?

### Takeaway
In Hybrid A*, clearance (the Voronoi field) is a path-cost/potential term, and its explicit formula appears in the conjugate-gradient smoothing objective. Successors come from a fixed, discretized steering set. Clearance never prunes or ranks children. The only adaptive expansion rule is how often the analytic Reeds-Shepp shot is tried, and that rule is driven by cost-to-goal, not clearance.

### Cited Findings
- Paper verified: Dolgov, Thrun, Montemerlo, Diebel, "Practical Search Techniques in Path Planning for Autonomous Driving", AAAI 2008 Workshop (STAIR). The 2010 IJRR journal version is "Path Planning for Autonomous Vehicles in Unknown Semi-structured Environments", IJRR 29(5). I did not fetch the IJRR text, so treat the IJRR details as unverified. — [AAAI-08 WS PDF](https://cdn.aaai.org/Workshops/2008/WS-08-10/WS08-10-006.pdf); [Dolgov ISER-08 page](https://ai.stanford.edu/~ddolgov/dolgov08gppISER.html)
- Node expansion: "a node in the tree is expanded by simulating a kinematic model of the car—using a particular control action—for a small period of time", using "a discretized space of control actions (steering)". This is a fixed successor set. — [AAAI-08 WS PDF](https://cdn.aaai.org/Workshops/2008/WS-08-10/WS08-10-006.pdf)
- Analytic expansion: an extra Reeds-Shepp child is generated "to one of every N nodes, where N decreases as a function of the cost-to-goal heuristic". This adapts expansion frequency by goal distance, not by clearance. — [same](https://cdn.aaai.org/Workshops/2008/WS-08-10/WS08-10-006.pdf)
- Voronoi field ρV(x,y) = α/(α+dO) · dV/(dO+dV) · (dO−dO^max)²/(dO^max)². It is introduced in "Path-Cost Function Using the Voronoi Field" to "define the trade off between path length and proximity to obstacles", so that narrow passages are not blocked as they are with plain potential fields. The explicit objective that uses ρV is the CG smoothing objective: wρΣρV + wo·obstacle penalty + wκ·curvature + ws·smoothness. — [same](https://cdn.aaai.org/Workshops/2008/WS-08-10/WS08-10-006.pdf)
- The heuristics are max(non-holonomic-without-obstacles, holonomic-with-obstacles 2D DP). The paper says this "prunes search branches that approach the goal with the wrong headings", which is pruning by heuristic ordering, not by clearance. — [same](https://cdn.aaai.org/Workshops/2008/WS-08-10/WS08-10-006.pdf)
- Nav2 Smac/Constrained Smoother derives from the Hybrid-A* smoother but uses the inflated costmap instead of the Voronoi field. — [Nav2 survey arXiv 2307.15236](https://arxiv.org/pdf/2307.15236)

### Inferences
- Hybrid A* uses clearance to weight edges and to smooth the path. It never uses clearance to decide which or how many children to generate. C7 differs in kind: it uses SDF as a successor-ranking and branching-factor controller.
- The adaptive Reeds-Shepp frequency rule is a precedent for a "state-dependent expansion policy" heuristic. Cite it as a conceptual ancestor.

### Gaps
- I did not verify whether the IJRR 2010 version also adds ρV to the A* edge cost (many secondary sources say it "guides" the search). It should be stated as "cost term (search and/or smoothing)", not claimed precisely.

## Q2. Clearance in cost/heuristic vs clearance used to limit/select the action set (lattices, adaptive primitives)

### Takeaway
Clearance-dependent primitive length (step size) has clear precedent. Bur-based adaptive primitives (2025) and many variable-step Hybrid A* variants make primitives long in open space and short near obstacles. I found no work that ranks a fixed kinodynamic primitive library by end-point SDF plus progress and keeps a clearance-adaptive top-K.

### Cited Findings
- **Kraljusic, Ajanovic, Covic, Lacevic, "Search-Based Robot Motion Planning With Distance-Based Adaptive Motion Primitives", arXiv 2507.01198, Jul 2025 (submitted to a conference; venue not confirmed).** Inside ARA*, they replace fixed primitives with "burs" of free C-space whose spine lengths come from the robot–obstacle minimum distance (sphere tree vs voxels). Below 0.03 m clearance they fall back to fixed primitives. Tested on planar 2-DoF and 7-DoF manipulators. They claim up to 60% faster planning and 60% fewer expansions on higher-DoF problems, but the 7-DoF tables were not visible to me. A third-party review calls the speedup claim under-supported. — [arXiv html](https://arxiv.org/html/2507.01198); [Pith review](https://pith.science/paper/2507.01198)
  - Difference from C7: clearance changes primitive length (reach in open space), not the number of successors or their ranking. The paper covers kinematic manipulators, not kinodynamic diff-drive; it uses no GPU and has no MPPI stage. Its direction is the same as C7's, though: open space gets fewer, bigger steps.
- **Cohen, Subramanian, Chitta, Likhachev, "Planning for Manipulation with Adaptive Motion Primitives", ICRA 2011.** Static primitives plus on-the-fly analytic primitives (IK/orientation solvers) that are added depending on state (e.g., near the goal). The adaptation is goal-proximity based, not clearance based. — [CMU RI page](https://www.ri.cmu.edu/publications/planning-for-manipulation-with-adaptive-motion-primitives)
- **Che, Zeng, Zhao, Wang, Du, "An Enhanced Hybrid Astar Path Planning Algorithm Using Guided Search and Corridor Constraints", Sensors 26(2):379, 2026.** A Voronoi path builds a corridor and guidance points. The step size is large in the "far from obstacles" corridor sections and small in the "near obstacles" sections, so it depends on obstacle proximity only indirectly. N_STEER is fixed at 3. Nodes outside the corridor are pruned. Clearance does not change the successor count. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12846108/)
- Variable-step-length Hybrid A* for mining trucks: joint sampling of step length and steering angle at each expansion, followed by dichotomy optimization. It is not explicitly clearance-driven, and I verified the snippet only. — [Springer](https://link.springer.com/chapter/10.1007/978-3-031-70392-8_91)
- **E³MoP (arXiv 2012.08892):** heuristic-guided motion-primitive pruning that uses an environment-constrained heuristic path. The pruning is driven by the heuristic, not a per-node SDF branching factor. I saw only the snippet, not the full text. — [arXiv](https://arxiv.org/pdf/2012.08892)
- **MeshA* (AAAI 2026):** cell-level search over primitives that prunes primitives early when obstacles invalidate them. It is collision-driven pruning, not clearance ranking. I saw a snippet only. — [paper note](https://en.papernotes.org/AAAI2026/3d_vision/mesha_efficient_path_planning_with_motion_primitives/)
- An adaptive multi-resolution state lattice uses higher resolution in cluttered regions and coarser resolution in open ones, chosen by the complexity of the area. This is the closest conceptually ("more branching where cluttered"). I saw a snippet only, and the authors and venue are not verified. — [ResearchGate](https://www.researchgate.net/publication/297185755_An_Adaptive_Multi-resolution_State_Lattice_Approach_for_Motion_Planning_with_Uncertainty)
- State-lattice design literature notes that cluttered environments need dense connectivity while the number of primitives sets the branching factor. This tension is what C7 resolves online. — [arXiv 1810.07470](https://arxiv.org/pdf/1810.07470)
- Terrain-aware KEASL puts terrain-imposed velocity and acceleration constraints into the lattice search. That is environment-aware, but not clearance-based successor selection. I saw a snippet only. — [arXiv 2504.17889](https://arxiv.org/pdf/2504.17889)
- Clearance plus dispersion gives completeness conditions for primitive-based search. This is useful for arguing that pruning to top-K can lose completeness. — [arXiv 2103.14603](https://arxiv.org/pdf/2103.14603)
- A 2020 paper, "Learning to Use Adaptive Motion Primitives in Search-Based Planning for Navigation", exists on ResearchGate, but I could not verify its authors or venue (403). — [ResearchGate](https://www.researchgate.net/publication/343215060_Learning_to_Use_Adaptive_Motion_Primitives_in_Search-Based_Planning_for_Navigation)

### Inferences
- Precedent exists for each part of C7 separately: clearance in edge cost (Hybrid A*, cost-aware lattices), clearance changing primitive length (burs, variable-step Hybrid A*), resolution or density adapted to clutter (multi-resolution lattices), and pruning successors with a heuristic (E³MoP; generic beam search / partial-expansion A*). That last link is general search knowledge; I did not verify a source for it in this session.
- The specific combination appears new as far as I found: (a) a ranking score min(SDF(end),cap) + goal progress over a fixed kinodynamic library, (b) a branching factor K(d0) that is larger when narrow, inside (c) db-A* for a diff-drive robot, (d) designed for GPU per-bin blocks.
- C7's rule of more successors when narrow and fewer when open has the same sign as multi-resolution lattices (finer in clutter) and burs (bigger steps in the open). The idea of adapting to clearance is therefore not new. What is new is applying it to branching factor and successor ranking.

### Gaps
- No full-text check of E³MoP, MeshA*, the multi-resolution lattice, or KEASL.
- I did not search Chinese-language journals thoroughly. Many "improved Hybrid A*" papers vary steering-angle count with obstacle density, and a closer match may exist there (uncertain).

## Q3. GPU planners with adaptive expansion or pruning: do any pick successors by distance field?

### Takeaway
None of the GPU planners I checked uses a distance field to choose or limit successors. Kino-PAX/Kino-PAX+ sample controls at random and prune by region-best cost. PrismPlan uses an ESDF only for collision checking and edge clearance, with the clearance weight set to 0 in its experiments, and a fixed action set.

### Cited Findings
- **Kino-PAX: Perrault, Ho, Lahijanian, "Kino-PAX: Highly Parallel Kinodynamic Sampling-based Planner", IEEE RA-L 2025 (arXiv 2409.06807).** Massively parallel GPU tree growth. Reports about 10 ms on a desktop GPU and about 100 ms on an embedded GPU. — [arXiv](https://arxiv.org/pdf/2409.06807)
- **Kino-PAX+: Perrault, Ho, Lahijanian, arXiv 2602.02846, 2026.** Hypercube regions keep the best node per region. PruneNodes sorts nodes into active, inactive, and terminal sets, and inactive nodes are reactivated after I_max. Each active node is expanded λ times with randomly sampled (u, dt). It uses no SDF or distance field in selection, pruning, or successor generation, and collision checking is binary. Clearance δ appears only in the δ-robustness analysis. — [arXiv html](https://arxiv.org/html/2602.02846v1)
- **PrismPlan: Hong Wu, ChaoXuan Liu, ShuJie Wang (XiaoYu Brain), "PrismPlan: A Shared GPU Substrate for Motion Planning Across Paradigms", arXiv 2610.23884, Sep 2026.** Its search planners (MHA*, wPA*SE) keep the OPEN list on the CPU and batch successor edges to the GPU, which returns {valid, cost, clearance}. The authors say "We do not claim a GPU-resident frontier". The ESDF is used for collision. The clearance weight is zero in the reported runs. The discretized action set is fixed, and no adaptive branching is described. Pages 100k–127k of the HTML were not read. — [arXiv html](https://arxiv.org/html/2610.23884); [abs](https://arxiv.org/abs/2610.23884)
- Other GPU planners (pRRTC, cpRRTC, cuRobo, and GPU convex-set computation) are cited in search results. None of them was reported to select successors by distance field, but I did not check their full texts. — [cpRRTC arXiv 2505.06791](https://arxiv.org/abs/2505.06791); [cuRobo integration arXiv 2508.04146](https://arxiv.org/pdf/2508.04146v2)

### Inferences
- A GPU kinodynamic search that has a GPU-resident per-bin expansion and SDF-ranked, clearance-adaptive top-K successors would be distinct from Kino-PAX+, which uses random controls and region pruning, and from PrismPlan, which uses a CPU frontier, a fixed action set, and ESDF only for validity.
- For GPU planners, a variable K changes the per-block workload. The thesis should discuss warp divergence and load balance; this is a design point that prior GPU planners do not address.

### Gaps
- I did not inspect cuRobo's graph planner or GPU MPPI coarse-planner integrations in detail. I found no evidence of distance-field successor selection there, but I did not exhaustively verify this.

## Q4. Distant related work: sampling-based planning that adapts to clearance

### Takeaway
Sampling-based narrow-passage methods bias where samples go (toward the medial axis or near obstacles, or into narrow passages). Dynamic-domain RRT and adaptive-step RRT variants adapt the sampling domain or extension step to local obstacle geometry. These are conceptual ancestors of "adapt effort to clearance", but none of them selects primitives in a graph search.

### Cited Findings
- **MAPRM: Wilmarth, Amato, Stiller, ICRA 1999, pp. 1024–1031.** Retracts samples onto the medial axis (the maximum-clearance skeleton) to increase samples in corridors. It is clearance-based. — [Parasol page](https://parasollab.web.illinois.edu/papers/Wilmarth-maprpw-1999/); [UIUC experts](https://experts.illinois.edu/en/publications/maprm-a-probabilistic-roadmap-planner-with-sampling-on-the-medial/)
- **Gaussian sampling: Boor, Overmars, van der Stappen, ICRA 1999, pp. 1018–1023.** Samples pairs at a Gaussian distance and keeps the free one when the other is in collision, which concentrates samples near obstacle boundaries. I verified this only through a reference list and course slides. — [WPI slides](https://users.wpi.edu/~zli11/teaching/rbe550_2017/slides/8-Sampling-based%20Planning02.pdf)
- **Bridge test: Hsu et al. ICRA 2003; Sun, Hsu, Jiang, Kurniawati, Reif, IEEE T-RO 2005.** Raises sample density in narrow passages using local-geometry tests. — [T-RO 2005 PDF](https://adacomp.comp.nus.edu.sg/wp-content/uploads/2016/01/tro05.pdf)
- **OBPRM (Amato et al., WAFR 1998)** samples near obstacle surfaces. This is from my own knowledge and was not verified this session.
- **Dynamic-Domain RRT: Yershova, Jaillet, Siméon, LaValle, ICRA 2005, pp. 3856–3861.** Restricts the sampling domain near nodes adjacent to obstacles. The adaptive tuning companion paper is Jaillet et al., IROS 2005. — [UIUC experts](https://experts.illinois.edu/en/publications/dynamic-domain-rrts-efficient-exploration-by-controlling-the-samp/); [LaValle pubs](https://lavalle.pl/rrtpubs.html)
- **Adaptive-step RRT:** many (mostly regional-journal) papers set the RRT step from the distance to the nearest obstacle: small near obstacles, large in open space. — [UAV improved RRT arXiv 2508.14096](https://arxiv.org/pdf/2508.14096); [Adaptive Stepsize RRT for open-chain robots (Korea Univ.)](https://pure.korea.ac.kr/en/publications/an-adaptive-stepsize-rrt-planning-algorithm-for-open-chain-robots/)
- A review notes that clearance-based sampling helps with execution uncertainty but that clearance queries are often expensive. — [Orthey et al. 2024 review](https://www.kavrakilab.org/publications/orthey2024-review-sampling.pdf)

### Inferences
- The ones that adapt to clearance or obstacle proximity are MAPRM (maximizes clearance), Gaussian, bridge, and OBPRM (sample near obstacles or in narrow passages), DD-RRT (domain shrinks near obstacles), and adaptive-step RRT (step proportional to clearance). The thesis should acknowledge this whole family under "allocate more search effort where it is narrow".

### Gaps
- I did not verify the OBPRM citation or the full Gaussian-sampling text this session.

## Q5. Context: two-stage pipelines (coarse kinodynamic search → MPPI or trajectory optimization), Jackal/BARN

### Takeaway
"Coarse search, then optimization" is standard: Hybrid A* followed by CG smoothing, BARN stacks of global search plus local optimizer, and MPPI as a local refiner. A two-stage pipeline is not novel in itself.

### Cited Findings
- Hybrid A* followed by CG smoothing is the original two-stage design. — [AAAI-08 WS PDF](https://cdn.aaai.org/Workshops/2008/WS-08-10/WS08-10-006.pdf)
- BARN baselines pair a Dijkstra global planner with various local planners in move_base. A 2023 BARN team ran A* on a discrete SE(2)+velocity lattice with arcs from parameterized trajectory generators, plus a reactive follower. — [BARN 2023 lessons, arXiv 2308.03205](https://arxiv.org/pdf/2308.03205); [BARN 2024 report arXiv 2407.01862](https://arxiv.org/html/2407.01862v1)
- Decremental Dynamics Planning (DDP) integrates MPPI as a local planner and reportedly took 2nd place in the 2025 BARN Challenge. — [arXiv 2503.20521](https://arxiv.org/pdf/2503.20521); [BARN25 report](https://people.cs.gmu.edu/~xxiao2/papers/barn25_report.pdf)
- Path-tracking Hybrid A* plus hierarchical MPC for agricultural vehicles is another instance of the same pattern. — [arXiv 2411.14086](https://arxiv.org/pdf/2411.14086)

### Inferences
- The thesis should present the iDb-A* + MPPI pipeline as context or engineering, not as a contribution. C7's claim should be confined to the expansion policy.

### Gaps
- I did not find a specific "GPU kinodynamic search followed by GPU MPPI on BARN" paper, but the search was brief.

## Summary for report writer: closest prior works, novelty, wording

Closest prior works, in order:
1. Kraljusic et al. 2025 (arXiv 2507.01198): distance-based adaptive primitives (burs) in ARA*. Clearance sets primitive length, not the successor count or ranking. It targets manipulators and is kinematic.
2. Dolgov et al. 2008/2010 Hybrid A*: Voronoi field as cost and smoothing term, with a fixed steering set. Its state-dependent analytic-expansion frequency is driven by cost-to-goal, not clearance.
3. Adaptive-resolution or variable-step lattice and Hybrid A* variants (multi-resolution state lattice; Che et al., Sensors 2026, which adapts step size by corridor section): adapt resolution or step in clutter, with a fixed steering count.
4. Kino-PAX+ 2026 and PrismPlan 2026: GPU planners with pruning (region-best) or fixed action sets. Neither uses distance-field successor selection.
5. Distant: MAPRM, Gaussian, bridge, OBPRM, DD-RRT, adaptive-step RRT (clearance-adaptive sampling).

Novelty: **medium**. The general idea of adapting search effort or resolution to clearance is well established. The specific mechanism appears unreported in what I found: a clearance-adaptive branching factor K(d0) combined with SDF-plus-progress ranking of a fixed kinodynamic primitive library inside db-A*, and designed to map onto per-bin GPU blocks. My searches were limited, so I cannot rule out Chinese-journal or unpublished variants.

Suggested wording: "We propose a clearance-adaptive successor selection rule for motion-primitive search: candidate primitives are ranked by capped end-point clearance and goal progress, and the branching factor is modulated by the local SDF value, concentrating expansions in narrow regions. To our knowledge, prior clearance-aware planners use distance information in the cost (e.g., Hybrid A*'s Voronoi field), to adapt primitive length/resolution (e.g., distance-based adaptive primitives, multi-resolution lattices), or to bias sampling (e.g., MAPRM, bridge test), rather than to set the number and ranking of expanded kinodynamic primitives."

Do NOT claim:
- That clearance-guided or clearance-adaptive planning is new, or that you are "the first to use SDF/clearance in successor generation". Burs and variable-step Hybrid A* adapt primitives to obstacle distance.
- That top-K successor pruning is new. It is beam search or partial expansion in general (this link is general knowledge and was not verified this session).
- That the method keeps completeness or optimality. Top-K pruning gives up resolution completeness; see the clearance/dispersion completeness results in arXiv 2103.14603.
- That the 20–200x speedup generalizes. It was measured on BARN narrow mazes (barn0/4/5, 1 rep) against the same planner without pruning, not against other planners.
- That the GPU version is novel or faster, until it is implemented. Today it is a CPU prototype targeting GPU.
- That the coarse-search-then-MPPI pipeline is a contribution.
