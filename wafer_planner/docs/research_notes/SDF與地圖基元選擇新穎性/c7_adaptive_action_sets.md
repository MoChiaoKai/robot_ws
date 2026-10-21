# C7: SDF-based primitive selection during expansion. Prior work on adaptive action sets and branching factor

Contribution being judged (C7): In db-A* with motion primitives binned by start (v,ω), each node expansion scores every candidate primitive as min(SDF(end), 1 m) + straight-line progress toward the goal, and expands only the top K. K is linearly interpolated from the SDF value at the node: K_narrow when d0 ≤ 0.3 m, K_open when d0 ≥ 0.8 m. More successors in narrow places, fewer in open space. Reported effect on BARN: time to first solution fell from 170–280 s to 1–8 s, with equal or better cost. An ablation separating the clearance term from the progress term is in progress.

## Q1: Multi-resolution and graduated-fidelity lattices. Do any adapt the action set to clearance or a distance field?

### Takeaway
Classic multi-resolution lattices adapt the action set by distance to the robot or goal (Likhachev & Ferguson) or by a "where it matters" fidelity map (Pivtoraiko & Kelly). The closest prior work is González-Sieira et al. (ICRA 2019). During node expansion, their planner picks between coarse and fine primitives using the resolution of an obstacle-adaptive (octree) map and a collision-probability check. That is environment-complexity-adaptive action selection during expansion, the same principle as C7, but it changes primitive length/resolution rather than ranking primitives and changing how many are kept.

### Cited Findings
- **Likhachev & Ferguson, "Planning Long Dynamically-Feasible Maneuvers for Autonomous Vehicles"**: RSS 2008 (pp. 214–221) and IJRR vol. 28 no. 8, pp. 933–945, 2009. — [CMU RI page](https://www.ri.cmu.edu/?p=109724); [RSS PDF](https://www.roboticsproceedings.org/rss04/p28.pdf)
  - Verbatim from the RSS PDF: "we use a high-resolution action space in the vicinity of the robot and the goal, and a low-resolution action space elsewhere." Footnote 2: "if the (x, y) location of a state is not within some distance d of the vehicle or goal, its action set is the low-resolution set." — [RSS PDF](https://www.roboticsproceedings.org/rss04/p28.pdf)
  - The low-resolution action set is a strict subset of the high-resolution set (A_l ⊂ A_h). The paper says this "decreases the branching factor of the graph constructed by the search". — [RSS PDF](https://www.roboticsproceedings.org/rss04/p28.pdf)
  - The paper also notes that "this action space represents the branching factor of the subsequent graph search", so the set has to balance flexibility against tractability. — [RSS PDF](https://www.roboticsproceedings.org/rss04/p28.pdf)
  - The selection criterion is distance to the vehicle or goal, **not** obstacle clearance. Within each region the set is fixed and the primitives are not scored.
- **Pivtoraiko & Kelly, graduated fidelity**: "Differentially Constrained Motion Replanning Using State Lattices with Graduated Fidelity" (IROS 2008) and "Graduated Fidelity Motion Planning" (SoCS 2011 abstract). Both vary lattice resolution, using "higher fidelity where it matters most", and were applied to rovers at the JPL Mars Yard. — [SoCS](https://ojs.aaai.org/index.php/SOCS/article/view/18217); [CMU RI IROS 2008](https://www.ri.cmu.edu/?p=10096)
  - UNCERTAIN: I could not read the full text, so I did not verify what defines "where it matters" (probably around the robot's current location for replanning, not clearance). The JFR 2009 paper "Differentially constrained mobile robot motion planning in state lattices" (Pivtoraiko, Knepper, Kelly) is the well-known JFR reference, but I did not open it in this session.
- **González-Sieira, Mucientes, Bugarín, "Graduated Fidelity Lattices for Motion Planning under Uncertainty"**, ICRA 2019, arXiv 1905.13531. — [arXiv](https://arxiv.org/abs/1905.13531); [ar5iv full text](https://ar5iv.arxiv.org/html/1905.13531)
  - Abstract: "the fidelity adapts to the complexity of the environment". — [arXiv](https://arxiv.org/abs/1905.13531)
  - The successor function (Alg. 3) makes this choice **during node expansion**. For each group of primitives it tries the longest maneuver first and keeps the first one that passes two checks: (a) the combined size of the source and destination map cells, from an octree of the obstacle map, is at least the distance between the states, and (b) collision probability is zero given pose uncertainty and the real robot shape. The stated aim: "use high fidelity only in those areas which require complex maneuvering". — [ar5iv](https://ar5iv.arxiv.org/html/1905.13531)
  - An earlier ResearchGate entry from the same line of work, "An Adaptive Multi-resolution State Lattice Approach for Motion Planning with Uncertainty", is described in search snippets as using a coarser lattice where open space allows long primitives and a Mahalanobis distance to obstacles. UNCERTAIN: the page returned 403, so I did not verify it. — [ResearchGate](https://www.researchgate.net/publication/297185755_An_Adaptive_Multi-resolution_State_Lattice_Approach_for_Motion_Planning_with_Uncertainty)

### Inferences
- The idea "use more or finer actions where the environment is complex, fewer or coarser where it is open" predates C7. González-Sieira 2019 does this during expansion, driven by obstacle structure. C7 cannot claim the principle.
- What differs in C7: (1) the signal is a continuous Euclidean SDF value at the node, not octree cell size or distance to start/goal; (2) primitives are ranked by a per-primitive score (end-point clearance plus goal progress) and the top K kept, rather than switching between resolution levels or primitive lengths; (3) it is applied inside db-A*, where primitives come from a precomputed, non-lattice library binned by (v,ω) and cannot be organized into nested resolution levels as easily.

### Gaps
- Full text of the Pivtoraiko & Kelly graduated-fidelity papers was not read, so the fidelity criterion is unverified.
- The IJRR 2009 version of Likhachev & Ferguson was not opened; the quotes come from the RSS 2008 version, which has the same title and method.

## Q2: Adaptive dimensionality and adaptive-length primitives

### Takeaway
Adaptive dimensionality (Gochev et al.) adapts state-space dimensionality, not the per-node branching factor from clearance. Several recent Hybrid A* variants adapt step or rollout length to obstacle proximity. That is closely related in spirit to C7, but those works change primitive length, not how many successors are kept.

### Cited Findings
- **Gochev, Cohen, Butzke, Safonova, Likhachev, "Path Planning with Adaptive Dimensionality"**, SoCS 2011, pp. 52–59, DOI 10.1609/socs.v2i1.18204. Title verified. The state space is kept high-dimensional only where feasibility requires it, with completeness and a bounded-suboptimality guarantee. Tested on 3D vehicle navigation and a 7-DOF PR2 arm. — [AAAI OJS](https://ojs.aaai.org/index.php/SOCS/article/view/18204); [CMU RI](https://www.ri.cmu.edu/publications/path-planning-with-adaptive-dimensionality)
- Follow-up: "Incremental Planning with Adaptive Dimensionality", ICAPS 2013, by Gochev, Safonova, Likhachev. — [CMU RI](https://www.ri.cmu.edu/?p=109542)
- **RaA\* (UAV, anytime A\* with adaptive variable step)**: "Anytime algorithm based on adaptive variable-step-size mechanism for path planning of UAVs", Chinese Journal of Aeronautics (ScienceDirect), 2024. According to the search snippet, it switches to variable-step expansion only when fixed-step expansion finds no collision-free neighbors, with step size tied to the distance to the nearest obstacle in each direction. UNCERTAIN: snippet only, full text not read. — [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S1000936124003674)
- **"An Adaptive Bounded Hybrid A\* Planner for Autonomous Mining Trucks in Confined Unstructured Mining Environments"**, Sensors 26(18):5720, 2026. According to the search snippet, rollout length is set from local obstacle proximity, maneuver margin and curvature: longer in open areas, shorter in constrained ones. UNCERTAIN: the MDPI page returned 403, and authors and formula were not verified. — [MDPI](https://www.mdpi.com/1424-8220/26/18/5720)
- **Improved Hybrid A\* for parking (Springer chapter)**: per the snippet, it uses the number of collision-free children of a parent as a proxy for obstacle density and adjusts arc length online. UNCERTAIN: snippet only. — [Springer](https://link.springer.com/chapter/10.1007/978-981-95-4049-5_9)
- **GCHybridA\*** (Sensors 2026, doi 10.3390/s26020379): safe corridor plus an adaptive step, 1.5 m near targets and 3 m elsewhere. It reports 83.7% fewer node expansions than Hybrid A*. The step depends on distance to targets, not clearance (from the snippet). — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12846108/)

### Inferences
- Adapting step or primitive length to obstacle distance is a recurring pattern in applied Hybrid A* papers, with many incremental 2024–2026 variants. A reviewer could reasonably see C7 as "the branching-factor counterpart" of these. C7 adapts the number of successors per node (K) and ranks them, rather than their length. I found no paper that varies successor **count** continuously as a function of an SDF value with a clearance-plus-progress ranking, but the search was not exhaustive (see Gaps).

### Gaps
- No search was done in Chinese-language journals, where many Hybrid A* variants appear.
- The term "adaptive-length primitives" did not produce a canonical reference.

## Q3: Successor pruning and limited branching (beam search, db-A* limit_branching_factor, SAIL/SLOPE, PEA*/EPEA*)

### Takeaway
Limiting the successors per expansion is a well-known technique: beam search, PEA*/EPEA*, db-A*'s own limit_branching_factor and max_k, and learned pruning (SLOPE). None of these makes the limit depend on local clearance. Stock db-A* already has a branching cap, but it applies a fixed number to a randomly shuffled candidate list.

### Cited Findings
- **db-A\*** (Hönig, Ortiz-Haro, Toussaint), arXiv 2203.11108, "db-A*: Discontinuity-bounded Search for Kinodynamic Mobile Robot Motion Planning". Venue (IROS 2022 per my recollection) was NOT confirmed in this session. — [arXiv](https://arxiv.org/abs/2203.11108)
- **iDb-A\*** (Ortiz-Haro, Hönig, Hartmann, Toussaint), arXiv 2311.03553. The text says "motions are expanded in a random order". The earlier conference version estimated the discontinuity bound "based on a desired approximate branching factor"; this version uses geometric schedules for the primitive count and δ. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2311.03553)
- **Local code check of dynoplan (the db-A* implementation the thesis builds on).**
  - `include/dynoplan/dbastar/options.hpp:130`: `int limit_branching_factor = 20; // Limit on branching factor to encourage more deep search`.
  - `src/dbastar/dbastar.cpp:852–979`: counts *novel* successors added (`num_expansion_best_node++`) and breaks once the count reaches `limit_branching_factor`.
  - `expand_lazy` in `dbastar.hpp`/`tdbastar.hpp`: candidates come from a nearest-neighbor radius query (`nearestR(..., delta)`), are optionally `std::shuffle`d, then capped at `max_k`.
  - So the stock limit is fixed, applied in random order, and ignores clearance and goal. The thesis's BARN result yamls set `limit_branching_factor: 1000000`, which disables it.
  - Source: local files under /home/mo/robot_ws/dynoplan.
- **PEA\*** (Yoshizumi, Miura, Ishida, 2000). It generates all children but keeps only those whose f equals the parent's f, then re-inserts the parent with its next-best f, to reduce surplus nodes when the branching factor is large. The 2000 venue (AAAI) was not confirmed from a primary page. **EPEA\***: Goldenberg, Felner, Stern, Sharon, Sturtevant, Holte, Schaeffer, JAIR 2014; it generates only the children with f = f(n), using domain knowledge. An earlier version, "Partial-Expansion A* with Selective Node Generation", appeared at AAAI/SoCS 2012. — [JAIR](https://jair.org/index.php/jair/article/view/10882); [Holte PDF](https://webdocs.cs.ualberta.ca/~holte/Publications/JAIR2014-EPEAstar.pdf); [AAAI 2012](https://dx.doi.org/10.1609/aaai.v26i1.8137)
  - Unlike C7, PEA*/EPEA* defer children rather than discard them, so they stay complete and optimal. They select by f-value, not clearance.
- **SaIL**: Bhardwaj, Choudhury, Scherer, "Learning Heuristic Search via Imitation", CoRL 2017, PMLR 78:271–280. It learns which open-list node to *expand* by imitating clairvoyant oracles. It does not prune successors. — [PMLR](https://proceedings.mlr.press/v78/bhardwaj17a.html)
- **SLOPE**: Bokan, Ajanović, Lacevic, "SLOPE: Search with Learned Optimal Pruning-based Expansion", ICAPS 2024 workshop (Bridging Planning and RL), arXiv 2406.04935. It learns each node's distance from a possible optimal path and prunes unfavorable child nodes so they never enter the open list. It does worse on maze and gaps+forest maps, and SLOPER tunes the threshold per map. — [arXiv](https://arxiv.org/abs/2406.04935)
- Beam search (keep the best-K successors under a scoring function) is textbook. I did not look up a specific primary reference.

### Inferences
- "Expand only the top-K successors under a heuristic score" is beam-style local pruning: not novel as a mechanism, and incomplete. C7 should be framed as a db-A* expansion policy, not as a new search algorithm.
- SLOPE is the closest "prune children by learned closeness to the optimal path" work. C7's score is hand-crafted (clearance plus progress) and needs no training. SLOPE's reported weakness on mazes is a useful contrast, since C7 specifically targets narrow mazes.
- C7's specific combination is not covered by any source I found: a continuous **clearance-dependent K** (more successors in narrow regions), plus a ranking by **end-point SDF clearance plus progress**, inside **db-A\*** with (v,ω)-binned primitive libraries.
- Interesting design inversion: Likhachev & Ferguson and graduated fidelity put the **denser** action set where precision is needed; C7 does the same (larger K when narrow). Present this as consistent with the established principle, not as a reversal.

### Gaps
- I did not find a paper with exactly "branching factor as a function of distance-field value". Absence of evidence after about 17 searches and fetches is not proof. The best remaining place to check would be the SBPL/Likhachev group's "adaptive action" work (for example, Cohen et al., "Planning single-arm manipulations with n-arm robots", which uses adaptive motion primitives that are generated when near the goal, not by clearance; not verified this session) and Chinese Hybrid A* literature.

## Synthesis: closest prior works, novelty rating, wording, what NOT to claim

### Takeaway
Novelty is **medium-low** for the mechanism and **medium** for the specific combination and its empirical effect in db-A*. The principle (environment-adaptive action resolution, top-K successor pruning) is established. C7's specific formulation is new as far as this search found, as is its integration and the large speedup on BARN: continuous SDF-driven K plus clearance-and-progress ranking in discontinuity-bounded search.

### Closest prior works (ranked)
1. González-Sieira, Mucientes, Bugarín, ICRA 2019, arXiv 1905.13531. Chooses primitive fidelity during expansion according to obstacle-adaptive map resolution and collision probability. Difference: it switches length/resolution, while C7 ranks primitives and varies their count; it uses octree cell size, while C7 uses a continuous SDF; theirs is uncertainty-aware state-lattice search, C7's is db-A*. — [arXiv](https://arxiv.org/abs/1905.13531)
2. Likhachev & Ferguson, RSS 2008 / IJRR 2009. Dense versus sparse action sets with A_l ⊂ A_h, explicitly framed as reducing the branching factor. Difference: the criterion is distance to start/goal, not clearance; the set is binary, not continuous; there is no per-primitive scoring. — [RSS PDF](https://www.roboticsproceedings.org/rss04/p28.pdf)
3. Pivtoraiko & Kelly, graduated fidelity, IROS 2008 / SoCS 2011. Varies lattice fidelity "where it matters most". Difference: the criterion was not verified, and the method is lattice-resolution based. — [SoCS](https://ojs.aaai.org/index.php/SOCS/article/view/18217)
4. Successor-limiting search: PEA*/EPEA* (JAIR 2014), SLOPE (2024), and db-A*'s own fixed limit_branching_factor with random order. Difference: none of them makes the limit depend on local clearance. PEA* is lossless, SLOPE is learned, and db-A*'s limit is fixed and random. — [JAIR](https://jair.org/index.php/jair/article/view/10882); [arXiv SLOPE](https://arxiv.org/abs/2406.04935)
5. Obstacle-proximity-adaptive step length in Hybrid A* (RaA* 2024; adaptive bounded Hybrid A* for mining trucks 2026, details unverified). Difference: these adapt primitive length, not successor count or ranking. — [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S1000936124003674); [MDPI](https://www.mdpi.com/1424-8220/26/18/5720)

### Suggested wording
- "We propose a clearance-adaptive successor selection policy for db-A*: at each expansion, candidate primitives are ranked by end-point clearance (from a precomputed SDF) and goal progress, and the number expanded, K, is interpolated from the local clearance, so more successors are expanded in narrow passages and fewer in open space."
- "This extends the idea of environment-adaptive action resolution [Likhachev & Ferguson 2009; Pivtoraiko & Kelly; González-Sieira et al. 2019] from discrete resolution levels to a continuous, distance-field-driven branching factor, and replaces db-A*'s fixed, randomly ordered branching limit with an informed one."
- Report it as an empirical engineering contribution, with the clearance-versus-progress ablation as evidence of which term matters.

### What NOT to claim
- Do not claim to be "the first to adapt the action set or branching factor to the environment". Multi-resolution and graduated-fidelity lattices, especially González-Sieira 2019, do this.
- Do not claim to be the first to limit or prune successors. Beam search, PEA*/EPEA*, SLOPE, and db-A*'s own `limit_branching_factor` and `max_k` already do.
- Do not claim completeness, bounded suboptimality, or optimality preservation. Top-K pruning discards successors permanently, unlike PEA*. Db-A* is already incomplete for δ>0, and C7 adds a further, heuristic source of incompleteness.
- Do not frame "equal or better cost" as a general property. It is an empirical result on BARN (barn0/4/5, one rep), not a guarantee.
- Do not claim the speedup comes from clearance awareness until the ablation separates it from the progress term. Progress-only top-K is essentially greedy beam pruning and may account for much of the gain.
- Compare against the stock baseline: db-A* with `limit_branching_factor` set to a comparable K (random order). The thesis runs used 1e6, which disabled the limit, so a reviewer will ask whether a plain fixed cap gets most of the speedup.
