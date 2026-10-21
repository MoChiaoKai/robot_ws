# C1/C2 novelty: data-driven / environment-adapted motion primitive libraries for kinodynamic & lattice planning

Scope: closest prior work for (C1) quantifying low utilization of uniformly sampled primitive libraries in narrow mazes, and (C2) environment-distribution-matched primitive generation for db-A*/iDb-A* (Jackal, 2nd-order unicycle, BARN). Search budget ~17 tool calls; items marked [UNVERIFIED] were not confirmed against a primary page in this session.

## Q1. What did db-A* / iDb-A* do for primitive generation, and did the Hönig group follow up with learned/diffusion primitives?

### Takeaway
db-A* / iDb-A* generate primitives in a way that ignores the environment: they sample start/goal states uniformly at random, solve each pair as a two-point BVP with trajectory optimization, split the results into pieces of random length, and (in db-A*) order them greedily to minimize dispersion. During planning they also extract primitives from optimized solutions. The closest prior work to C2 is the group's own follow-up, "Accelerating db-A* for Kinodynamic Motion Planning Using Diffusion" (Franke, Moldagalieva, Hanfeld, Hönig, arXiv 2025). It trains diffusion models on randomly cut segments of planner solutions to random problem instances and conditions them on coarse environment statistics.

### Cited Findings
- **db-A*** (Hönig, Ortiz-Haro, Toussaint; arXiv 2203.11108, 2022; WAFR 2022 [UNVERIFIED venue, not on the arXiv page fetched]):
  - Primitives are generated offline by sampling random start and goal configurations in free space. The authors avoid random control propagation because it gives a worse primitive distribution.
  - Each pair is solved as a two-point BVP with KOMO, using a linear search over the time horizon, and the motion is split into pieces.
  - Primitives are ordered with an iterative greedy method that approximately minimizes dispersion: each new primitive maximizes its minimum distance to the already-selected ones, measured at start and end states. This is farthest-point sorting.
  - ExtractPrimitives pulls valid sub-trajectories from optimizer output during planning.
  - [db-A* (ar5iv)](https://ar5iv.labs.arxiv.org/html/2203.11108)
- **iDb-A*** (Ortiz-Haro, Hönig, Hartmann, Toussaint; arXiv 2311.03553, Nov 2023; extends the db-A* conference paper):
  - Primitives are "independent of the collision-free space and the start and goal configurations." Start and goal are sampled uniformly at random.
  - Pairs are solved by nonlinear optimization with hierarchical time search and a trivial initial guess, then split into random-length pieces.
  - Primitives are added incrementally from a large library, growing by a factor of 1.5 per iteration. Sizes are per system, for example 100 initial primitives for unicycle1_v0 and 2000 for quadrotor_v0.
  - Generation takes 0.1–6 s per valid primitive, and several CPU-hours for the flying-robot sets, mostly spent on non-converging cases.
  - Solutions are split by ExtractPrimitives and added to the set; the authors note these are useful because they are computed "with full knowledge of the environment."
  - The paper uses no learning for primitive generation and admits that the number of primitives needed grows exponentially with state dimension.
  - Benchmark: 43 problems across 8 dynamical systems. Code: github.com/quimortiz/dynoplan.
  - [iDb-A* (ar5iv)](https://ar5iv.labs.arxiv.org/html/2311.03553); [arXiv](https://arxiv.org/abs/2311.03553v1)
- **Diffusion follow-up**: "Accelerating db-A* for Kinodynamic Motion Planning Using Diffusion", Julius Franke, Akmaral Moldagalieva, Pia Hanfeld, Wolfgang Hönig, arXiv 2503.05539 (v1 7 Mar 2025, v2 10 Mar 2025). The arXiv page lists no venue.
  - Diffusion models are "trained on randomly cut solution trajectories" obtained by "solving randomly generated problem instances with a kinodynamic motion planner" (kMP-db-A* with random primitives).
  - Conditioning inputs:
    - relative solution cost;
    - relative position of the segment within the solution;
    - environment width, height and obstacle density;
    - the non-translational parts of start and goal.
  - The environment enters only through these statistics; a richer workspace representation is listed as future work.
  - Training environments are random overlapping rectangular obstacles with a user-set density.
  - At planning time, 5·L_i primitives are generated and cached per iteration, starting from 100 primitives (ablation 100–250).
  - Reported gains are up to 30% in computation time and solution quality, on a 2nd-order unicycle and a car with trailer.
  - The paper reports no statistics on primitive utilization.
  - [arXiv abs](https://arxiv.org/abs/2503.05539); [arXiv HTML](https://arxiv.org/html/2503.05539)
- **Other group follow-ups that use precomputed primitives without learning them**:
  - db-CBS (Moldagalieva, Ortiz-Haro, Hönig; ICRA 2024; arXiv 2309.16445);
  - pc-dbCBS (arXiv 2505.10355);
  - db-LaCAM (arXiv 2512.06796).
  - I found no diffusion-generated primitives used inside db-CBS. [db-CBS](https://arxiv.org/pdf/2309.16445); [pc-dbCBS](https://arxiv.org/html/2505.10355v1); [db-LaCAM](https://arxiv.org/pdf/2512.06796v1)
- iDb-RRT (a related sampling-based variant) appears in NSF PAR listings. [NSF PAR](https://par.nsf.gov/search/author:%22Ortiz-Haro,%20Joaquim%22)

### Inferences
- C2's pipeline (sample → Crocoddyl BVP → farthest-point sort) is the db-A*/iDb-A* pipeline with the sampling distribution swapped out. The farthest-point sorting is inherited from db-A*, not new.
- The new elements are:
  - sampling from the empirical (v,ω) distribution of training solutions;
  - same-sign velocity and rest-endpoint rules;
  - 40% of primitives cut directly from training solutions;
  - a collision filter over training-map poses.
- The Franke et al. diffusion paper is the main threat to novelty: it also learns from cut solution segments of planner runs on a training distribution of environments. Differences from C2:
  - it uses a generative model conditioned on per-instance parameters rather than an explicit empirical (v,ω) marginal;
  - its training environments are random rectangle worlds, not BARN-like narrow mazes;
  - it does no collision-based filtering against the training maps;
  - it does not report utilization;
  - it does not ablate which factor (distribution vs. segments) matters.
- Taking 40% of primitives as training-solution segments is close to iDb-A*'s ExtractPrimitives (online, same problem) and to Franke et al.'s randomly cut solutions (offline, training problems). C2 should present this part as a variant of those, not as new.

### Gaps
- I did not verify the formal venue of db-A* (believed WAFR 2022) or iDb-A* (possibly IJRR/T-RO later), nor whether Franke et al. 2025 was later accepted at a conference.
- I did not check the dynoplan repo for the exact sort code (farthest-point vs. other).

## Q2. Lattice control-set design (Pivtoraiko & Kelly; Bergman/Ljungqvist/Axehill; Botros & Smith; Likhachev): was the set ever adapted to an environment distribution or to usage statistics?

### Takeaway
Classical lattice control-set design optimizes for geometric reachability or spanning (minimal or t-spanning sets) and for vehicle parameters, not for an environment distribution. The one clear data-driven exception is De Iaco, Smith & Czarnecki (IEEE IV 2019), which learns a sparse lattice control set from a dataset of human-driven paths and tests on held-out data. It is conceptually the closest lattice-side analogue to C2.

### Cited Findings
- **Pivtoraiko, Kelly (IROS 2005)**:
  - The control set is meant to be a minimal set of primitive paths whose concatenations regenerate any lattice path. [CMU PDF](https://www.cs.cmu.edu/~alonzo/pubs/papers/iros05Planning.pdf)
  - Exact title believed to be "Generating near minimal spanning control sets for constrained motion planning in discrete state spaces" [UNVERIFIED wording].
- **Pivtoraiko, Knepper, Kelly (2007 CMU TR)**: path equivalence classes remove redundant paths while preserving expressiveness. [TR PDF](https://rpal.cs.cornell.edu/docs/PivEtal_TR_2007.pdf)
- **Pivtoraiko et al., "DL" algorithm**: finds a subset of the control set with the same reachability within a multiplicative arc-length factor. It "does not rely on data", only on the structure of the control set. This characterization comes from De Iaco et al. [De Iaco et al. PDF](https://ece.uwaterloo.ca/~sl2smith/papers/2019IV-Learning_Lattice_Planners.pdf)
- **Bergman, Ljungqvist, Axehill, "Improved Optimization of Motion Primitives for Motion Planning in State Lattices"** (arXiv 1810.07470; submitted to IEEE IV 2019):
  - The user selects maneuver types, and the algorithm optimizes both the motions and their endpoint boundary conditions.
  - Primitives can be re-optimized quickly when vehicle parameters change, such as load or trailer geometry.
  - Primitives are adapted to system parameters, not to environments or usage. [arXiv](https://arxiv.org/abs/1810.07470)
- **Bergman et al., "Improved Path Planning by Tightly Combining Lattice-based Path Planning and Numerical Optimal Control"** (arXiv 1903.07900; IEEE T-IV 2020 per LiU listing): a lattice planner followed by OCP refinement, analogous to db-A* followed by optimization. [arXiv](https://arxiv.org/pdf/1903.07900)
- **Lattice planning for a general 2-trailer system** (arXiv 1703.03616, Ljungqvist et al. [authors UNVERIFIED]):
  - The primitive set is pruned by removing primitives that combinations of others can replicate within a cost factor m = 1.2.
  - This gives about a 20% reduction, from 4096 to 3296 primitives.
  - The pruning is structural, not usage-based. [arXiv](https://arxiv.org/pdf/1703.03616)
- **Botros & Smith, "Computing a Minimal Set of t-Spanning Motion Primitives for Lattice Planners"** (IROS 2019; arXiv 1903.10483):
  - formulated as an MILP and shown to be NP-complete;
  - yields far fewer primitives than heuristic methods.
  - A later multi-start / spatio-temporal extension (arXiv 2107.11467; IEEE T-ITS) is also optimality-based, not data-based.
  - [arXiv 1903.10483](https://arxiv.org/pdf/1903.10483); [IROS PDF](https://ece.uwaterloo.ca/~sl2smith/papers/2019IROS-Minimal_T_Spanning.pdf); [arXiv 2107.11467](https://arxiv.org/abs/2107.11467v3)
- **Dispersion-minimizing primitives** (arXiv 2103.14603): the primitive set is chosen to minimize reachable-state dispersion with the fewest vertices. The criterion is environment-agnostic. [arXiv](https://arxiv.org/pdf/2103.14603)
- **De Iaco, Smith, Czarnecki, "Learning a Lattice Planner Control Set for Autonomous Vehicles"** (IEEE IV 2019; arXiv 1903.02044):
  - Learns a sparse, task-specific control set from a dataset of vehicle paths, using a Fréchet-like score plus a sparsity objective, by selecting from a dense set of 311 cubic spirals.
  - Learned sets have 57–109 actions, versus 194 for the DL baseline.
  - Data: 213 human-driven roundabout paths, plus 100 synthetic lane scenarios.
  - Uses an 85/15 train/test split.
  - Planning is up to 4.31× faster than the prior state-of-the-art set.
  - [arXiv](https://arxiv.org/abs/1903.02044); [ar5iv](https://ar5iv.labs.arxiv.org/html/1903.02044)
- **Cohen et al., "Planning for Manipulation with Adaptive Motion Primitives"** (ICRA 2011, Likhachev group):
  - Uses static primitives of variable dimensionality plus on-the-fly analytic primitives.
  - Adaptivity is per-state, not learned from a distribution of environments. [CMU RI](https://www.ri.cmu.edu/publications/planning-for-manipulation-with-adaptive-motion-primitives)

### Inferences
- De Iaco et al. is the closest classical precedent for "fit the control set to the data distribution of the target domain, train/test split". It differs from C2 in four ways:
  - it uses geometric lattice paths (cubic spirals) without velocity states;
  - it uses human driving demonstrations rather than the planner's own solutions on training maps;
  - it selects a subset of a dense set rather than generating new primitives by optimization from a sampled (v,ω) distribution;
  - it targets structured roads, not cluttered narrow mazes.
- The lattice community's minimality and spanning criteria are environment-agnostic. C2 can position itself as complementary: "spanning-optimal is not usage-optimal in narrow mazes."

### Gaps
- I did not search Likhachev's SBPL lattice work for usage-based pruning.
- I did not verify the Pivtoraiko & Kelly JFR 2009 paper ("Differentially constrained mobile robot motion planning in state lattices").

## Q3. Data-driven / learned primitive libraries, experience-based planning, learned sampling distributions, learned action sets

### Takeaway
Experience-based planners (Lightning, Thunder, E-Graphs) reuse whole past paths or graphs rather than building a dynamics-level primitive library. Ichter et al. learn a conditional sampling distribution for sampling-based planners, which is conceptually the closest "learned distribution" idea. RL- or GA-based primitive generation and pruning exists (Goddard, Georgia Tech, 2023) for maneuver automata. None that I found builds a kinodynamic BVP-optimized primitive library from the empirical state distribution of solutions on training environments.

### Cited Findings
- **Lightning** (Berenson, Abbeel, Goldberg, "A Robot Path Planning Framework that Learns from Experience", ICRA 2012):
  - Plans from scratch in parallel with retrieving and repairing paths from a library.
  - A library manager decides whether to store new paths. [ROS news](https://www.ros.org/news/2012/06/announcing-the-lightning-ros-package-for-path-planning.html); [LightningROS](https://lightningros.sourceforge.io/)
- **Thunder** (Coleman, Sucan, Moll, Okada, Correll, "Experience-Based Planning with Sparse Roadmap Spanners"; arXiv 1410.1950, submitted to ICRA 2015):
  - Stores experience in a SPARS roadmap.
  - About an order of magnitude faster than Lightning, with 98.8% less memory after 10,000 trials. [arXiv](https://arxiv.org/abs/1410.1950)
- **E-Graphs** (Phillips, Cohen, Chitta, Likhachev, "E-Graphs: Bootstrapping Planning with Experience Graphs", RSS 2012):
  - Search-based; biases the heuristic toward prior paths.
  - Keeps bounded suboptimality relative to the original graph. [dblp](https://dblp.uni-trier.de/pid/97/1802); [Lazy validation of E-Graphs](https://ieeexplore.ieee.org/document/7139286)
- **Ichter, Harrison, Pavone, "Learning Sampling Distributions for Robot Motion Planning"** (ICRA 2018; arXiv 1709.05448):
  - A CVAE learns a non-uniform sampling distribution from demonstrations, conditioned on the planning problem.
  - Reports about an order-of-magnitude improvement in success rate and cost convergence. [arXiv](https://arxiv.org/pdf/1709.05448)
- **Goddard (Georgia Tech dissertation, 2023), "Autonomous Methods for Learning and Pruning Motion Primitives for Navigation and Adversarial Tasks"**:
  - Uses RL and genetic algorithms to generate primitive libraries and prune them to the most effective ones.
  - Targets maneuver automata and Hybrid A*. [GT repository](https://repository.gatech.edu/entities/publication/8b21bbd8-d848-44ad-b7fa-53831ba83ff0)
  - Related: "Selecting minimal motion primitive libraries with genetic algorithms" (OSTI 2311494) [details UNVERIFIED]. [OSTI](https://www.osti.gov/pages/biblio/2311494-selecting-minimal-motion-primitive-libraries-genetic-algorithms)
- **Pedrosa, Schneider, Flaßkamp (2022)**: learn motion primitive automata for autonomous driving and note that primitive selection is crucial for feasibility and performance. [UdS repository](https://universaar.uni-saarland.de/handle/20.500.11880/33661?locale=en)
- **POLAMP (RA-L 2022)**: an RL-learned steering function plugged into sampling- and lattice-based planners for a car-like robot in parking lots. [Search listing](https://rairi.frccsc.ru/publications/301) [details UNVERIFIED]
- **Survey on integrating ML with sampling-based planning** (arXiv 2211.08368): describes learned utility of primitives or samples conditioned on environment features, including per-region distributions. [arXiv](https://arxiv.org/pdf/2211.08368)
- **CHiMP project** (Finland): states that the choice of primitive set is "in most cases arbitrary" and proposes learning how to choose good primitive sets. This is a funding record, not a paper. [forskning.fi](https://forskning.fi/sv/results/funding/34548)
- **Tiger et al., "Enhancing Lattice-based Motion Planning with Introspective Learning and Reasoning"** (arXiv 2005.07385; DOI suggests RA-L 2021): learns how a controller executes each primitive, for safety margins. It does not select primitives. [arXiv](https://arxiv.org/abs/2005.07385)

### Inferences
- The idea "learn the distribution of where solutions live from training problems, then sample from it" is well established in sampling-based planning (Ichter 2018). C2's conceptual core therefore has precedent at the level of the general idea.
- What is new in C2 is applying it to a kinodynamic primitive library for a discontinuity-bounded search planner, using a simple explicit empirical (v,ω) marginal (no neural network), plus a narrow-maze collision filter.
- The experience-based methods store solution paths in configuration space and adapt them by repair. They do not generate a dynamics-level library, so they are only loosely related.

### Gaps
- I did not find or verify a paper titled exactly "learning to select motion primitives" for search-based planners.
- The full text of Goddard's methods was not read.

## Q4. Has anyone reported quantitative utilization statistics (fraction of library primitives used in solutions)?

### Takeaway
I found no prior paper reporting the fraction of a kinodynamic primitive library that appears in planner solutions, nor a "never usable" fraction in narrow environments. The closest items report library size reductions: pruning by redundancy (4096 → 3296) and learned sparse sets (311 → 57–109). Those are size comparisons, not usage histograms.

### Cited Findings
- **2-trailer lattice**: structural pruning, about 20% reduction (4096 → 3296). [arXiv 1703.03616](https://arxiv.org/pdf/1703.03616)
- **De Iaco et al.**: learned sets of 57–109 actions vs. 311 dense and 194 DL, with planning up to 4.31× faster. These are set sizes, not per-primitive usage counts. [ar5iv](https://ar5iv.labs.arxiv.org/html/1903.02044)
- **Botros & Smith**: minimal t-spanning sets are significantly smaller than heuristic ones. [arXiv](https://arxiv.org/pdf/1903.10483)
- **Franke et al. 2025 (diffusion db-A*)**: the full HTML reports no usage or utilization statistics. [arXiv HTML](https://arxiv.org/html/2503.05539)
- **iDb-A***: reports primitive counts per system and generation cost, but not usage fractions. [ar5iv](https://ar5iv.labs.arxiv.org/html/2311.03553)

### Inferences
- **C1 novelty: medium–high as an empirical finding.** The 0.1–0.9% utilization and the 28% never-usable share appear unreported for db-A*/iDb-A*-style random libraries. The general observation that dense or random sets are redundant is long known (the minimal control-set literature), so C1 should be framed as "first quantification for random-BVP kinodynamic libraries in narrow mazes" rather than "random libraries are redundant."
- **C2 novelty: medium.** Close precedents exist: diffusion primitives trained on cut solutions (Franke et al. 2025), data-learned lattice control sets with a train/test split (De Iaco 2019), and learned sampling distributions (Ichter 2018). C2 can still claim:
  - an explicit environment-distribution matching of the (v,ω) state marginal for a velocity-state (2nd-order) library;
  - narrow-maze-specific constraints (same-sign velocity, rest endpoints) and training-map collision filtering;
  - an ablation isolating distribution matching as the key factor;
  - a utilization-driven motivation (C1).
- **Suggested positioning**:
  - Frame C2 as a lightweight, non-neural, interpretable alternative to Franke et al.'s diffusion approach that targets cluttered or narrow environment families.
  - Compare explicitly and acknowledge Franke et al. as concurrent or closest work.
  - Credit iDb-A*'s ExtractPrimitives and Franke's cut solutions for the 40% solution-segment component.
  - Credit db-A* for the farthest-point ordering.
  - Ideally add a baseline that uses solution segments only, to show that the distribution sampling (not just the segment reuse) is what matters. The described ablation may already cover this.

### Gaps
- Searching for "utilization" is inherently hard, so a usage statistic could be buried in an experiments section I did not read, e.g., in SBPL or other lattice papers.
- I did not check post-2025 citations of Franke et al. for even closer follow-ups (e.g., environment-conditioned diffusion primitives in 2026). Recommend a Google Scholar "cited by" check on arXiv 2503.05539 before final submission.
