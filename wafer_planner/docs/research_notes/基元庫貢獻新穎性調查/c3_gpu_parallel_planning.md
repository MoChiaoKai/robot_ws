# C3: GPU-parallel search/lattice/kinodynamic planning and GPU-aware primitive library organization (novelty check)

Thesis C3 recap: a motion-primitive library for a CUDA db-A*-style planner (differential drive, state x,y,yaw,v,ω). Primitives binned by start (v,ω) into 7×9=63 bins; one node expansion = one 128-thread block trying that node's bin; per-bin capacity is a multiple of 32 (warp); capacity = floor 32 + extra ∝ sqrt(usage frequency on training maps); stratified by swept radius inside a bin; global ordering so every prefix covers all bins proportionally. Compared against equal-probability (quantile) bins (action diversity in common states ~160 → ~48). Restricting expansion to the node's own bin made SE(2)-invariant DB-A* tractable.

## Q1. Closest prior GPU-parallel search / lattice / kinodynamic planners (3–5 works)

### Takeaway
No prior work found designs a motion-primitive library around the GPU thread hierarchy. The closest prior works are: (1) McNaughton's GPU state-lattice DP (warp maps over *states* for a fixed action); (2) GA* (Zhou & Zeng 2015), which is generic GPU A* with no primitive structure; (3) Kino-PAX (Perrault et al. 2024/25), which assigns λ threads per expanded node but uses random controls rather than a library; (4) PrismPlan (2026), which batches wPA\*SE successor edges to the GPU but keeps search on the CPU and has no primitive layout; and (5) Merrill et al. 2012 (BFS), which is the canonical work on warp/CTA load balancing for successor gathering. That last one is a systems precedent, not a robotics one.

### Cited Findings
**(1) McNaughton, "Parallel Algorithms for Real-Time Motion Planning", CMU thesis proposal (2009; final thesis 2011). Related ICRA 2011 paper: McNaughton, Urmson, Dolan, Lee, "Motion Planning for Autonomous Driving with a Conformal Spatiotemporal Lattice". I did not open the ICRA paper itself, so the details below come from the proposal.**
- Proposes a DP (not A*) over a road-conformal (station, latitude) state lattice. The proposal says A* would not be a good choice under real-time constraints in this setting — [CMU proposal PDF](https://www.cs.cmu.edu/~mmcnaugh/mmcnaugh-proposal.pdf)
- GPU mapping: "The costs of states at the same station can be computed in parallel by considering the same-shaped action incoming to each state at once… Each thread in a warp of the GPU can compute the cost of the same action leading out from states with consecutive latitudes." — [CMU proposal PDF](https://www.cs.cmu.edu/~mmcnaugh/mmcnaugh-proposal.pdf)
- Velocity is handled as a profile v(s) and is not a binned state dimension. The proposal notes that adding velocity/time dimensions would blow up the lattice — [CMU proposal PDF](https://www.cs.cmu.edu/~mmcnaugh/mmcnaugh-proposal.pdf)
- Difference from C3: the parallel axis is the *state* (lanes = states, one shared action), while in C3 it is the *action* (lanes = primitives of one node's (v,ω) bin). The lattice is regular and dense, uses DP sweeps rather than best-first expansion, has no velocity-indexed primitive subsets, and has no capacity allocation.

**(2) Zhou & Zeng, "Massively Parallel A\* Search on a GPU" (GA\*), AAAI 2015, pp. 1248–1255, DOI 10.1609/aaai.v29i1.9367**
- Allocates "thousands of" priority queues and extracts and expands one state per queue in parallel. Duplicate detection uses parallel cuckoo hashing, with one instance per block, or hashing with replacement. Reports up to 45× over CPU A* on combinatorial, pathfinding and puzzle domains — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/9367); [full text](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/AAAI/2015/massively_parallel_a_search_on_a_gpu__4f033105.txt)
- States that "the degree of parallelism is limited by the outer degree of each node in the search graph". This motivates parallelism *across* nodes. The paper does not discuss warp utilization or load balancing for successor generation — [full text](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/AAAI/2015/massively_parallel_a_search_on_a_gpu__4f033105.txt)
- Difference from C3: GA* parallelizes across nodes (many queues) and has a domain-agnostic successor function. C3 parallelizes within one node's expansion, using a block over a warp-aligned primitive bin, and shapes the branching factor itself to the hardware.

**(3) Perrault, Ho, Lahijanian, "Kino-PAX: Highly Parallel Kinodynamic Sampling-based Planner", arXiv 2409.06807 (2024). Reported as accepted to IEEE RA-L (2025) per the search snippet; venue not confirmed on the page. Follow-up Kino-PAX+ (arXiv 2602.02846, 2026).**
- "Each node in the expansion set is assigned λ threads, each thread handles one expansion"; the node state is shared via on-chip memory. Controls are randomly sampled per thread, not drawn from a primitive library. The authors claim balanced workloads because each thread creates exactly one segment (minimizing divergence). Reported ~10 ms on desktop and ~100 ms on embedded GPU — [arXiv HTML v2](https://arxiv.org/html/2409.06807v2); [arXiv PDF](https://arxiv.org/pdf/2409.06807)
- Kino-PAX+ decomposes node selection, extension and pruning into three massively parallel subroutines — [arXiv 2602.02846](https://arxiv.org/html/2602.02846v1)
- Difference from C3: this is the closest in *thread mapping* (a fixed thread group per expanded node, with a shared node state). However, the controls are random, with no state-conditioned (v,ω) binning, no warp-multiple capacity design, no frequency-based allocation, and no prefix-ordered library. It is also sampling-based, not a db-A* graph search.

**(4) Wu, Liu, Wang, "PrismPlan: A Shared GPU Substrate for Motion Planning Across Paradigms", arXiv 2610.23884 (Sep 2026, preprint)**
- wPA\*SE selects an independent set of OPEN states and flushes all their successor edges to the GPU in one batched launch. "The priority queues and the independent-set selection run on the host, and only edge evaluation is on the GPU." Warp-level design (warp-collective early exit, 4 threads striping spheres) is used for collision checking only. There is no per-state primitive layout and no load-balancing strategy for search batches — [arXiv HTML](https://arxiv.org/html/2610.23884)
- Difference from C3: the GPU is used for batched edge validation, with the action set treated as given. C3 co-designs the action set with the block/warp structure.

**(5) Merrill, Garland, Grimshaw, "Scalable GPU Graph Traversal", PPoPP 2012 (systems precedent for successor load balancing)**
- Compares serial (thread-per-vertex), warp-based enlistment, and scan-based fine-grained gathering of adjacency lists. The final "scan+warp+CTA" hybrid uses CTA-wide gathering for very large adjacency lists, warp gathering for lists between warp width and CTA size, and scan for the "loose ends". "Scan-based gathering limits imbalance from SIMD lane underutilization. Warp enlistment limits offset-sharing imbalance between threads. CTA enlistment limits imbalance between warps." — [NVIDIA Research PDF](https://research.nvidia.com/sites/default/files/pubs/2012-02_Scalable-GPU-Graph/ppo213s-merrill.pdf)
- It notes that under-filled warps arise when the "average adjacency list size … is much smaller than the warp width" — same PDF
- Difference from C3: Merrill *adapts the thread mapping to a given irregular graph*. C3 does the inverse: it *shapes the graph's out-degree (the primitive library) to a fixed thread mapping*, padding bin capacity to warp multiples and allocating it by usage. This is the most important related work for the "load balancing" framing and should be cited.

**Other relevant (less close) works**
- Ichter, Schmerling, Pavone, "Group Marching Tree: Sampling-Based Approximately Optimal Motion Planning on GPUs" (IEEE IRC 2017, arXiv 1705.02403). It expands in parallel the group of all active samples below a cost threshold and reports ~10 ms on a desktop GPU for differentially-constrained problems. It parallelizes over samples/nodes and has no primitive library design — [arXiv](https://arxiv.org/pdf/1705.02403)
- Ichter, Schmerling, Agha-mohammadi, Pavone, "Real-time stochastic kinodynamic motion planning via multiobjective search on GPUs" (PUMP), ICRA 2017, pp. 5019–5026 — [arXiv 1607.06886](https://arxiv.org/html/1607.06886); [OpenAlex](https://api.openalex.org/works/doi:10.1109%2FICRA.2017.7989585). I did not read the mapping details.
- Thomason, Kingston, Kavraki, "Motions in Microseconds via Vectorized Sampling-Based Planning" (VAMP), ICRA 2024, pp. 8749–8756. It packs configurations into CPU SIMD lanes for FK and collision checking (fine-grained parallelism inside RRT-Connect/PRM). It uses no primitives and is CPU SIMD, not CUDA — [Kavraki lab page](https://kavrakilab.org/publications/thomason2024vamp.html)
- pRRTC (arXiv 2503.06757, 2025) is a GPU-parallel RRT-Connect with concurrent sampling, expansion and connection via GPU threads. It is sampling-based, with no primitives — [arXiv](https://arxiv.org/pdf/2503.06757)
- PINSAT (arXiv 2401.08948) states that A\* can be parallelized by generating successors concurrently, but "limited by the domain's branching factor". It also says GPU A\* work's SIMD model limits applicability to domains with simple actions sharing the same code — [arXiv](https://arxiv.org/html/2401.08948)
- HyP-DESPOT (arXiv 1802.06215) expands each leaf across all actions and scenarios in parallel on the GPU, with node construction on the CPU. This is POMDP tree search, not motion primitives — [arXiv](https://arxiv.org/pdf/1802.06215)

### Inferences
- Across the robotics GPU-planning literature found, the parallel axis is almost always *across nodes/samples*: GA\*, GMT\*, Kino-PAX (partly), PrismPlan and pRRTC. Where per-node parallelism exists, as in Kino-PAX's λ threads per node, the actions are random controls, so there is no library to organize. McNaughton uses warp lanes, but across states with a shared action.
- C3's specific combination has no direct precedent in the works found: a state-conditioned (v,ω)-binned primitive library whose bin sizes are warp multiples matched to a fixed 128-thread block per expansion, with usage-driven sqrt allocation and prefix-proportional ordering.

### Gaps
- I did not verify whether the ICRA 2011 McNaughton paper (as opposed to the 2009 proposal) changed the GPU mapping. The search engine could not locate the paper itself.
- A lead on "Nister et al. 2023, kernel-style graph processing for lattice-based nonholonomic planners" came from an aggregator (emergentmind) and could not be verified. NVIDIA US patents 12296847/12158348 ("Lattice-based heuristics computations for autonomous driving") describe a CPU-batch → GPU-DP pipeline over lattice subgraphs. Per the search snippet they do not describe the thread-to-primitive mapping. I did not read them in full, so treat this as uncertain.
- cuRobo and GPU MPPI were not examined in detail. They are optimization/sampling-of-rollouts methods with batched trajectories, without a discrete primitive library or graph search, so they are likely only background for C3. This is not verified in these notes.

## Q2. Did any prior work organize primitives by velocity state, align counts to warps/blocks, or co-design the primitive set with the GPU thread mapping?

### Takeaway
I found no prior work that does any of the three for a GPU planner. Velocity-indexed primitive sets exist in CPU lattice planning, which is background covered by other researchers. Warp-aligned design appears only in collision-checking kernels (PrismPlan) and in generic graph gathering (Merrill), never in the action-set design.

### Cited Findings
- McNaughton: warp lanes = consecutive-latitude states sharing one action, and velocity is a profile v(s), not a primitive index — [CMU proposal](https://www.cs.cmu.edu/~mmcnaugh/mmcnaugh-proposal.pdf)
- Kino-PAX: λ threads per node with random controls and no organization of controls by state or warp alignment ("the paper does not describe grouping controls by state or warp-level alignment" per my reading of the full text) — [arXiv](https://arxiv.org/html/2409.06807v2)
- PrismPlan: warp-level tricks are confined to collision checking; the search side has no per-state primitive layout — [arXiv](https://arxiv.org/html/2610.23884)
- GA\*: no successor-structure or warp-utilization discussion — [full text](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/AAAI/2015/massively_parallel_a_search_on_a_gpu__4f033105.txt)
- A targeted search for "motion primitive library GPU thread mapping warp size" returned only CPU primitive planners (e.g., sikang/motion_primitive_library, STITCHER) and PrismPlan — [STITCHER](https://arxiv.org/html/2412.21180v1); [mpl GitHub](https://github.com/sikang/motion_primitive_library)

### Inferences
- "Joint design of the primitive set and the GPU thread mapping" appears novel within the sources searched. Its strongest component claims are: warp-multiple per-bin capacity, sqrt-frequency hybrid allocation, and prefix-proportional ordering, which enables anytime/truncated libraries that remain bin-balanced.
- The finding that own-bin restriction makes SE(2)-invariant DB-A* tractable is a branching-factor and pruning effect, and is algorithmically interesting independent of the GPU. Other researchers on db-A*/iDb-A* (Ortiz-Haro, Hönig et al.) should check whether db-A* already filters primitives by start-state distance (it does by design via the δ-ball). If so, C3's contribution there is the *precomputed binned index* rather than the filtering idea itself.

### Gaps
- I did not search non-English venues or Chinese theses for GPU hybrid-A\*/lattice implementations. Some engineering papers may implement "one block per node, one thread per primitive" without describing it as a contribution, so this is uncertain.

## Q3. Prior work on load balancing / thread utilization for parallel successor generation in GPU search

### Takeaway
Yes, but in GPU graph processing (BFS/SSSP), not in robot motion planning. Merrill et al. (PPoPP 2012) is the canonical reference for warp/CTA/scan-based successor gathering. Robotics planners mostly sidestep the problem with uniform per-thread work (Kino-PAX) or batch flushing (PrismPlan).

### Cited Findings
- Merrill et al.: serial per-thread gathering causes "significant load imbalance between threads within the same warp" for non-uniform degree. Warp enlistment under-fills when degree < warp width. The hybrid scan+warp+CTA strategy addresses each level of imbalance — [NVIDIA Research PDF](https://research.nvidia.com/sites/default/files/pubs/2012-02_Scalable-GPU-Graph/ppo213s-merrill.pdf)
- Kino-PAX claims balanced workloads because "each thread create[s] a single trajectory segment", minimizing divergence — [arXiv](https://arxiv.org/html/2409.06807v2)
- GA\*: "the number of expanded states on the GPU can fluctuate by as much as 20 percent"; there is no explicit balancing — [full text](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/AAAI/2015/massively_parallel_a_search_on_a_gpu__4f033105.txt)
- PINSAT notes branching-factor-limited successor parallelism and the SIMD model limiting GPU A\* to "simple actions sharing the same code" — [arXiv](https://arxiv.org/html/2401.08948)

### Inferences
- C3 can be positioned as transferring a known GPU-systems concern (degree irregularity vs. warp width, per Merrill) to kinodynamic primitive search. The twist is that in motion planning the planner *controls the out-degree*, so imbalance can be removed by library design (fixed warp-multiple bin capacity) instead of by runtime scheduling.

### Gaps
- Gunrock and later GPU SSSP/Δ-stepping load-balancing work (e.g., merge-path based) were not fetched. They would further support the systems-side framing but are unlikely to involve motion primitives.

---

### Overall novelty assessment (for the report writer)
- **Rating: Medium.** Most of this is engineering/systems novelty. The individual ideas each have precedents: per-node thread groups (Kino-PAX), warp-width awareness for successor degree (Merrill 2012), velocity-indexed primitive sets (CPU lattice literature), and GPU lattice planning (McNaughton). I found no work that combines them into a GPU-execution-aware *primitive library design* with warp-multiple bin capacity, sqrt-frequency allocation and prefix-proportional ordering, plus an empirical comparison against quantile binning. Within the sources searched, the combination and the co-design framing appear novel. It would be medium-high if the SE(2)-invariant tractability result is shown to be a general consequence.
- **Suggested positioning:** "Hardware-aware action-set design for GPU graph-based kinodynamic planning". Contrast it with three groups: (a) node-level GPU parallel search (GA\*, GMT\*, PrismPlan), which treats the action set as given; (b) per-node GPU expansion with random controls (Kino-PAX), which has no library to organize; and (c) runtime load balancing in GPU graph traversal (Merrill 2012), where C3 instead removes imbalance offline by shaping the out-degree. Avoid claiming to be "the first GPU lattice/primitive planner": McNaughton 2009–2011 predates it.
