# C8: Choosing primitive-library parameters per map from whole-map features — prior work and novelty

Context: db-A* with motion primitives, Jackal on BARN, train/test map split. C8 = map-level (global) selection of library size / mix ratio / per-node K from whole-map features (free-space SDF histogram, BARN difficulty metrics). Planned mainly as a baseline against C7 (local per-node SDF rule).

## Q1. APPL family (APPLD / APPLI / APPLE / APPLR): venues, and local vs whole-map adaptation

### Takeaway
All APPL variants adapt classical-planner parameters **online from local navigation context / state** (context switching or a state-to-parameter policy), never once per whole map. They tune DWA/E-Band-type local planner parameters, not a search-based primitive library. APPL's own motivation says a single parameter set can underperform across different regions of one environment.

### Cited Findings
- APPLD: Xiao, Liu, Warnell, Fink, Stone. IEEE RA-L vol. 5 no. 3, 2020. Splits a teleoperated demonstration into "contexts", learns parameters for each context, plus a classifier that picks the context from sensor data at run time. — [APPL project page](https://cs.utexas.edu/~xiao/Research/APPL/APPL.html)
- APPLI: Wang, Xiao, Liu, Warnell, Stone. IEEE ICRA 2021. Each intervention becomes a context. An Evidential Deep Learning predictor reports confidence and falls back to default parameters when confidence is low. — [APPL project page](https://cs.utexas.edu/~xiao/Research/APPL/APPL.html)
- APPLE: Wang, Xiao, Warnell, Stone. IEEE RA-L vol. 6 no. 4, 2021. Learns "a parameter policy, a mapping from navigation states to appropriate planner parameters" from evaluative feedback. — [APPL project page](https://cs.utexas.edu/~xiao/Research/APPL/APPL.html); [arXiv 2108.09801](https://ar5iv.labs.arxiv.org/html/2108.09801)
- APPLR: Xu, Dhamankar, Nair, Xiao, Warnell, Liu, Wang, Stone. IEEE ICRA 2021 (Xi'an). RL policy that acts in parameter space, treating the classical planner as part of the environment. Trained in many simulated environments (BARN-style). Beat fixed hand-tuned parameters and the APPLD demonstration-based tuning. — [arXiv 2011.00397](https://arxiv.org/abs/2011.00397); [Stone publication page](https://www.cs.utexas.edu/~pstone/Papers/bib2html/b2hd-icra21-xu.html)
- APPL (Cycle-of-Learning): Xiao, Wang, Xu, Liu, Warnell, Dhamankar, Nair, Stone. Robotics and Autonomous Systems vol. 154, 2022. — [APPL project page](https://cs.utexas.edu/~xiao/Research/APPL/APPL.html)
- APPL's stated motivation: "a single set of fine-tuned parameters may not work well in different regions of that environment"; the parameter policy adjusts parameters "in response to changes in the environment". — [APPL arXiv/deepai summary](https://deepai.org/publication/appl-adaptive-planner-parameter-learning); [applx.pdf](https://www.cs.utexas.edu/~xiao/papers/applx.pdf)
- APPLV (Lu, Wang, Wu, Li, Lin, Mao, Xiao): a VLM with a regression head predicts classical-planner parameters, evaluated on BARN. arXiv preprint (v1 Mar 2026, v2 Jul 2026), no peer-reviewed venue listed. The abstract does not say whether parameters are predicted per step or per environment. — [arXiv 2603.08862](https://arxiv.org/abs/2603.08862)

### Inferences
- APPL is the closest **local-adaptation** prior work, so it is closer to C7 than to C8. APPL's evidence supports "local beats one global set", but its comparisons are against a single static or default parameter set. They are not against a per-map adaptive choice.
- Differences from C8: (a) APPL tunes local-planner parameters (max speed, samples, inflation) of DWA/E-Band, not the size or makeup of a search-based primitive library or per-node branching K. (b) APPL uses learned policies over sensor scans; C8 uses hand-designed whole-map statistics.

### Gaps
- I did not verify from the APPLD/APPLR full text the exact baseline numbers showing context-switching beating a single tuned parameter set. Treat "APPLD shows per-context > single set" as plausible but unverified.
- APPLV's prediction granularity is unverified.

## Q2. Algorithm selection / parameter tuning for motion planning (HyperPlan, Cano et al., feature-based selection)

### Takeaway
There is solid prior work on offline tuning or algorithm selection over a **set of problems** (HyperPlan, Cano et al.) and on **feature-based selection** (Morales et al. per region; Choudhury et al. ensemble; Kherrour et al. per grid-map instance). Per-instance selection from map features is an established idea in general. What appears new is applying it to the **primitive library of a kinodynamic search planner**.

### Cited Findings
- HyperPlan: Mark Moll, Constantinos Chamzas, Zachary Kingston, Lydia Kavraki. IROS 2021, pp. 2511–2518, DOI 10.1109/IROS51168.2021.9636651. Treats planner choice and parameter tuning as hyperparameter optimization (BOHB) minimizing a loss over a set of representative problems. Uses OMPL/MoveIt with Fetch and Baxter manipulators. Gains carried over to problems that differ from those used in optimization. — [Kavraki lab page](https://kavrakilab.org/publications/moll2021hyperplan.html); [PickNik talk summary](https://picknik.ai/ros/robotics/autonomy/2021/09/27/Marks-IROS2021-talk.html)
- **Correction to the brief**: "Automatic parameter tuning of motion planning algorithms" (IROS 2018, Madrid, pp. 8103–8109) is by José Cano, Yiming Yang, Bruno Bodin, Vijay Nagarajan, Michael O'Boyle (Glasgow/Edinburgh), **not Kavraki**. It compared random sampling, AUC-Bandit, random forest and Bayesian optimisation for tuning BKPIECE and RRT-Connect on a 7-DoF KUKA LWR table-top task. Best results were a 4.5x average speedup for BKPIECE and 1.26x for RRT-Connect. It tunes one parameter set per scenario class, with no environment features. — [Glasgow eprint](https://eprints.gla.ac.uk/177441); [PDF](https://www.dcs.gla.ac.uk/~josecr/pub/2018_iros.pdf)
- Feature-sensitive motion planning: Morales, Tapia, Pearce, Rodriguez, Amato. WAFR 2004, published in Algorithmic Foundations of Robotics VI (2005), DOI 10.1007/10991541_25. ML partitions C-space into regions and assigns each region the best-suited roadmap planner from a library. The authors say it "reliably outperforms any of the planners on their own". The regions are classified (free / cluttered / narrow passage / non-homogeneous) by a decision tree on features; per a survey, the planner for each region type is user-specified. — [Parasol lab page](https://parasollab.web.illinois.edu/papers/Morales-amlaff-2004/); [ML+SBMP survey, arXiv 2211.08368](https://arxiv.org/pdf/2211.08368)
- The same survey's summary of Morales et al.: an environment can contain vastly different regions, so there may not be a single planner that performs well across all of them. — [arXiv 2211.08368](https://arxiv.org/pdf/2211.08368)
- Planner Ensemble: Sanjiban Choudhury, Sankalp Arora, Sebastian Scherer (CMU), 2015. Selects an ensemble of complementary planners via a submodular greedy criterion seeded with learned priors on each planner's past performance. Tested in simulation and on helicopter flights. Venue not confirmed (likely ICRA 2015; **uncertain**). — [CMU RI PDF](https://www.ri.cmu.edu/pub_files/2015/5/main1.pdf) (could not fetch, SSL error; facts from search snippets and the survey [arXiv 2211.08368](https://arxiv.org/pdf/2211.08368)); thesis [Adaptive Motion Planning](https://www.ri.cmu.edu/publications/adaptive-motion-planning)
- Per-map algorithm selection on grids: Aya Kherrour, Marco Robol, Marco Roveri, Paolo Giorgini, "A multi-algorithm pathfinding method: Exploiting performance variations for enhanced efficiency", Annals of Mathematics and AI vol. 93, pp. 569–588 (online Nov 2024). Characterizes MAPF-benchmark grid maps with handcrafted and CNN features, trains ML models to predict the most efficient heuristic-search algorithm per task, and reports feature importance. A repository record cites up to 84% accuracy for memory minimization. — [Springer DOI](https://link.springer.com/article/10.1007/s10472-024-09957-3); [IRIS Trento](https://iris.unitn.it/handle/11572/446792) (abstract-level only)
- Automatic algorithm selection in MAPF (Sigurdson et al., arXiv 1906.03992) selects a MAPF algorithm per instance from map images. — [ar5iv 1906.03992](https://ar5iv.labs.arxiv.org/html/1906.03992) (seen in search results only; authors and venue not verified)

### Inferences
- "Choose planner configuration per problem instance from instance features" is a known meta-algorithm / algorithm-selection pattern (Rice-style). C8 cannot claim the idea of feature-based per-map selection as novel.
- The novelty of C8 is narrow and domain-specific: the selected object is the composition of a motion-primitive library and the per-node K for db-A*, the features are BARN difficulty metrics or an SDF histogram, and selection is evaluated on a held-out BARN map split.

### Gaps
- I did not verify the Kaduri, Boyarski, Stern ICAPS 2020 "Algorithm Selection for Optimal MAPF" paper (it was not in the search results). Cite it only after checking.
- I found no work that tunes HyperPlan-style parameters **conditioned on per-map features** for kinodynamic primitive planners.

## Q3. Per-environment selection of primitive / control sets (beyond De Iaco 2019)

### Takeaway
Work on learning or optimizing lattice control sets exists, but it specializes a set to a **dataset or user** (De Iaco/Smith line). Work on switching among primitive graphs of different density exists, but it switches by **runtime planner feedback** in a local map (Jarin-Lipschitz et al., ICRA 2022). I found no paper that selects a primitive library per map from whole-map geometric features.

### Cited Findings
- De Iaco, Smith, Czarnecki, "Learning a Lattice Planner Control Set for Autonomous Vehicles" (2019): prunes a control set so it reproduces human driving paths; "This sparse control set should be selected such that it is specialized with respect to a given dataset." — [arXiv 1903.02044](https://arxiv.org/pdf/1903.02044)
- Same Waterloo group, WAFR 2020: estimates user preferences from demonstrations as weights on trajectory features, then optimizes a lattice control set of given size for that cost. — [WAFR 2020 PDF](https://ece.uwaterloo.ca/~sl2smith/papers/2020WAFR-Learning_Control_Sets.pdf)
- Waterloo thesis "Lattice-Based Motion Planning with Optimal Motion Primitives": control sets "are often selected based on intuition and experience"; set size helps trajectory quality "at the expense of run time performance". — [UWSpace](https://uwspace.uwaterloo.ca/handle/10012/17817)
- Jarin-Lipschitz, Liu, Tao, Kumar, "Experiments in Adaptive Replanning for Fast Autonomous Flight in Forests", ICRA 2022. A family of motion-primitive graphs with different dispersions is precomputed offline. The local replanner switches dispersion online via "three simple triggers" based on its own timing and success, adapting "to different environments in realtime, allowing operation in environments with varying density". The graphs are built in free space, not from the map. — [arXiv 2203.01370](https://arxiv.org/abs/2203.01370); [ar5iv full text](https://ar5iv.labs.arxiv.org/html/2203.01370)
- Cohen, Chitta, Likhachev, "Planning for Manipulation with Adaptive Motion Primitives" (ICRA 2011): static primitives plus on-the-fly analytic primitives near the goal, i.e. state-dependent action sets. — [CMU RI](https://www.ri.cmu.edu/publications/planning-for-manipulation-with-adaptive-motion-primitives)
- Multi-Resolution A* (arXiv 2004.06684) groups primitives into low/mid/high resolution classes. — [arXiv 2004.06684](https://arxiv.org/pdf/2004.06684)

### Inferences
- Jarin-Lipschitz et al. 2022 is the **closest analogue to choosing library size by environment**. It differs from C8 in three ways: selection is by runtime feedback, not map features; it is local and online, not once per map; and it targets a quadrotor in forests.
- The fact that adaptive per-state primitive sets already exist (Cohen 2011, MRA*) makes the C7 side (per-node) better established in spirit than C8.

### Gaps
- My searches did not find work that selects among several lattice control sets by environment type (e.g. road vs. parking lot). Absence after about 3 searches is weak evidence, not proof.

## Q4. Environment-difficulty metrics (BARN) used to predict performance or choose parameters

### Takeaway
BARN's metrics were combined by a learned regressor to **predict difficulty (normalized traversal time)**, not to choose parameters. I found no published work that uses BARN's five metrics as inputs for choosing planner parameters or primitive libraries. That is the most defensible novelty angle for C8.

### Cited Findings
- Perille, Truong, Xiao, Stone, "Benchmarking Metric Ground Navigation", IEEE SSRR 2020 (arXiv 2008.13315). It provides 300 environments ordered by difficulty metrics and says the benchmark "can be used to predict navigation difficulty of a new environment". — [Stone publication page](https://www.cs.utexas.edu/~pstone/Papers/bib2html/b2hd-ssrr20-perille.html); [arXiv](https://arxiv.org/abs/2008.13315)
- The five metrics are Distance to Closest Obstacle, Average Visibility, Dispersion, Characteristic Dimension, and Tortuosity. They are combined by "a simple neural network consisting of two fully connected layers with 64 neurons each", trained on 3000 simulation trials to predict average traversal time per unit path length. The prediction loss is 0.10 on normalized traversal time (about 0.5 s error on a 5 m path). In physical validation, the combined fit had slope 0.96; DWA's slope was 1.17 and E-Band's 0.74, so DWA is more sensitive to difficulty. — [ar5iv 2008.13315](https://ar5iv.labs.arxiv.org/html/2008.13315)
- The BARN paper also suggests the metrics could serve "as a cost function and a curriculum" for planning- and learning-based systems. This is a suggestion, not an implementation. — [arXiv](https://arxiv.org/abs/2008.13315)
- The BARN Challenge (2023 report) uses optimal traversal time as the difficulty normalizer in scoring. — [arXiv 2308.03205](https://arxiv.org/pdf/2308.03205)

### Inferences
- The finding that planner sensitivity to difficulty differs (DWA vs E-Band slopes) gives a natural motivation for C8: if planner configurations scale differently with difficulty, then the best configuration may depend on map difficulty.
- Using BARN metrics plus an SDF histogram as inputs to choose db-A* library parameters is, as far as I found, unpublished.

### Gaps
- I did not search the BARN Challenge entries (2022–2025) in depth. Some teams may switch parameters by environment type; one targeted search over the BARN challenge reports is recommended before final submission.

---

## Synthesis for the report writer

**Closest 3–5 prior works and how they differ from C8**
1. **APPL family (APPLD RA-L 2020; APPLI ICRA 2021; APPLE RA-L 2021; APPLR ICRA 2021; APPL RAS 2022)**: adapts DWA/E-Band parameters online from local context or state, on BARN-like worlds. Differences from C8: it is local, not per-map; it tunes local-planner parameters, not a search-based primitive library; it uses a learned policy over sensor input, not whole-map statistics. It is closer to C7.
2. **HyperPlan (Moll, Chamzas, Kingston, Kavraki, IROS 2021)** and **Cano et al. (IROS 2018)**: offline algorithm selection and parameter tuning over a problem set, for manipulators in OMPL. Differences from C8: one configuration is chosen for a whole set of problems, not per map, and no environment features are used.
3. **Morales et al. (WAFR 2004) feature-sensitive MP**: selects a planner per region of C-space from features. Differences from C8: the granularity is per region, between C7 and C8; it selects among PRM variants, not primitive libraries. It is an early precedent for local feature-based selection.
4. **Jarin-Lipschitz et al. (ICRA 2022)**: switches among precomputed primitive graphs of different dispersion to suit environment density. Differences from C8: selection is by runtime planner feedback, not map features; it is a local online quadrotor planner.
5. **Perille et al. (SSRR 2020) BARN metrics**: the same five metrics as C8, used only to predict difficulty, not to choose parameters. Kherrour et al. (AMAI 2024) select a grid-search algorithm per map from map features; this is the closest "per-map from features" precedent, but for discrete grid A* variants.

**Novelty rating for C8: LOW–MEDIUM (lean low as a standalone contribution).** Per-instance algorithm or parameter selection from features is an established pattern (HyperPlan, Morales, Kherrour, the MAPF algorithm-selection line). The specific combination (BARN metrics or SDF histogram → db-A* primitive-library size, mix, and K, on a held-out BARN split) appears unpublished. This fits C8's role as a baseline.

**Suggested wording**: "As a map-level baseline, we select primitive-library parameters (size, mix ratio, K) once per map from global features (BARN difficulty metrics [Perille 2020] and a free-space SDF histogram), in the spirit of per-instance algorithm selection [HyperPlan; Kherrour 2024]. To our knowledge, BARN's difficulty metrics have previously been used only to predict navigation difficulty, not to configure a planner's action set."

**What NOT to claim**
- Not "first to adapt planner parameters to the environment on BARN" (APPL did that).
- Not "first feature-based planner or parameter selection" (Morales 2004; HyperPlan; Kherrour 2024).
- Not "first to adapt motion-primitive density to clutter" (Jarin-Lipschitz 2022 adapts dispersion to environment density).
- Do not attribute Cano et al. 2018 to Kavraki.
- Do not claim prior work proves local > global for primitive libraries.

**Does prior work support "local (per-location) beats global (per-map)"?** Only partially and indirectly. Morales et al. and APPL both argue that a single planner or parameter set cannot fit all regions of one environment, and both report that their region- or context-based methods beat single fixed choices. However, none of them compares local adaptation against a **per-map adaptive** selector that uses the same features; their baselines are fixed or default settings. A controlled C7-vs-C8 comparison (same features, local vs aggregated) would therefore itself be a useful empirical result. The thesis should frame it as "we test whether" rather than "it is known that".
