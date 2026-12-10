# wafer_planner

Kinodynamic motion planning for wafer-fab transport robots (AMRs).
The goal is a planner that is **fast to compute**, gives **short and smooth (low-jerk) trajectories**, and respects the robot's **physical limits**.

The planner is built around **db-A\*** (discontinuity-bounded A\*, from iDb-A\*): it searches over a library of motion primitives and allows small gaps between them, and the gaps are closed afterwards by trajectory optimization.
This project contributes:

1. **TIP primitive library.** The library is generated from optimized solutions on training maps ("training-map-based primitive generation" plus "boundary-state pairs") and selected with per-region quotas. It is built offline and only once.
2. **Batch-parallel GPU db-A\*.** Each round expands the best *B* open nodes together. The whole search runs inside one persistent CUDA kernel and never goes back to the CPU. A CPU backend (OpenMP) runs the same algorithm and produces bit-identical results, which is used for the hardware ablation.
3. **Physically consistent refinement and verification.** A time-searched DDP (Crocoddyl, through a modified dynoplan) closes the gaps and enforces velocity, acceleration, slip (|v·ω| ≤ μg) and jerk limits. An exact GPU collision check of the car-body rectangle verifies the output.

Robots: Clearpath Jackal and **Omron LD-90**, the main target. LD-90 limits are taken from its manual (`data/models_ld90s`).

---

## Pipeline

```
 offline (once)                                online (per query)
 ─────────────────────────────                 ───────────────────────────────────────────────────────────
 training maps ─► db-A* + DDP solutions         start/goal + map
        │                                             │
        ▼                                             ▼
 primitive pool (split, canonicalize,   ──►   GPU db-A*  (batch B = 32, δ = 0.6, time lower-bound h,
 collision-filter on training maps)            (v,ω) bins as index, top-K 64/16 before collision check
        │                                       with fallback, obstacle-grid SAT collision)
        ▼                                             │  coarse path (with small gaps)
 quota selection (β = 0, N = 4000)                    ▼
 ─► TIP library (.bin)                          DDP refinement (time search + continuation, jerk model)
                                                      │
                                                      ▼
                                                GPU verification (car rectangle vs. boxes, ≤ 1 cm steps)
```

Details: [`docs/Architecture_Current.md`](docs/Architecture_Current.md) and [`gpu_planner/cpp_planner/src/gpu_dbastar/README.md`](gpu_planner/cpp_planner/src/gpu_dbastar/README.md).

---

## Main results (BARN, 260 test maps)

All front ends feed the same DDP. The comparisons below use the final trajectory after DDP.

**Quality vs. a grid A\* baseline** (`results/analysis/ddp_c0`, `results/analysis/unified`)

| Robot | Feasible | Duration | Jerk at equal duration |
|---|---|---|---|
| Jackal | tie (99–100 %) | tie | **smoother**: dimensionless jerk ×0.84–0.87; fewer reversals |
| LD-90 | tie (96–97 %) | tie | tie (×0.93, n.s.). With the jerk-model DDP plus 10–30 % time slack: 5–10 % smoother |

- The original db-A\* and iDb-A\* settings are clearly worse than grid A\* on the same maps.
- TIP is the only db-A\*-family variant that matches or beats the grid baseline.
- Known weaknesses:
  - very narrow corridors (the paper "kink" map);
  - open fab layouts when the duration is pushed to the feasibility limit;
  - starts at a docked pose (the library has no in-place turns).

**Hardware ablation E1** (`results/analysis/e1/README.md`)

Setup: same algorithm, identical results on all 260 maps. GTX 1060 vs. i7-8700 (6 cores / 12 threads), batch 32, search time only.

| Setting | GPU (ms) | CPU 1T / GPU | CPU 12T / GPU |
|---|---|---|---|
| Main config | 1.40 | ×4.5 | ×1.14 |
| No top-K truncation | 4.0 | ×7.4 | ×1.57 |
| N = 16000 | 4.4 | ×6.4 | ×1.37 |

- The GPU advantage grows with the work per round.
- At batch 1 (plain A\*), the GPU is 2–3× *slower* than the CPU. Batch expansion is what makes the GPU worthwhile.

---

## Repository layout

```
wafer_planner/
├── offline/                 # library construction (run once)
│   ├── distmatch/           #   training solutions, pair sampling, pool generation, quota selection (TIP)
│   ├── binning/ ablation/ uniform/ paper_lowacc/   # older / baseline library builders
├── gpu_planner/cpp_planner/ # C++/CUDA code (CMake)
│   └── src/gpu_dbastar/     #   GPU db-A* (planner.cu), CPU backend (cpu_planner.cpp), GPU verify
├── online/                  # refiners in Python: DDP wrapper, MPPI, MBD (diffusion), corridor min-jerk
├── experiments/             # benchmark drivers and analysis scripts (one script per experiment)
├── analysis/                # primitive-library statistics
├── tools/                   # map converters (BARN, ROS grid maps, floor plans, SMAT2022), kinodynamics check
├── data/
│   ├── models*/             # robot models (Jackal, LD-90, LD-90 jerk model, ...)
│   ├── envs/                # benchmark maps (barn_test = 260 BARN test maps, paper_maps, fab, ...)
│   ├── training*/           # training-map solutions used to build the libraries
│   └── primitives/          # primitive libraries (large; not in git, see "Data")
├── results/
│   ├── analysis/            # tables and figures (README / tables.md per experiment)
│   └── benchmarks/          # raw per-map outputs (large; not in git)
├── docs/                    # architecture, problem formulation, research notes
├── third_party_patches/     # patch for dynoplan + dynobench (DDP, CPU baselines)
└── legacy/                  # old scripts, kept for reference only
```

Each experiment script has a docstring at the top that states its setup and usage. Its report is written to `results/analysis/<name>/`.

---

## Requirements

Tested on Ubuntu 22.04.

- CUDA 11.5 and GCC 10 (host compiler for nvcc). The dev GPU is a GTX 1060 (sm_61).
- CMake ≥ 3.18, Boost (program_options, serialization), Eigen 3, yaml-cpp, FCL, OMPL, OpenMP.
- [Pinocchio](https://github.com/stack-of-tasks/pinocchio) 3.9 and [Crocoddyl](https://github.com/loco-3d/crocoddyl), used by the DDP.
- [dynoplan](https://github.com/quimortiz/dynoplan) + dynobench (modified copy, see below).
- Python 3.10 with numpy, scipy, pandas, pyyaml, matplotlib.

> **Other GPUs.** `CMAKE_CUDA_ARCHITECTURES` is set to `61` in `gpu_planner/cpp_planner/CMakeLists.txt`.
> For an RTX 50-series card (sm_120) you need CUDA ≥ 12.8 and `CMAKE_CUDA_ARCHITECTURES 120`.
> Also update the `gcc-10` host-compiler line to a compiler supported by your CUDA version.

### Workspace layout and paths

The scripts expect this layout:

```
<workspace>/
├── wafer_planner/     # this repository
└── third_party/       # dynoplan (patched), crocoddyl_install, pinocchio_3.9.0, ...
```

Python and shell scripts find `<workspace>` from their own file location. To override it, set the environment variable `ROBOT_WS`. CMake uses the cache variable `ROBOT_WS`, which has the same default.

### Modified third-party code

The DDP refinement, the CPU db-A\* / iDb-A\* baselines and the primitive tools come from a patched copy of dynoplan + dynobench.
The patch, its base commits and the build steps are in [`third_party_patches/`](third_party_patches/README.md).

| Change | Purpose |
|---|---|
| `jackal` / `jackal_jerk` dynamics | Slip constraint; third-order jerk model |
| Minimum turning-radius option | Used in experiments |
| `--tsearch_continuation` | Time search with warm-start continuation |
| `weight_heuristic`, counters | Search diagnostics |

All current results use `third_party/dynoplan/build_release/main_optimization`. Use `--noise_level 0` for reproducible runs.

### Build

```bash
cd gpu_planner/cpp_planner
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="<workspace>/third_party/crocoddyl_install;/opt/openrobots"
make -j8 gpu_dbastar gpu_verify
```

---

## Quick start

Run one GPU db-A\* query with the main LD-90 configuration:

```bash
gpu_planner/cpp_planner/build/gpu_dbastar \
  --env_file data/envs/barn_test/<map>.yaml \
  --motionsFile data/primitives/tip_ld90s/jackal_primitives_4000_tip_ld90s.bin \
  --models_base_path data/models_ld90s \
  --outFile out_traj.yaml --results_file out_result.yaml \
  --preset cpu --batch 32 --delta 0.6 --heuristic 0 \
  --bins 1 --bin_dv 1.5 --bin_dw 1.5 --bin_neighbors 1 \
  --sdf_k_narrow 64 --sdf_k_open 16 --sdf_clearance_cap 0 --topk_fallback 1
# add  --backend cpu --threads 12  for the identical CPU backend
```

Benchmarks and pipelines:

```bash
# GPU db-A* on all 260 BARN test maps (configs are defined in the script)
python3 experiments/gpu_dbastar_bench.py --configs tipld90s_fb_s0

# coarse paths -> DDP
python3 experiments/gpu_dbastar_ddp.py --configs tipld90s_fb_s0 --models data/models_ld90s

# grid A* / db-A* / iDb-A* / TIP through the same DDP
python3 experiments/unified_compare.py run && python3 experiments/unified_compare.py analyze

# hardware ablation E1 report
python3 experiments/e1_analysis.py
```

Build the TIP library for a robot model. The full recipe is in `offline/distmatch/build_tip_ld90v09.sh`.

```bash
export DM_MODELS=$PWD/data/models_ld90s/
python3 offline/distmatch/train_solutions.py --num_worlds 40            # training-map solutions
DM_TYPE=dmsplit_ld90s bash offline/distmatch/generate_distmatch_primitives.sh   # primitive pool
python3 offline/distmatch/quota_library.py --pool chunks_dmsplit_ld90s \
  --train data/training_ld90s/train_states.npz --beta 0 --r 0.3 --cap 0.6 --min_prog 0.3 \
  --counts 4000 --name tip_ld90s                                         # quota selection
```

---

## Data

The following are **not** included in the repository, because of their size:
- primitive libraries (`data/primitives`, ~8 GB);
- raw benchmark outputs (`results/benchmarks`, ~25 GB);
- the original BARN dataset.

How to get them:
- Rebuild the libraries with the commands above.
- Get BARN from the [BARN dataset page](https://www.cs.utexas.edu/~xiao/BARN/BARN.html). Convert it with `tools/make_barn_env.py` / `tools/convert_barn_world_to_yaml.py`.
- The fab-like maps come from public sources: MovingAI, ROS map repositories, and the SMAT2022 layout. Check each source's license before redistributing converted maps.

---

## Documentation

| File | Content |
|---|---|
| [`docs/Research_Overview.md`](docs/Research_Overview.md) | Research overview (start here) |
| [`docs/Architecture_Current.md`](docs/Architecture_Current.md) | Current architecture, step by step |
| [`docs/Primitive_Pipeline_Current.md`](docs/Primitive_Pipeline_Current.md) | TIP library pipeline |
| [`docs/GPU_Architecture.md`](docs/GPU_Architecture.md) | GPU design notes |
| [`docs/Problem_Formulation_EN.md`](docs/Problem_Formulation_EN.md) | Problem formulation |
| [`docs/Contributions.md`](docs/Contributions.md), [`docs/Literature_Review.md`](docs/Literature_Review.md) | Contributions and related work |

Most code comments and internal documents are written in Traditional Chinese.

---

## Acknowledgements

- db-A\* / iDb-A\*, dynoplan and dynobench by J. Ortiz-Haro et al.
- Crocoddyl and Pinocchio, both from LAAS-CNRS.
- BARN benchmark by Perille et al.

Third-party code keeps its original license.
