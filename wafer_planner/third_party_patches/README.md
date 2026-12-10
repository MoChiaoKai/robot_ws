# Patches to third-party code

## `dynoplan.patch`

Our changes to [dynoplan](https://github.com/quimortiz/dynoplan) and its submodule [dynobench](https://github.com/quimortiz/dynobench).
The DDP refinement (`main_optimization`), the CPU db-A\* / iDb-A\* baselines and the primitive tools (`main_primitives`) are built from the patched copy.

Base commits:

| Repository | Commit |
|---|---|
| dynoplan | `dc938a2ac7d6a699781e0bd80370f15b74b8b0eb` |
| dynobench | `4ddf7520b9a724f707e45200a0065d61fe8848d5` |

The patch contains modified and added files only. Applied to the base commits, it reproduces our copy exactly (checked file by file).
- Our copy also dropped some upstream files (tests, benchmarks, example data); the patch does not delete them.
- Some hunks remove upstream code our copy does not use. This is mostly in `ocp.cpp`, `generate_ocp.cpp`, `ompl/robots.cpp` and the CMake files (test targets).

| Area | Main changes |
|---|---|
| dynobench models | New `jackal` (differential drive, slip constraint \|v·ω\| ≤ μg) and `jackal_jerk` (third-order, jerk as control) models; registered in `robot_models.cpp`. Minimum turning-radius check in `motions.cpp`; distance weights in `car2`. |
| db-A\* (`src/dbastar`) | `weight_heuristic`, expansion counters, new options |
| Optimization (`src/optimization`, `croco_models`) | Time search with warm-start continuation (`--tsearch_continuation`), costs and constraints for the jackal models |
| Primitives (`src/motion_primitives`) | New generation modes (e.g. `classify`, `binning`), canonical form, multithreading |
| iDb-A\*, OMPL robots | Small fixes so they build and run with the new models |
| `src/count_traj_primitives.cpp` | New tool: counts the primitives used in a trajectory |

## Apply and build

The workspace layout is `<workspace>/wafer_planner` (this repository) next to `<workspace>/third_party/`.

```bash
cd <workspace>/third_party
git clone https://github.com/quimortiz/dynoplan.git && cd dynoplan
git checkout dc938a2ac7d6a699781e0bd80370f15b74b8b0eb
git submodule update --init dynobench deps/nigh   # dynobench uses an SSH URL; switch it to https if needed
(cd dynobench && git checkout 4ddf7520b9a724f707e45200a0065d61fe8848d5)
patch -p1 < <workspace>/wafer_planner/third_party_patches/dynoplan.patch

# the jackal model file is read from this repository
ln -sf <workspace>/wafer_planner/data/models/jackal.yaml dynobench/models/jackal.yaml

mkdir build_release && cd build_release
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="<workspace>/third_party/crocoddyl_install;/opt/openrobots" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,<workspace>/third_party/pinocchio_3.9.0/lib -Wl,-rpath,<workspace>/third_party/pinocchio_3.9.0/lib"
make -j8 main_optimization main_dbastar main_idbastar main_primitives
```

All results use `build_release/main_optimization`.
In the full `robot_ws` repository, `third_party/dynoplan` is already patched; skip the clone and patch steps there.
