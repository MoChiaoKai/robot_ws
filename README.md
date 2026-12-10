# robot_ws

Workspace for **wafer_planner**: kinodynamic motion planning for wafer-fab AMRs (TIP primitive library + batch-parallel GPU db-A\* + DDP refinement).

| Folder | Content |
|---|---|
| [`wafer_planner/`](wafer_planner/README.md) | My code, data, experiments and results. **Start here.** |
| `third_party/dynoplan/` | Patched copy of [dynoplan](https://github.com/quimortiz/dynoplan) + dynobench (MIT). DDP refinement and CPU db-A\* / iDb-A\* baselines. The changes are listed in [`wafer_planner/third_party_patches/`](wafer_planner/third_party_patches/README.md). |
| `requirements/` | `pip freeze` of the two Python environments: `venv_gpu.txt` for the GPU/MPPI/MBD scripts, `venv_croc.txt` for the Crocoddyl scripts. |

Not included, so install or rebuild them locally:
- Python environments `.venv_gpu`, `.venv_croc`. Create them with `python3 -m venv .venv_gpu && .venv_gpu/bin/pip install -r requirements/venv_gpu.txt`, and the same for `.venv_croc`.
- `third_party/pinocchio_3.9.0` and `third_party/crocoddyl_install`: compiled installs of Pinocchio 3.9 and Crocoddyl.
- Builds, primitive libraries and raw benchmark outputs. See [`wafer_planner/README.md`](wafer_planner/README.md).

Build dynoplan (already patched here):

```bash
cd third_party/dynoplan && mkdir build_release && cd build_release
TP=$PWD/../..   # third_party/
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$TP/crocoddyl_install;/opt/openrobots" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$TP/pinocchio_3.9.0/lib -Wl,-rpath,$TP/pinocchio_3.9.0/lib"
make -j8 main_optimization main_dbastar main_idbastar main_primitives
```

The linker flags are needed because the Crocoddyl build links against Pinocchio 3.9 in `third_party/pinocchio_3.9.0`. At run time, scripts set `LD_LIBRARY_PATH` to `third_party/pinocchio_3.9.0/lib`, `/opt/openrobots/lib` and `third_party/crocoddyl_install/lib`.
