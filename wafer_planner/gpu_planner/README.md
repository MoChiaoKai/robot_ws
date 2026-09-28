# GPU Motion Planner

This is a standalone, GPU-accelerated motion planner project using CuPy.
It implements a Batched Beam Search to stitch motion primitives in SE(2) space, capable of exploring millions of state connections in parallel.

## Structure
- `configs/`: YAML configuration files.
- `src/core/`: Core modules (environment, primitives, GPU search engine).
- `src/utils/`: Helper utilities (metrics, visualization).
- `scripts/`: Executable scripts to run the planner.

## Usage
Run the planner using the main script:
```bash
python3 scripts/run_planner.py --config configs/planner_config.yaml
```
