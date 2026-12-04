# Maze PSDF navigation comparison

Run from the repository root in Ubuntu-20.04 WSL using the existing `pp` environment.

```bash
bash benchmark_runs/maze_psdf_v2_graph_20261205/run_modes.sh legacy_cpu legacy_cuda v2_cpu v2_cuda v2_cuda_graph
python benchmark_runs/maze_psdf_v2_graph_20261205/summarize_navigation.py
```

Use a fresh output directory for each comparison. The launcher runs each mode in a fresh process and waits for it to finish before starting the next mode. It fixes OpenMP, MKL, and OpenBLAS to one thread.

All modes use the same maze, A* planner, differential-drive dynamics, and rectangular footprint with length 0.150 m and width 0.1125 m. `experiment.yaml` fixes simulation termination rules and seed-specific start perturbations. The summarizer checks the recorded starting pose of each seed across modes.

The legacy modes load the preserved optimizer and wrapper. Legacy CUDA overrides only the device used by that implementation. The v2 modes load the current implementation and select the device and graph flag using the PSDF configuration. The harness disables current-pose diagnostics for every mode.

`trial_timing.csv` records trial wall time, simulated goal or failure time, and initial optimizer setup time including acados code generation. `step_timing.csv` records the full solve call, its Taylor-parameter query including transfers, and its acados solve. The successful-step summary includes the first query. `graph_activity.jsonl` records observed graph creation and completed replay counts per seed.
