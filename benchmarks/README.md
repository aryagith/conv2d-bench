# Benchmarks

Reusable harness for every workload in this lab (`conv2d` first; later Monte
Carlo, etc.). This directory currently holds the **CSV schema** and a
**platform detector** only — no runner yet.

## CSV schema

One row per timed run. Include `platform` from day one so Kaggle T4 samples
stay usable after you switch to a laptop 4060.

| Column | Example | Notes |
| --- | --- | --- |
| `timestamp` | `2026-08-11T12:00:00Z` | UTC ISO-8601 |
| `git_sha` | `abc1234` | Short hash of the tree that produced the binary |
| `platform` | `kaggle-t4` | See ids below |
| `gpu_name` | `Tesla T4` | Empty for CPU-only rows if no GPU is visible |
| `driver_version` | `535.104.05` | From `nvidia-smi`; empty if no GPU |
| `cuda_runtime` | `12.2` | Toolkit/`nvcc` version; empty for CPU rows |
| `workload` | `conv2d` | Later: `monte_carlo`, … |
| `impl` | `cpu_naive` | `numpy`, `cuda_naive`, `cuda_optimized`, `cudnn`, … |
| `H` | `1024` | Input height |
| `W` | `1024` | Input width |
| `KH` | `3` | Kernel height |
| `KW` | `3` | Kernel width |
| `dtype` | `float32` | |
| `time_ms` | `12.34` | Wall time of the timed region (not including setup) |
| `gflops` | `8.1` | Optional; leave empty until defined per workload |
| `notes` | `gpu0; warmup=3` | Free text |

Suggested filename: `benchmarks/results/conv2d_<platform>_<YYYYMMDD>.csv`.

## Platform ids

| Id | When |
| --- | --- |
| `kaggle-t4` | Kaggle session, Tesla T4 (use even if the machine has T4 x2) |
| `kaggle-p100` | Kaggle session, Tesla P100 |
| `colab-t4` | Colab, Tesla T4 |
| `laptop-4060` | Local RTX 4060 |
| `local-cpu` | No GPU detected, not on Kaggle/Colab |
| `unknown` | Fallback |

Detection lives in [`platform.py`](platform.py): host env vars
(`KAGGLE_URL_BASE`, `COLAB_RELEASE_TAG`) plus `nvidia-smi` GPU name.

CPU implementations still fill `platform` (e.g. `cpu_naive` on `kaggle-t4` vs
`local-cpu`) so you can see host effects separately from GPU effects.

## Timing caveats

Kaggle numbers are noisy (shared hosts, clocks, T4 vs P100). Compare relative
speedups inside one session; keep absolute times tagged by `platform`. See
[docs/ENVIRONMENTS.md](../docs/ENVIRONMENTS.md).
