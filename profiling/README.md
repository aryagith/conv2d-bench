# Profiling

Store profiling **notes** here, not just raw dumps. Every note must say
**which environment** it was captured on. Kaggle T4 numbers are not comparable
to a laptop 4060.

## Template for a note

```markdown
# <workload> / <impl> — <date>

- Environment: kaggle-t4 | kaggle-p100 | laptop-4060 | ...
- GPU (nvidia-smi name):
- Driver / nvcc:
- Tool: wall-clock | nvprof | Nsight Compute | ...
- Git SHA:
- Problem size (H, W, KH, KW):

## What I measured
## What I think it means
## Caveats
Kaggle sessions are shared/virtualized; clocks and contention vary.
```

## What is available where

| Environment | Typical tools |
| --- | --- |
| Kaggle | Host timers, CUDA events, sometimes `nvprof`. Not full Nsight Compute. |
| Colab | Similar to Kaggle. |
| Local 4060 | Nsight Compute, Nsight Systems. |

Raw `.ncu-rep` / `.nsys-rep` files are gitignored; write a markdown note that
summarizes them.
