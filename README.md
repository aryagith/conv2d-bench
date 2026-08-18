# conv2d-bench

GPU compute / optimization lab. Workload #1 is **2D convolution** (the dense
primitive behind CNNs). Implementations are added one stage at a time and
compared for correctness first, then speed.

**This milestone:** Kaggle GPU verification, repo scaffold, and a naive CPU
C++ baseline. No CUDA kernels yet.

## Problem

Compute a single-channel, stride-1, **valid** 2D **cross-correlation**
(CNN / cuDNN convention: the kernel is **not** flipped) of a `float32`
image with a small kernel.

- Input: `H × W`
- Kernel: `KH × KW`
- Output: `(H - KH + 1) × (W - KW + 1)`
- Layout: row-major, one channel

Later stages (NumPy, CUDA naive, CUDA tiled, cuDNN) must match this output.

## Repo layout

| Path | Role |
| --- | --- |
| [cpu_baseline/](cpu_baseline/) | Naive C++ (this milestone) |
| [numpy_baseline/](numpy_baseline/) | Vectorized NumPy (later) |
| [cuda_naive/](cuda_naive/) | First CUDA kernel (later) |
| [cuda_optimized/](cuda_optimized/) | Tiling / coalescing (later) |
| [cudnn_reference/](cudnn_reference/) | cuDNN gold standard (later) |
| [benchmarks/](benchmarks/) | CSV schema + platform detector |
| [profiling/](profiling/) | Env-labeled profiling notes |
| [notebooks/](notebooks/) | Kaggle GPU setup notebook |
| [docs/ENVIRONMENTS.md](docs/ENVIRONMENTS.md) | Kaggle vs Colab vs laptop |

## Quick start (no GPU)

```bash
cd cpu_baseline
make test          # Linux / Kaggle / WSL / MinGW
```

Windows (Developer Command Prompt or any `g++` on PATH):

```text
g++ -std=c++17 -O0 -Wall -o test_conv2d test_conv2d.cpp
test_conv2d
```

## Kaggle

1. New notebook → Settings → Accelerator **GPU T4 x2** (or P100), Internet **On**.
2. Import or copy cells from [notebooks/01_kaggle_gpu_setup.ipynb](notebooks/01_kaggle_gpu_setup.ipynb)
   to confirm `nvidia-smi` and install `nvcc` if needed.
3. Clone this repo into `/kaggle/working` and re-pull every session.

Details and timing caveats: [docs/ENVIRONMENTS.md](docs/ENVIRONMENTS.md).

## Results

Times are only meaningful with a **platform** tag. Do not mix Kaggle T4, Kaggle
P100, and laptop 4060 into one average. Kaggle is shared/virtualized: treat
absolute milliseconds as noisy samples and compare speedups **within one session**.

| platform | impl | H | W | KH | KW | time_ms | notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| *(none yet)* | | | | | | | |

CSV columns are defined in [benchmarks/README.md](benchmarks/README.md).
Platform ids come from `python benchmarks/platform.py`.

Performance plot: added once the first timed CSV exists.

## Python extras (later benches)

```bash
pip install -r requirements.txt
```

Kaggle already has numpy/pandas/matplotlib. The CPU test does not need them.
