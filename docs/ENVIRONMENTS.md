# Environments

This repo is meant to be `git clone`d into Kaggle, Colab, or a local machine.
Library code must not hardcode `C:\...` or `/kaggle/...` paths. Use the working
directory, `CONV2D_BENCH_ROOT`, or CLI arguments.

## What is Kaggle-specific vs local

| Need | Kaggle | Colab | Local RTX 4060 (later) |
| --- | --- | --- | --- |
| GPU driver | Attached when Accelerator = GPU; check with `nvidia-smi` | Runtime → GPU | Install NVIDIA driver |
| `nvcc` (compile kernels) | Often **missing**; install per session (see below) | Often present; install toolkit if missing | CUDA Toolkit install |
| Python (numpy/pandas) | Preinstalled | Preinstalled | `pip install -r requirements.txt` |
| Persistent disk | Ephemeral. `/kaggle/working` only if Persistence = Files only. Re-clone each session. | Drive mount optional | Normal disk |
| Profiling | Basic timing; `nvprof` if present. **Not** full Nsight Compute. | Similar to Kaggle | Nsight Compute / Nsight Systems |
| Internet | Must be **On** for `git clone` and `apt-get` | Usually on | Local |

Do **not** install an NVIDIA driver inside a Kaggle/Colab notebook. If `nvidia-smi`
is missing, the accelerator is not attached — fix the UI setting and restart.

## Kaggle

### Enable GPU

1. Phone-verify the account if GPU is greyed out. Check remaining GPU hours
   (about 30 h/week on the free tier).
2. **Code → New Notebook**.
3. Right sidebar **Settings**:
   - **Accelerator:** `GPU T4 x2` (preferred) or `GPU P100`.
   - **Internet:** On.
   - **Persistence:** Files only (`/kaggle/working` may survive a stop; pip/apt
     installs and `/kaggle/tmp` do not).
4. Sessions last on the order of 9–12 hours and die on idle timeout. Push
   results to GitHub or download CSVs before the session ends.

Kaggle ships a **driver** when a GPU is attached. The **CUDA toolkit / `nvcc`**
is often absent until you install it in that session. PyTorch can see the GPU
without `nvcc`; compiling `.cu` files cannot.

### Verify and install `nvcc`

See [notebooks/01_kaggle_gpu_setup.ipynb](../notebooks/01_kaggle_gpu_setup.ipynb).

```bash
nvidia-smi
nvcc --version   # often fails until toolkit is installed
apt-get update
apt-get install -y nvidia-cuda-toolkit
nvcc --version
```

`nvidia-smi` reports the **driver** CUDA capability. `nvcc` reports the
**toolkit** you compile with. They often differ; that is expected. Ubuntu's
`nvidia-cuda-toolkit` may be older than the driver. Do not install a GPU driver
in the notebook.

### Clone this repo

```bash
cd /kaggle/working
git clone https://github.com/<you>/conv2d-bench.git
cd conv2d-bench
```

Re-clone or `git pull` every new session.

### Timing caveats (do not over-interpret Kaggle numbers)

- Shared/virtualized hosts: clocks, contention, and neighbor jobs can move wall
  times by tens of percent between sessions.
- T4 and P100 are different architectures. Never average them as one "Kaggle" number.
- On T4 x2, pin single-kernel benches to **GPU 0** unless you are testing multi-GPU.
- Boost/thermal behavior differs from a dedicated laptop GPU.
- Use **relative** speedups *within one session* as the learning signal. Store
  absolute milliseconds as `platform`-tagged samples (`kaggle-t4`, `kaggle-p100`).
  Do not rank a Kaggle T4 against a laptop 4060 as if they were the same machine.

## Colab

- **Runtime → Change runtime type → GPU**.
- Detect with env var `COLAB_RELEASE_TAG`.
- Toolkit/`nvcc` is often available; if not, install a CUDA toolkit package for
  that image rather than a driver.
- Platform id: `colab-t4` (or whatever `nvidia-smi` reports).

## Local laptop (RTX 4060, later)

- Install a matching NVIDIA driver and CUDA Toolkit (includes `nvcc`).
- `pip install -r requirements.txt` for plotting/harness Python.
- Full **Nsight Compute** profiling belongs here, not on Kaggle.
- Platform id: `laptop-4060`.
- Do not assume Kaggle's apt packages or preinstalled PyTorch stack exist.

## CPU-only (this milestone)

The naive C++ baseline needs a C++17 compiler only (`g++` or MSVC). No GPU,
no pip packages. See [cpu_baseline/README.md](../cpu_baseline/README.md).
