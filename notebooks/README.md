# Notebooks

| Notebook | Purpose |
| --- | --- |
| [01_kaggle_gpu_setup.ipynb](01_kaggle_gpu_setup.ipynb) | Enable GPU, `nvidia-smi`, install `nvcc` if missing, print `platform` id |

Import this notebook into Kaggle (**File → Import Notebook**) or paste the cells
into a new GPU notebook. It is a **setup/verify** notebook, not the place we
will compile production CUDA later — that will use `nvcc` on cloned `.cu` files.
