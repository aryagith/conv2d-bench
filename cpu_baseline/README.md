# CPU baseline

Naive C++ 2D cross-correlation. **Correctness only** — compiled at `-O0`, no
SIMD, no OpenMP. This is the reference later implementations must match.

## Semantics

- Single channel, `float32`, row-major
- Stride 1, valid (no padding)
- Kernel is **not** flipped (same as CNNs / cuDNN)

See comments in [`conv2d.hpp`](conv2d.hpp).

## Build and test (no GPU)

Linux / Kaggle / WSL / MinGW:

```bash
make test
```

Windows with `g++` on PATH:

```text
g++ -std=c++17 -O0 -Wall -o test_conv2d test_conv2d.cpp
test_conv2d
```

MSVC (Developer Command Prompt):

```text
cl /std:c++17 /Od /W3 /EHsc /Fe:test_conv2d.exe test_conv2d.cpp
test_conv2d.exe
```

The test uses a 4×4 input and 3×3 kernel whose 2×2 output is computed by hand
in [`test_conv2d.cpp`](test_conv2d.cpp). Expect `PASS`.
