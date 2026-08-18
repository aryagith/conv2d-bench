#pragma once

// Naive single-channel 2D cross-correlation (CNN / cuDNN convention).
//
// Semantics:
//   - float32, row-major
//   - one channel (no NCHW / batch)
//   - stride 1
//   - valid (no padding): output is (H - KH + 1) by (W - KW + 1)
//   - the kernel is NOT flipped (cross-correlation, not textbook convolution)
//
// This is an unoptimized correctness baseline: triple loop, no SIMD, no OpenMP.
// Build with -O0. Later CUDA/cuDNN implementations must match this output.

#include <stdexcept>

inline int conv2d_out_extent(int in, int k) {
    if (k < 1 || in < k) {
        throw std::invalid_argument("kernel must be >= 1 and not larger than input");
    }
    return in - k + 1;
}

inline void conv2d_naive(const float* input, int H, int W,
                         const float* kernel, int KH, int KW,
                         float* output) {
    const int out_h = conv2d_out_extent(H, KH);
    const int out_w = conv2d_out_extent(W, KW);

    for (int y = 0; y < out_h; ++y) {
        for (int x = 0; x < out_w; ++x) {
            float acc = 0.0f;
            for (int ky = 0; ky < KH; ++ky) {
                for (int kx = 0; kx < KW; ++kx) {
                    const float in_val = input[(y + ky) * W + (x + kx)];
                    const float k_val = kernel[ky * KW + kx];
                    acc += in_val * k_val;
                }
            }
            output[y * out_w + x] = acc;
        }
    }
}
