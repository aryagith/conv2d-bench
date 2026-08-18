// Hand-checked test for conv2d_naive. No GPU required.
//
// Input 4x4 (row-major):
//   1  2  3  4
//   5  6  7  8
//   9 10 11 12
//  13 14 15 16
//
// Kernel 3x3:
//   1  2  3
//   0  1  0
//  -1  0  1
//
// Output is 2x2. Cross-correlation (no kernel flip), stride 1, valid.
//
// out[0,0] = 1*1 + 2*2 + 3*3 + 5*0 + 6*1 + 7*0 + 9*(-1) + 10*0 + 11*1
//          = 1 + 4 + 9 + 0 + 6 + 0 - 9 + 0 + 11 = 22
// out[0,1] = 2*1 + 3*2 + 4*3 + 6*0 + 7*1 + 8*0 + 10*(-1) + 11*0 + 12*1
//          = 2 + 6 + 12 + 0 + 7 + 0 - 10 + 0 + 12 = 29
// out[1,0] = 5*1 + 6*2 + 7*3 + 9*0 + 10*1 + 11*0 + 13*(-1) + 14*0 + 15*1
//          = 5 + 12 + 21 + 0 + 10 + 0 - 13 + 0 + 15 = 50
// out[1,1] = 6*1 + 7*2 + 8*3 + 10*0 + 11*1 + 12*0 + 14*(-1) + 15*0 + 16*1
//          = 6 + 14 + 24 + 0 + 11 + 0 - 14 + 0 + 16 = 57

#include "conv2d.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

static bool almost_equal(float a, float b, float eps) {
    return std::fabs(a - b) <= eps;
}

int main() {
    const int H = 4;
    const int W = 4;
    const int KH = 3;
    const int KW = 3;
    const float input[16] = {
        1,  2,  3,  4,
        5,  6,  7,  8,
        9, 10, 11, 12,
       13, 14, 15, 16,
    };
    const float kernel[9] = {
        1, 2, 3,
        0, 1, 0,
       -1, 0, 1,
    };
    const float expected[4] = {22.0f, 29.0f, 50.0f, 57.0f};
    float output[4] = {0, 0, 0, 0};

    conv2d_naive(input, H, W, kernel, KH, KW, output);

    const int out_h = conv2d_out_extent(H, KH);
    const int out_w = conv2d_out_extent(W, KW);
    const float eps = 1e-5f;
    bool ok = (out_h == 2 && out_w == 2);

    std::printf("output %dx%d:\n", out_h, out_w);
    for (int y = 0; y < out_h; ++y) {
        for (int x = 0; x < out_w; ++x) {
            const float got = output[y * out_w + x];
            const float exp = expected[y * out_w + x];
            std::printf("  [%d,%d] got=%g expected=%g\n", y, x, got, exp);
            if (!almost_equal(got, exp, eps)) {
                ok = false;
            }
        }
    }

    if (!ok) {
        std::printf("FAIL\n");
        return EXIT_FAILURE;
    }
    std::printf("PASS\n");
    return EXIT_SUCCESS;
}
