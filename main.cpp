// quarterbyte-infer
// Symmetric INT8 quantized linear + ReLU neural inference engine in pure C++20.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <utility>
#include <vector>

struct QuantTensor {
    size_t rows{};
    size_t cols{};
    float scale{};
    std::vector<int8_t> data;
};

QuantTensor quantize_symmetric(const std::vector<float>& src, size_t rows, size_t cols) {
    float max_abs = 1e-8f;
    for (float v : src) {
        max_abs = std::max(max_abs, std::fabs(v));
    }
    const float scale = max_abs / 127.0f;

    std::vector<int8_t> q(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        long val = std::lround(src[i] / scale);
        q[i] = static_cast<int8_t>(std::clamp(val, -127L, 127L));
    }
    return {rows, cols, scale, std::move(q)};
}

std::vector<float> linear_relu_int8(const QuantTensor& x,
                                    const QuantTensor& w,
                                    const std::vector<float>& bias) {
    std::vector<float> out(x.rows * w.rows, 0.0f);
    const float combined_scale = x.scale * w.scale;

    for (size_t r = 0; r < x.rows; ++r) {
        for (size_t o = 0; o < w.rows; ++o) {
            int32_t acc = 0;
            for (size_t k = 0; k < x.cols; ++k) {
                acc += static_cast<int32_t>(x.data[r * x.cols + k]) *
                       static_cast<int32_t>(w.data[o * w.cols + k]);
            }
            float val = static_cast<float>(acc) * combined_scale + bias[o];
            out[r * w.rows + o] = std::max(0.0f, val);
        }
    }
    return out;
}

int main() {
    std::vector<float> x_fp32 = {0.82f, -0.45f, 0.19f, 0.63f};
    std::vector<float> w_fp32 = {
         0.90f, -0.75f, -0.80f,  0.30f,
        -0.40f,  0.20f,  0.85f, -0.15f,
         0.35f,  0.60f, -0.25f,  0.70f
    };
    std::vector<float> bias = {0.10f, 0.05f, -0.05f};

    std::vector<float> ref(3, 0.0f);
    for (size_t o = 0; o < 3; ++o) {
        float acc = bias[o];
        for (size_t k = 0; k < 4; ++k) {
            acc += x_fp32[k] * w_fp32[o * 4 + k];
        }
        ref[o] = std::max(0.0f, acc);
    }

    auto qx = quantize_symmetric(x_fp32, 1, 4);
    auto qw = quantize_symmetric(w_fp32, 3, 4);
    auto qout = linear_relu_int8(qx, qw, bias);

    std::cout << std::fixed << std::setprecision(4);
    for (size_t i = 0; i < ref.size(); ++i) {
        std::cout << "Neuron " << i
                  << " | FP32: " << ref[i]
                  << " | INT8: " << qout[i]
                  << " | AbsErr: " << std::fabs(ref[i] - qout[i]) << "\n";
    }
    std::cout << "Weight RAM saved: "
              << (w_fp32.size() * sizeof(float)) << "B -> "
              << (qw.data.size() * sizeof(int8_t)) << "B (75% reduction)\n";
    return 0;
}
