#pragma once

#include <cstddef>
#include <vector>

namespace tinyllm::cuda_linear {

bool available() noexcept;
void forward(
    const std::vector<float>& input,
    std::size_t row_count,
    std::size_t input_width,
    const std::vector<float>& weights,
    const std::vector<float>& bias,
    std::size_t output_width,
    std::vector<float>& output);
void backward(
    const std::vector<float>& input,
    std::size_t row_count,
    std::size_t input_width,
    const std::vector<float>& weights,
    std::size_t output_width,
    const std::vector<float>& output_gradient,
    std::vector<float>& weight_gradient,
    std::vector<float>& bias_gradient,
    std::vector<float>& input_gradient);

}  // namespace tinyllm::cuda_linear
