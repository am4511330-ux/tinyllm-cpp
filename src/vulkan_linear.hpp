#pragma once

#include <cstddef>
#include <vector>

namespace tinyllm::vulkan_linear {

bool available() noexcept;
void forward(
    const std::vector<float>& input,
    std::size_t row_count,
    std::size_t input_width,
    const std::vector<float>& weights,
    const std::vector<float>& bias,
    std::size_t output_width,
    std::vector<float>& output);

}  // namespace tinyllm::vulkan_linear
