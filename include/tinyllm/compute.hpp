#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace tinyllm {

enum class ComputeDevice {
    Automatic,
    Cpu,
    Cuda,
    Vulkan,
};

void set_compute_device(ComputeDevice device);
ComputeDevice compute_device() noexcept;
bool cuda_available() noexcept;
std::string compute_device_description();

bool try_linear_forward(
    const std::vector<float>& input,
    std::size_t row_count,
    std::size_t input_width,
    const std::vector<float>& weights,
    const std::vector<float>& bias,
    std::size_t output_width,
    std::vector<float>& output);

bool try_linear_backward(
    const std::vector<float>& input,
    std::size_t row_count,
    std::size_t input_width,
    const std::vector<float>& weights,
    std::size_t output_width,
    const std::vector<float>& output_gradient,
    std::vector<float>& weight_gradient,
    std::vector<float>& bias_gradient,
    std::vector<float>& input_gradient);

}  // namespace tinyllm
