#include "tinyllm/compute.hpp"
#include "tinyllm/accelerator.hpp"

#include <cstdint>
#include <stdexcept>

#ifdef TINYLLM_WITH_CUDA
#include "cuda_linear.hpp"
#endif
#ifdef TINYLLM_WITH_VULKAN
#include "vulkan_linear.hpp"
#endif

namespace tinyllm {
namespace {

ComputeDevice selected_device = ComputeDevice::Automatic;
constexpr std::uint64_t kAutomaticCudaOperationThreshold = 500'000;

bool should_use_cuda(
    std::size_t row_count,
    std::size_t input_width,
    std::size_t output_width) noexcept {
    if (selected_device == ComputeDevice::Cpu) {
        return false;
    }
    if (selected_device == ComputeDevice::Cuda) {
#ifdef TINYLLM_WITH_CUDA
        return cuda_available();
#else
        return true;
#endif
    }
    if (selected_device == ComputeDevice::Vulkan) {
        return false;
    }
    if (selected_device == ComputeDevice::Automatic &&
        !cuda_available()) {
        return false;
    }
    const std::uint64_t operations =
        static_cast<std::uint64_t>(row_count) * input_width * output_width;
    return operations >= kAutomaticCudaOperationThreshold;
}

}  // namespace

void set_compute_device(ComputeDevice device) {
    if (device == ComputeDevice::Cuda && !cuda_available()) {
        throw std::runtime_error(
            "CUDA was requested but no compatible CUDA device is available");
    }
    if (device == ComputeDevice::Vulkan) {
#ifdef TINYLLM_WITH_VULKAN
        if (!vulkan_linear::available()) {
            throw std::runtime_error(
                "Vulkan was requested but no compatible Vulkan GPU is available");
        }
#else
        throw std::runtime_error("Vulkan backend is not built");
#endif
    }
    selected_device = device;
}

ComputeDevice compute_device() noexcept {
    return selected_device;
}

bool cuda_available() noexcept {
#ifdef TINYLLM_WITH_CUDA
    return cuda_linear::available();
#else
    return false;
#endif
}

std::string compute_device_description() {
    if (selected_device == ComputeDevice::Cpu) {
        return "CPU selected";
    }
    if (selected_device == ComputeDevice::Cuda) {
        return "CUDA dense layers; CPU data, attention, and optimizer";
    }
    if (selected_device == ComputeDevice::Vulkan) {
        return "Vulkan dense forward; CPU attention and optimizer";
    }
    const AcceleratorStatus status = accelerator_status();
    if (status.vulkan_available) {
        return "automatic: CPU plus Vulkan (" + status.vulkan_device +
               ") for larger dense layers";
    }
    if (cuda_available()) {
        return "automatic: CPU plus CUDA for larger dense layers";
    }
    return "automatic: CPU (CUDA unavailable)";
}

bool try_linear_forward(
    const std::vector<float>& input,
    std::size_t row_count,
    std::size_t input_width,
    const std::vector<float>& weights,
    const std::vector<float>& bias,
    std::size_t output_width,
    std::vector<float>& output) {
#ifdef TINYLLM_WITH_VULKAN
    if (selected_device == ComputeDevice::Vulkan ||
        (selected_device == ComputeDevice::Automatic &&
         vulkan_linear::available() &&
         static_cast<std::uint64_t>(row_count) * input_width * output_width >=
             kAutomaticCudaOperationThreshold)) {
        vulkan_linear::forward(
            input, row_count, input_width, weights, bias, output_width, output);
        return true;
    }
#endif
#ifdef TINYLLM_WITH_CUDA
    if (should_use_cuda(row_count, input_width, output_width)) {
        cuda_linear::forward(
            input, row_count, input_width, weights, bias, output_width, output);
        return true;
    }
#else
    (void)input;
    (void)row_count;
    (void)input_width;
    (void)weights;
    (void)bias;
    (void)output_width;
    (void)output;
#endif
    return false;
}

bool try_linear_backward(
    const std::vector<float>& input,
    std::size_t row_count,
    std::size_t input_width,
    const std::vector<float>& weights,
    std::size_t output_width,
    const std::vector<float>& output_gradient,
    std::vector<float>& weight_gradient,
    std::vector<float>& bias_gradient,
    std::vector<float>& input_gradient) {
#ifdef TINYLLM_WITH_CUDA
    if (should_use_cuda(row_count, input_width, output_width)) {
        cuda_linear::backward(
            input, row_count, input_width, weights, output_width,
            output_gradient, weight_gradient, bias_gradient, input_gradient);
        return true;
    }
#else
    (void)input;
    (void)row_count;
    (void)input_width;
    (void)weights;
    (void)output_width;
    (void)output_gradient;
    (void)weight_gradient;
    (void)bias_gradient;
    (void)input_gradient;
#endif
    return false;
}

}  // namespace tinyllm
