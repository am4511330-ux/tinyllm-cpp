#include "cuda_linear.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace tinyllm::cuda_linear {
namespace {

void check_cuda(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(result));
    }
}

class DeviceFloats {
public:
    explicit DeviceFloats(std::size_t count) {
        if (count != 0) {
            check_cuda(cudaMalloc(&data_, count * sizeof(float)), "cudaMalloc");
        }
    }

    ~DeviceFloats() {
        if (data_ != nullptr) {
            cudaFree(data_);
        }
    }

    DeviceFloats(const DeviceFloats&) = delete;
    DeviceFloats& operator=(const DeviceFloats&) = delete;

    float* get() noexcept {
        return data_;
    }

private:
    float* data_ = nullptr;
};

__global__ void linear_forward_kernel(
    const float* input,
    const float* weights,
    const float* bias,
    float* output,
    std::size_t row_count,
    std::size_t input_width,
    std::size_t output_width) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t element_count = row_count * output_width;
    if (index >= element_count) {
        return;
    }
    const std::size_t row = index / output_width;
    const std::size_t column = index % output_width;
    float value = bias[column];
    for (std::size_t inner = 0; inner < input_width; ++inner) {
        value += input[row * input_width + inner] *
                 weights[column * input_width + inner];
    }
    output[index] = value;
}

__global__ void linear_input_gradient_kernel(
    const float* output_gradient,
    const float* weights,
    float* input_gradient,
    std::size_t row_count,
    std::size_t input_width,
    std::size_t output_width) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t element_count = row_count * input_width;
    if (index >= element_count) {
        return;
    }
    const std::size_t row = index / input_width;
    const std::size_t input_index = index % input_width;
    float value = 0.0F;
    for (std::size_t output = 0; output < output_width; ++output) {
        value += output_gradient[row * output_width + output] *
                 weights[output * input_width + input_index];
    }
    input_gradient[index] = value;
}

__global__ void linear_weight_gradient_kernel(
    const float* input,
    const float* output_gradient,
    float* weight_gradient,
    std::size_t row_count,
    std::size_t input_width,
    std::size_t output_width) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t element_count = output_width * input_width;
    if (index >= element_count) {
        return;
    }
    const std::size_t output = index / input_width;
    const std::size_t input_index = index % input_width;
    float value = weight_gradient[index];
    for (std::size_t row = 0; row < row_count; ++row) {
        value += output_gradient[row * output_width + output] *
                 input[row * input_width + input_index];
    }
    weight_gradient[index] = value;
}

__global__ void linear_bias_gradient_kernel(
    const float* output_gradient,
    float* bias_gradient,
    std::size_t row_count,
    std::size_t output_width) {
    const std::size_t output =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (output >= output_width) {
        return;
    }
    float value = bias_gradient[output];
    for (std::size_t row = 0; row < row_count; ++row) {
        value += output_gradient[row * output_width + output];
    }
    bias_gradient[output] = value;
}

std::size_t grid_size(std::size_t count) {
    constexpr std::size_t threads_per_block = 256;
    return (count + threads_per_block - 1) / threads_per_block;
}

void copy_to_device(
    float* destination,
    const std::vector<float>& source,
    const char* operation) {
    if (!source.empty()) {
        check_cuda(
            cudaMemcpy(destination, source.data(), source.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            operation);
    }
}

}  // namespace

bool available() noexcept {
    int device_count = 0;
    const cudaError_t result = cudaGetDeviceCount(&device_count);
    if (result != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return device_count > 0;
}

void forward(
    const std::vector<float>& input,
    std::size_t row_count,
    std::size_t input_width,
    const std::vector<float>& weights,
    const std::vector<float>& bias,
    std::size_t output_width,
    std::vector<float>& output) {
    check_cuda(cudaSetDevice(0), "cudaSetDevice");
    const std::size_t output_count = row_count * output_width;
    DeviceFloats device_input(input.size());
    DeviceFloats device_weights(weights.size());
    DeviceFloats device_bias(bias.size());
    DeviceFloats device_output(output_count);
    copy_to_device(device_input.get(), input, "copy input to CUDA");
    copy_to_device(device_weights.get(), weights, "copy weights to CUDA");
    copy_to_device(device_bias.get(), bias, "copy bias to CUDA");

    constexpr unsigned int threads_per_block = 256;
    linear_forward_kernel<<<
        static_cast<unsigned int>(grid_size(output_count)),
        threads_per_block>>>(
        device_input.get(), device_weights.get(), device_bias.get(),
        device_output.get(), row_count, input_width, output_width);
    check_cuda(cudaGetLastError(), "launch CUDA linear forward kernel");
    output.resize(output_count);
    check_cuda(
        cudaMemcpy(output.data(), device_output.get(), output_count * sizeof(float),
                   cudaMemcpyDeviceToHost),
        "copy CUDA linear output");
}

void backward(
    const std::vector<float>& input,
    std::size_t row_count,
    std::size_t input_width,
    const std::vector<float>& weights,
    std::size_t output_width,
    const std::vector<float>& output_gradient,
    std::vector<float>& weight_gradient,
    std::vector<float>& bias_gradient,
    std::vector<float>& input_gradient) {
    check_cuda(cudaSetDevice(0), "cudaSetDevice");
    const std::size_t input_count = row_count * input_width;
    const std::size_t weight_count = input_width * output_width;
    input_gradient.resize(input_count);

    DeviceFloats device_input(input.size());
    DeviceFloats device_weights(weights.size());
    DeviceFloats device_output_gradient(output_gradient.size());
    DeviceFloats device_input_gradient(input_count);
    DeviceFloats device_weight_gradient(weight_count);
    DeviceFloats device_bias_gradient(output_width);
    copy_to_device(device_input.get(), input, "copy backward input to CUDA");
    copy_to_device(device_weights.get(), weights, "copy backward weights to CUDA");
    copy_to_device(
        device_output_gradient.get(), output_gradient,
        "copy output gradient to CUDA");
    copy_to_device(
        device_weight_gradient.get(), weight_gradient,
        "copy accumulated weight gradient to CUDA");
    copy_to_device(
        device_bias_gradient.get(), bias_gradient,
        "copy accumulated bias gradient to CUDA");

    constexpr unsigned int threads_per_block = 256;
    linear_input_gradient_kernel<<<
        static_cast<unsigned int>(grid_size(input_count)),
        threads_per_block>>>(
        device_output_gradient.get(), device_weights.get(),
        device_input_gradient.get(), row_count, input_width, output_width);
    check_cuda(cudaGetLastError(), "launch CUDA input gradient kernel");
    linear_weight_gradient_kernel<<<
        static_cast<unsigned int>(grid_size(weight_count)),
        threads_per_block>>>(
        device_input.get(), device_output_gradient.get(),
        device_weight_gradient.get(), row_count, input_width, output_width);
    check_cuda(cudaGetLastError(), "launch CUDA weight gradient kernel");
    linear_bias_gradient_kernel<<<
        static_cast<unsigned int>(grid_size(output_width)),
        threads_per_block>>>(
        device_output_gradient.get(), device_bias_gradient.get(),
        row_count, output_width);
    check_cuda(cudaGetLastError(), "launch CUDA bias gradient kernel");

    check_cuda(
        cudaMemcpy(input_gradient.data(), device_input_gradient.get(),
                   input_count * sizeof(float), cudaMemcpyDeviceToHost),
        "copy CUDA input gradient");
    check_cuda(
        cudaMemcpy(weight_gradient.data(), device_weight_gradient.get(),
                   weight_count * sizeof(float), cudaMemcpyDeviceToHost),
        "copy CUDA weight gradient");
    check_cuda(
        cudaMemcpy(bias_gradient.data(), device_bias_gradient.get(),
                   output_width * sizeof(float), cudaMemcpyDeviceToHost),
        "copy CUDA bias gradient");
}

}  // namespace tinyllm::cuda_linear
