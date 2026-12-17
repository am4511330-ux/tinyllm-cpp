#pragma once

#include <cstdint>
#include <string>

namespace tinyllm {

struct AcceleratorStatus {
    bool cuda_available = false;
    bool vulkan_available = false;
    bool cpu_openmp_available = false;
    std::string cuda_device;
    std::string vulkan_device;
};

AcceleratorStatus accelerator_status();

}  // namespace tinyllm
