#include "tinyllm/accelerator.hpp"

#ifdef TINYLLM_WITH_VULKAN
#include <vulkan/vulkan.h>

#include <vector>
#endif

namespace tinyllm {

AcceleratorStatus accelerator_status() {
    AcceleratorStatus status;
#ifdef TINYLLM_WITH_OPENMP
    status.cpu_openmp_available = true;
#endif

#ifdef TINYLLM_WITH_CUDA
    status.cuda_available = true;
    status.cuda_device = "NVIDIA CUDA device";
#endif

#ifdef TINYLLM_WITH_VULKAN
    VkApplicationInfo application{};
    application.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    application.pApplicationName = "TinyLLM";
    application.applicationVersion = VK_MAKE_API_VERSION(0, 1, 0, 0);
    application.pEngineName = "TinyLLM";
    application.apiVersion = VK_API_VERSION_1_0;
    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &application;
    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&instance_info, nullptr, &instance) == VK_SUCCESS) {
        std::uint32_t device_count = 0;
        if (vkEnumeratePhysicalDevices(instance, &device_count, nullptr) == VK_SUCCESS &&
            device_count > 0) {
            std::vector<VkPhysicalDevice> devices(device_count);
            if (vkEnumeratePhysicalDevices(instance, &device_count, devices.data()) ==
                VK_SUCCESS) {
                for (const VkPhysicalDevice device : devices) {
                    VkPhysicalDeviceProperties properties{};
                    vkGetPhysicalDeviceProperties(device, &properties);
                    if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
                        properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
                        status.vulkan_available = true;
                        status.vulkan_device = properties.deviceName;
                        break;
                    }
                }
            }
        }
        vkDestroyInstance(instance, nullptr);
    }
#endif
    return status;
}

}  // namespace tinyllm
