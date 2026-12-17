#include "vulkan_linear.hpp"

#ifdef TINYLLM_WITH_VULKAN
#include "tinyllm/accelerator.hpp"

#include <vulkan/vulkan.h>
#ifdef _WIN32
#include <windows.h>
#elif defined(__linux__)
#include <unistd.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#endif

namespace tinyllm::vulkan_linear {

#ifdef TINYLLM_WITH_VULKAN
namespace {

std::filesystem::path executable_directory() {
#ifdef _WIN32
    wchar_t executable[MAX_PATH]{};
    const DWORD length = GetModuleFileNameW(nullptr, executable, MAX_PATH);
    if (length == 0 || length == MAX_PATH) {
        return {};
    }
    return std::filesystem::path(executable).parent_path();
#elif defined(__linux__)
    char executable[4096]{};
    const ssize_t length = readlink("/proc/self/exe", executable, sizeof(executable) - 1);
    if (length <= 0) {
        return {};
    }
    return std::filesystem::path(
        std::string(executable, static_cast<std::size_t>(length))).parent_path();
#elif defined(__APPLE__)
    char executable[4096]{};
    std::uint32_t size = sizeof(executable);
    if (_NSGetExecutablePath(executable, &size) != 0) {
        return {};
    }
    return std::filesystem::weakly_canonical(executable).parent_path();
#else
    return {};
#endif
}

void check(VkResult result, const char* operation) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed");
    }
}

std::vector<std::uint32_t> read_spirv() {
    namespace fs = std::filesystem;
    fs::path path = fs::current_path() / "vulkan_linear.spv";
    if (!fs::exists(path)) {
        const fs::path directory = executable_directory();
        if (!directory.empty()) {
            path = directory / "vulkan_linear.spv";
        }
    }
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error(
            "vulkan_linear.spv is missing; rebuild with the Vulkan SDK");
    }
    const std::streamsize size = input.tellg();
    if (size <= 0 || size % 4 != 0) {
        throw std::runtime_error("invalid Vulkan compute shader");
    }
    input.seekg(0, std::ios::beg);
    std::vector<std::uint32_t> spirv(static_cast<std::size_t>(size) / 4);
    input.read(reinterpret_cast<char*>(spirv.data()), size);
    if (!input) {
        throw std::runtime_error("failed to read Vulkan compute shader");
    }
    return spirv;
}

uint32_t find_memory_type(
    VkPhysicalDeviceMemoryProperties properties,
    uint32_t type_bits,
    VkMemoryPropertyFlags required) {
    for (uint32_t index = 0; index < properties.memoryTypeCount; ++index) {
        if ((type_bits & (1U << index)) != 0 &&
            (properties.memoryTypes[index].propertyFlags & required) == required) {
            return index;
        }
    }
    throw std::runtime_error("no compatible Vulkan memory type");
}

class VulkanLinear {
public:
    VulkanLinear() {
        VkApplicationInfo application{};
        application.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        application.pApplicationName = "TinyLLM";
        application.applicationVersion = VK_MAKE_API_VERSION(0, 1, 0, 0);
        application.pEngineName = "TinyLLM";
        application.apiVersion = VK_API_VERSION_1_0;
        VkInstanceCreateInfo instance_info{};
        instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        instance_info.pApplicationInfo = &application;
        check(vkCreateInstance(&instance_info, nullptr, &instance_), "vkCreateInstance");

        uint32_t device_count = 0;
        check(vkEnumeratePhysicalDevices(instance_, &device_count, nullptr),
              "vkEnumeratePhysicalDevices");
        if (device_count == 0) {
            throw std::runtime_error("no Vulkan physical device");
        }
        std::vector<VkPhysicalDevice> devices(device_count);
        check(vkEnumeratePhysicalDevices(instance_, &device_count, devices.data()),
              "vkEnumeratePhysicalDevices");
        physical_ = devices.front();
        for (VkPhysicalDevice device : devices) {
            VkPhysicalDeviceProperties properties{};
            vkGetPhysicalDeviceProperties(device, &properties);
            if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                physical_ = device;
                break;
            }
        }
        vkGetPhysicalDeviceMemoryProperties(physical_, &memory_properties_);

        uint32_t queue_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical_, &queue_count, nullptr);
        std::vector<VkQueueFamilyProperties> queues(queue_count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical_, &queue_count, queues.data());
        queue_family_ = queue_count;
        for (uint32_t index = 0; index < queue_count; ++index) {
            if ((queues[index].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
                queue_family_ = index;
                break;
            }
        }
        if (queue_family_ == queue_count) {
            throw std::runtime_error("no Vulkan compute queue");
        }

        float priority = 1.0F;
        VkDeviceQueueCreateInfo queue_info{};
        queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queue_info.queueFamilyIndex = queue_family_;
        queue_info.queueCount = 1;
        queue_info.pQueuePriorities = &priority;
        VkDeviceCreateInfo device_info{};
        device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        device_info.queueCreateInfoCount = 1;
        device_info.pQueueCreateInfos = &queue_info;
        check(vkCreateDevice(physical_, &device_info, nullptr, &device_),
              "vkCreateDevice");
        vkGetDeviceQueue(device_, queue_family_, 0, &queue_);

        VkCommandPoolCreateInfo pool_info{};
        pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool_info.queueFamilyIndex = queue_family_;
        pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        check(vkCreateCommandPool(device_, &pool_info, nullptr, &command_pool_),
              "vkCreateCommandPool");
    }

    ~VulkanLinear() {
        if (device_ != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device_, command_pool_, nullptr);
            vkDestroyDevice(device_, nullptr);
        }
        if (instance_ != VK_NULL_HANDLE) {
            vkDestroyInstance(instance_, nullptr);
        }
    }

    void forward(
        const std::vector<float>& input,
        std::size_t row_count,
        std::size_t input_width,
        const std::vector<float>& weights,
        const std::vector<float>& bias,
        std::size_t output_width,
        std::vector<float>& output) {
        const std::size_t output_count = row_count * output_width;
        const VkDeviceSize input_size = input.size() * sizeof(float);
        const VkDeviceSize weight_size = weights.size() * sizeof(float);
        const VkDeviceSize bias_size = bias.size() * sizeof(float);
        const VkDeviceSize output_size = output_count * sizeof(float);

        VkBuffer buffers[4]{};
        VkDeviceMemory memories[4]{};
        const VkDeviceSize sizes[4] = {input_size, weight_size, bias_size, output_size};
        const std::vector<float>* sources[3] = {&input, &weights, &bias};
        for (uint32_t index = 0; index < 4; ++index) {
            VkBufferCreateInfo buffer_info{};
            buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            buffer_info.size = sizes[index];
            buffer_info.usage =
                index == 3 ? VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                           : VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                 VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            VkMemoryPropertyFlags memory_flags =
                index == 3 ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                           : VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            check(vkCreateBuffer(device_, &buffer_info, nullptr, &buffers[index]),
                  "vkCreateBuffer");
            VkMemoryRequirements requirements{};
            vkGetBufferMemoryRequirements(device_, buffers[index], &requirements);
            VkMemoryAllocateInfo allocate{};
            allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            allocate.allocationSize = requirements.size;
            allocate.memoryTypeIndex = find_memory_type(
                memory_properties_, requirements.memoryTypeBits, memory_flags);
            check(vkAllocateMemory(device_, &allocate, nullptr, &memories[index]),
                  "vkAllocateMemory");
            check(vkBindBufferMemory(device_, buffers[index], memories[index], 0),
                  "vkBindBufferMemory");
            if (index < 3) {
                void* mapped = nullptr;
                check(vkMapMemory(device_, memories[index], 0, sizes[index], 0, &mapped),
                      "vkMapMemory");
                std::memcpy(mapped, sources[index]->data(), static_cast<std::size_t>(sizes[index]));
                vkUnmapMemory(device_, memories[index]);
            }
        }

        VkDescriptorSetLayoutBinding bindings[4]{};
        for (uint32_t index = 0; index < 4; ++index) {
            bindings[index].binding = index;
            bindings[index].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[index].descriptorCount = 1;
            bindings[index].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo layout_info{};
        layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layout_info.bindingCount = 4;
        layout_info.pBindings = bindings;
        VkDescriptorSetLayout descriptor_layout = VK_NULL_HANDLE;
        check(vkCreateDescriptorSetLayout(device_, &layout_info, nullptr, &descriptor_layout),
              "vkCreateDescriptorSetLayout");

        VkPipelineLayoutCreateInfo pipeline_layout_info{};
        pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipeline_layout_info.setLayoutCount = 1;
        pipeline_layout_info.pSetLayouts = &descriptor_layout;
        VkPushConstantRange push_range{};
        push_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push_range.offset = 0;
        push_range.size = 3 * sizeof(std::uint32_t);
        pipeline_layout_info.pushConstantRangeCount = 1;
        pipeline_layout_info.pPushConstantRanges = &push_range;
        VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
        check(vkCreatePipelineLayout(
                  device_, &pipeline_layout_info, nullptr, &pipeline_layout),
              "vkCreatePipelineLayout");

        VkDescriptorPoolSize pool_size{};
        pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pool_size.descriptorCount = 4;
        VkDescriptorPoolCreateInfo pool_info{};
        pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pool_info.maxSets = 1;
        pool_info.poolSizeCount = 1;
        pool_info.pPoolSizes = &pool_size;
        VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
        check(vkCreateDescriptorPool(device_, &pool_info, nullptr, &descriptor_pool),
              "vkCreateDescriptorPool");

        VkDescriptorSetAllocateInfo allocate_info{};
        allocate_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocate_info.descriptorPool = descriptor_pool;
        allocate_info.descriptorSetCount = 1;
        allocate_info.pSetLayouts = &descriptor_layout;
        VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
        check(vkAllocateDescriptorSets(device_, &allocate_info, &descriptor_set),
              "vkAllocateDescriptorSets");

        VkDescriptorBufferInfo buffer_infos[4]{};
        VkWriteDescriptorSet writes[4]{};
        for (uint32_t index = 0; index < 4; ++index) {
            buffer_infos[index].buffer = buffers[index];
            buffer_infos[index].offset = 0;
            buffer_infos[index].range = sizes[index];
            writes[index].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[index].dstSet = descriptor_set;
            writes[index].dstBinding = index;
            writes[index].descriptorCount = 1;
            writes[index].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[index].pBufferInfo = &buffer_infos[index];
        }
        vkUpdateDescriptorSets(device_, 4, writes, 0, nullptr);

        const auto spirv = read_spirv();
        VkShaderModuleCreateInfo shader_info{};
        shader_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        shader_info.codeSize = spirv.size() * sizeof(std::uint32_t);
        shader_info.pCode = spirv.data();
        VkShaderModule shader = VK_NULL_HANDLE;
        check(vkCreateShaderModule(device_, &shader_info, nullptr, &shader),
              "vkCreateShaderModule");

        VkComputePipelineCreateInfo pipeline_info{};
        pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipeline_info.layout = pipeline_layout;
        pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeline_info.stage.module = shader;
        pipeline_info.stage.pName = "main";
        VkPipeline pipeline = VK_NULL_HANDLE;
        check(vkCreateComputePipelines(
                  device_, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline),
              "vkCreateComputePipelines");

        VkCommandBufferAllocateInfo command_info{};
        command_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        command_info.commandPool = command_pool_;
        command_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        command_info.commandBufferCount = 1;
        VkCommandBuffer command = VK_NULL_HANDLE;
        check(vkAllocateCommandBuffers(device_, &command_info, &command),
              "vkAllocateCommandBuffers");

        VkCommandBufferBeginInfo begin_info{};
        begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        check(vkBeginCommandBuffer(command, &begin_info), "vkBeginCommandBuffer");
        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(
            command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
            0, 1, &descriptor_set, 0, nullptr);
        const std::uint32_t parameters[3] = {
            static_cast<std::uint32_t>(row_count),
            static_cast<std::uint32_t>(input_width),
            static_cast<std::uint32_t>(output_width),
        };
        vkCmdPushConstants(
            command, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
            0, sizeof(parameters), parameters);
        vkCmdDispatch(
            command,
            static_cast<std::uint32_t>((output_count + 255) / 256),
            1, 1);
        check(vkEndCommandBuffer(command), "vkEndCommandBuffer");

        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command;
        check(vkQueueSubmit(queue_, 1, &submit, VK_NULL_HANDLE), "vkQueueSubmit");
        check(vkQueueWaitIdle(queue_), "vkQueueWaitIdle");

        void* mapped = nullptr;
        check(vkMapMemory(device_, memories[3], 0, output_size, 0, &mapped),
              "vkMapMemory output");
        output.resize(output_count);
        std::memcpy(output.data(), mapped, static_cast<std::size_t>(output_size));
        vkUnmapMemory(device_, memories[3]);

        vkFreeCommandBuffers(device_, command_pool_, 1, &command);
        vkDestroyPipeline(device_, pipeline, nullptr);
        vkDestroyShaderModule(device_, shader, nullptr);
        vkDestroyDescriptorPool(device_, descriptor_pool, nullptr);
        vkDestroyPipelineLayout(device_, pipeline_layout, nullptr);
        vkDestroyDescriptorSetLayout(device_, descriptor_layout, nullptr);
        for (uint32_t index = 0; index < 4; ++index) {
            vkDestroyBuffer(device_, buffers[index], nullptr);
            vkFreeMemory(device_, memories[index], nullptr);
        }
    }

private:
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memory_properties_{};
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;
    VkCommandPool command_pool_ = VK_NULL_HANDLE;
};

}  // namespace
#endif

bool available() noexcept {
#ifdef TINYLLM_WITH_VULKAN
    return accelerator_status().vulkan_available;
#else
    return false;
#endif
}

void forward(
    const std::vector<float>& input,
    std::size_t row_count,
    std::size_t input_width,
    const std::vector<float>& weights,
    const std::vector<float>& bias,
    std::size_t output_width,
    std::vector<float>& output) {
#ifdef TINYLLM_WITH_VULKAN
    static VulkanLinear backend;
    backend.forward(input, row_count, input_width, weights, bias, output_width, output);
#else
    (void)input;
    (void)row_count;
    (void)input_width;
    (void)weights;
    (void)bias;
    (void)output_width;
    (void)output;
    throw std::runtime_error("Vulkan backend is not built");
#endif
}

}  // namespace tinyllm::vulkan_linear
