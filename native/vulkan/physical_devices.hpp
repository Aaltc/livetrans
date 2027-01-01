#pragma once
#include <vulkan/vulkan.h>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Diagnostics and selection only: availability still requires a real decode.
namespace es_vk {
struct Device { uint32_t index, vendor, type; std::string uuid, name; bool compute; };
struct Inventory { std::vector<Device> devices; std::string json; };
inline std::string quote(const char * s) {
    std::ostringstream o; o << '"';
    for (; *s; ++s) {
        unsigned char c = static_cast<unsigned char>(*s);
        if (c == '"' || c == '\\') o << '\\' << *s;
        else if (c < 32) o << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c);
        else o << *s;
    }
    return o.str() + '"';
}
inline Inventory enumerate() {
    uint32_t loader = VK_API_VERSION_1_0;
    auto version = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceVersion"));
    if (version) version(&loader);
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "EchoSub device selection"; app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ci.pApplicationInfo = &app;
    VkInstance instance{};
    if (vkCreateInstance(&ci, nullptr, &instance) != VK_SUCCESS) throw std::runtime_error("Vulkan instance creation failed");
    struct Guard { VkInstance p; ~Guard() { vkDestroyInstance(p, nullptr); } } guard{instance};
    uint32_t count = 0;
    if (vkEnumeratePhysicalDevices(instance, &count, nullptr) != VK_SUCCESS) throw std::runtime_error("Vulkan enumeration failed");
    std::vector<VkPhysicalDevice> handles(count);
    if (count && vkEnumeratePhysicalDevices(instance, &count, handles.data()) != VK_SUCCESS) throw std::runtime_error("Vulkan enumeration changed; retry in a new worker");
    Inventory result; std::ostringstream out;
    out << "{\"loaderVersion\":" << loader << ",\"enumerationOnly\":true,\"devices\":[";
    for (uint32_t i = 0; i < count; ++i) {
        VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2}; props.pNext = &id;
        vkGetPhysicalDeviceProperties2(handles[i], &props);
        const auto & p = props.properties;
        std::ostringstream uuid;
        for (auto b : id.deviceUUID) uuid << std::hex << std::setw(2) << std::setfill('0') << int(b);
        uint32_t qcount = 0; vkGetPhysicalDeviceQueueFamilyProperties(handles[i], &qcount, nullptr);
        std::vector<VkQueueFamilyProperties> queues(qcount);
        vkGetPhysicalDeviceQueueFamilyProperties(handles[i], &qcount, queues.data());
        bool compute = false;
        for (auto & q : queues) compute |= q.queueCount && (q.queueFlags & VK_QUEUE_COMPUTE_BIT);
        uint32_t extcount = 0; vkEnumerateDeviceExtensionProperties(handles[i], nullptr, &extcount, nullptr);
        std::vector<VkExtensionProperties> exts(extcount);
        vkEnumerateDeviceExtensionProperties(handles[i], nullptr, &extcount, exts.data());
        bool f16query = p.apiVersion >= VK_API_VERSION_1_2;
        for (auto & e : exts) f16query |= std::strcmp(e.extensionName, "VK_KHR_shader_float16_int8") == 0;
        VkPhysicalDeviceShaderFloat16Int8Features f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        VkPhysicalDevice16BitStorageFeatures storage{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; features.pNext = &storage;
        if (f16query) storage.pNext = &f16;
        vkGetPhysicalDeviceFeatures2(handles[i], &features);
        VkPhysicalDeviceMemoryProperties memory{}; vkGetPhysicalDeviceMemoryProperties(handles[i], &memory);
        unsigned long long local = 0; bool host_local = false;
        for (uint32_t h = 0; h < memory.memoryHeapCount; ++h)
            if (memory.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) local += memory.memoryHeaps[h].size;
        for (uint32_t t = 0; t < memory.memoryTypeCount; ++t) {
            auto flags = memory.memoryTypes[t].propertyFlags;
            host_local |= (flags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) ==
                          (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        }
        result.devices.push_back({i, p.vendorID, static_cast<uint32_t>(p.deviceType), uuid.str(), p.deviceName, compute});
        if (i) out << ',';
        out << "{\"physicalIndex\":" << i << ",\"uuid\":" << quote(uuid.str().c_str())
            << ",\"name\":" << quote(p.deviceName) << ",\"vendorId\":" << p.vendorID << ",\"deviceId\":" << p.deviceID
            << ",\"deviceType\":" << p.deviceType << ",\"apiVersion\":" << p.apiVersion << ",\"driverVersion\":" << p.driverVersion
            << ",\"computeQueue\":" << (compute ? "true" : "false")
            << ",\"shaderFloat16\":" << (f16.shaderFloat16 ? "true" : "false")
            << ",\"storageBuffer16BitAccess\":" << (storage.storageBuffer16BitAccess ? "true" : "false")
            << ",\"hostVisibleDeviceLocalMemory\":" << (host_local ? "true" : "false")
            << ",\"deviceLocalHeapBytes\":" << local
            << ",\"maxComputeSharedMemorySize\":" << p.limits.maxComputeSharedMemorySize
            << ",\"maxComputeWorkGroupInvocations\":" << p.limits.maxComputeWorkGroupInvocations << '}';
    }
    result.json = out.str() + "]}"; return result;
}
}
