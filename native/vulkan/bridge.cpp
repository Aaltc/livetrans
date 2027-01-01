#include "whisper.h"
#include "ggml-backend.h"
#include <cstring>
#include <cstdio>
#include <fstream>
#include <filesystem>
#include <vector>
#include <cstdlib>
#include <mutex>
#ifdef ES_VULKAN_SELECTION
#include "physical_devices.hpp"
#endif
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

static thread_local bool gpu_started = false, gpu_failed = false;
static std::mutex selection_mutex;
static bool initialized = false;
static std::string selected_uuid, selected_name;
static void init_backends() {
    std::lock_guard<std::mutex> lock(selection_mutex);
    initialized = true;
    ggml_backend_load_all();
}
// ABI 2 remains compatible. Strict selection requires these optional exports.
#ifdef ES_VULKAN_SELECTION
API const char * es_vulkan_inventory() {
    static thread_local std::string json;
    try { json = es_vk::enumerate().json; } catch (...) { json = "{\"error\":\"Vulkan enumeration failed\"}"; }
    return json.c_str();
}
API int es_select_device_uuid(const char * uuid) {
    try {
        std::lock_guard<std::mutex> lock(selection_mutex);
        if (!uuid || initialized) return -1; // One immutable selection per worker.
        const auto inventory = es_vk::enumerate();
        const es_vk::Device * match = nullptr;
        for (const auto & d : inventory.devices) if (d.uuid == uuid) {
            if (match) return -1; // Ambiguous ICDs: do not guess.
            match = &d;
        }
        if (!match || !match->compute || (match->type != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
                                        match->type != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)) return -1;
        const auto mask = std::to_string(match->index);
#ifdef _WIN32
        if (_putenv_s("GGML_VK_VISIBLE_DEVICES", mask.c_str())) return -1;
#else
        if (setenv("GGML_VK_VISIBLE_DEVICES", mask.c_str(), 1)) return -1;
#endif
        selected_uuid = match->uuid; selected_name = match->name;
        return 0;
    } catch (...) { return -1; }
}
API const char * es_selected_device_uuid() { return selected_uuid.c_str(); }
#endif
API int es_abi_version() { return 2; }
static void logger(enum ggml_log_level, const char * text, void *) {
    std::fputs(text, stderr);
    if (std::strstr(text, "whisper_backend_init_gpu: using ")) gpu_started = true;
    if (std::strstr(text, "failed to initialize") ||
        std::strstr(text, "no GPU found")) gpu_failed = true;
}
static bool gpu(ggml_backend_dev_t dev) {
    const auto type = ggml_backend_dev_type(dev);
    return type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
}
API int es_device_count() {
    init_backends();
    int count = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev = ggml_backend_dev_get(i);
        if (std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "Vulkan") == 0 &&
            gpu(dev)) ++count;
    }
    return count;
}
API int es_ftype(void * p) { return whisper_model_ftype(static_cast<whisper_context *>(p)); }
API const char * es_device_name(int index) {
    init_backends();
    int n = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev = ggml_backend_dev_get(i);
        if (gpu(dev) && std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "Vulkan") == 0 && n++ == index)
            return ggml_backend_dev_description(dev);
    }
    return "";
}
// Read via a UTF-8 filesystem path; upstream's Windows narrow fopen cannot
// reliably open models extracted into Chinese directories. Bytes remain local
// to initialization; whisper copies tensor data into its owned buffers.
static whisper_context * load(const char * path, whisper_context_params params) {
    std::ifstream file(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
    if (!file) return nullptr;
    const auto size = file.tellg();
    if (size <= 0) return nullptr;
    std::vector<char> bytes(static_cast<size_t>(size));
    file.seekg(0);
    if (!file.read(bytes.data(), bytes.size())) return nullptr;
    return whisper_init_from_buffer_with_params(bytes.data(), bytes.size(), params);
}
API void * es_open_cpu(const char * path) {
    try {
        auto params = whisper_context_default_params();
        params.use_gpu = false;
        whisper_log_set(logger, nullptr);
        return load(path, params);
    } catch (...) { return nullptr; }
}
// Refuse to advertise Vulkan when the compiled backend has no Vulkan GPU.
API void * es_open(const char * path, int device) {
    try {
    init_backends();
    int count = 0, whisper_index = 0, selected_index = -1;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev = ggml_backend_dev_get(i);
        auto reg = ggml_backend_dev_backend_reg(dev);
        if (std::strcmp(ggml_backend_reg_name(reg), "Vulkan") == 0 &&
            gpu(dev)) {
            if (count == device) {
                if (!selected_uuid.empty() && (device != 0 || selected_name != ggml_backend_dev_description(dev))) return nullptr;
                selected_index = whisper_index;
            }
            ++count;
        }
        if (gpu(dev)) ++whisper_index;
    }
    if (device < 0 || device >= count || selected_index < 0 || (!selected_uuid.empty() && count != 1)) return nullptr;
    auto params = whisper_context_default_params();
    params.use_gpu = true;
    params.gpu_device = selected_index;
    gpu_started = gpu_failed = false;
    whisper_log_set(logger, nullptr);
    auto ctx = load(path, params);
    if (ctx && (!gpu_started || gpu_failed)) {
        whisper_free(ctx);
        return nullptr;
    }
    return ctx;
    } catch (...) { return nullptr; }
}
API int es_decode(void * ptr, const float * pcm, int n, int threads, const char * prompt) {
    try {
    auto ctx = static_cast<whisper_context *>(ptr);
    auto p = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    p.n_threads = threads;
    p.language = "en";
    p.translate = false;
    p.no_context = true;
    p.initial_prompt = prompt;
    p.print_realtime = p.print_progress = p.print_timestamps = p.print_special = false;
    p.token_timestamps = false;
    p.temperature = p.temperature_inc = 0;
    if (whisper_full(ctx, p, pcm, n)) return -1;
    return whisper_full_n_segments(ctx);
    } catch (...) { return -1; }
}
API int es_decode_v2(void * ptr, const float * pcm, int n, int threads, const char * prompt,
                     int beam, float length_penalty, float logprob, float no_speech) {
    if (!ptr || !pcm || n <= 0 || threads < 1 || threads > 16 || beam < 1) return -1;
    try {
        auto p = whisper_full_default_params(beam > 1 ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY);
        p.n_threads = threads;
        p.language = "en";
        p.translate = false;
        p.no_context = true;
        p.initial_prompt = prompt;
        p.print_realtime = p.print_progress = p.print_timestamps = p.print_special = false;
        p.token_timestamps = false;
        p.temperature = p.temperature_inc = 0;
        p.beam_search.beam_size = beam;
        p.length_penalty = length_penalty;
        p.logprob_thold = logprob;
        p.no_speech_thold = no_speech;
        auto ctx = static_cast<whisper_context *>(ptr);
        if (whisper_full(ctx, p, pcm, n)) return -1;
        return whisper_full_n_segments(ctx);
    } catch (...) { return -1; }
}
API const char * es_text(void * p, int i) { return whisper_full_get_segment_text(static_cast<whisper_context *>(p), i); }
API double es_start(void * p, int i) { return whisper_full_get_segment_t0(static_cast<whisper_context *>(p), i) / 100.0; }
API double es_end(void * p, int i) { return whisper_full_get_segment_t1(static_cast<whisper_context *>(p), i) / 100.0; }
API double es_no_speech(void * p, int i) { return whisper_full_get_segment_no_speech_prob(static_cast<whisper_context *>(p), i); }
API double es_logprob(void * p, int i) {
    auto ctx = static_cast<whisper_context *>(p);
    int n = whisper_full_n_tokens(ctx, i);
    double sum = 0;
    for (int j = 0; j < n; ++j) sum += whisper_full_get_token_data(ctx, i, j).plog;
    return n ? sum / n : -100;
}
API void es_close(void * p) { if (p) whisper_free(static_cast<whisper_context *>(p)); }
