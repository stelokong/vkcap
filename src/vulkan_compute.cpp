#include "vulkan_compute.hpp"
#include "color_math.hpp"

#include "rgb_to_yuv_nv12_spv.hpp"
#include "rgb_to_yuv_p010_spv.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <format>
#include <iostream>
#include <libdrm/drm_fourcc.h>
#include <linux/dma-buf.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace vkcap {

namespace {

struct DrmFormatMapping {
    uint32_t drm_fourcc;
    VkFormat vk_format;
    VkFormat srgb_format;
    VkComponentMapping swizzle;
    bool is_linear_fp16;
};

constexpr VkComponentMapping kSwizzleIdentity = {
    VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
    VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};

constexpr VkComponentMapping kSwizzleOpaqueAlpha = {
    VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
    VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_ONE};

constexpr std::array<DrmFormatMapping, 10> kFormatMap = {{
    {DRM_FORMAT_XRGB8888,      VK_FORMAT_B8G8R8A8_UNORM,           VK_FORMAT_B8G8R8A8_SRGB, kSwizzleOpaqueAlpha, false},
    {DRM_FORMAT_ARGB8888,      VK_FORMAT_B8G8R8A8_UNORM,           VK_FORMAT_B8G8R8A8_SRGB, kSwizzleIdentity,    false},
    {DRM_FORMAT_XBGR8888,      VK_FORMAT_R8G8B8A8_UNORM,           VK_FORMAT_R8G8B8A8_SRGB, kSwizzleOpaqueAlpha, false},
    {DRM_FORMAT_ABGR8888,      VK_FORMAT_R8G8B8A8_UNORM,           VK_FORMAT_R8G8B8A8_SRGB, kSwizzleIdentity,    false},
    {DRM_FORMAT_XRGB2101010,   VK_FORMAT_A2R10G10B10_UNORM_PACK32, VK_FORMAT_UNDEFINED,     kSwizzleOpaqueAlpha, false},
    {DRM_FORMAT_ARGB2101010,   VK_FORMAT_A2R10G10B10_UNORM_PACK32, VK_FORMAT_UNDEFINED,     kSwizzleIdentity,    false},
    {DRM_FORMAT_XBGR2101010,   VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_UNDEFINED,     kSwizzleOpaqueAlpha, false},
    {DRM_FORMAT_ABGR2101010,   VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_UNDEFINED,     kSwizzleIdentity,    false},
    {DRM_FORMAT_ABGR16161616F, VK_FORMAT_R16G16B16A16_SFLOAT,      VK_FORMAT_UNDEFINED,     kSwizzleIdentity,    true},
    {DRM_FORMAT_XBGR16161616F, VK_FORMAT_R16G16B16A16_SFLOAT,      VK_FORMAT_UNDEFINED,     kSwizzleOpaqueAlpha, true},
}};

const DrmFormatMapping *find_drm_format(uint32_t fourcc) {
    for (const auto &m : kFormatMap) {
        if (m.drm_fourcc == fourcc) return &m;
    }
    return nullptr;
}

bool is_10bit_unorm_fourcc(uint32_t fourcc) noexcept {
    return fourcc == DRM_FORMAT_XRGB2101010 || fourcc == DRM_FORMAT_ARGB2101010 ||
           fourcc == DRM_FORMAT_XBGR2101010 || fourcc == DRM_FORMAT_ABGR2101010;
}

double eval_crtc_lut_channel(const CrtcColorLut &lut, uint32_t ch, double x) noexcept {
    const uint32_t n = lut.size;
    if (n < 2u || lut.rgba.size() < static_cast<size_t>(n) * 4u) return std::clamp(x, 0.0, 1.0);
    const double f = std::clamp(x, 0.0, 1.0) * static_cast<double>(n - 1u);
    const uint32_t i0 = std::min<uint32_t>(static_cast<uint32_t>(f), n - 2u);
    const double t = f - static_cast<double>(i0);
    const double v0 = static_cast<double>(lut.rgba[static_cast<size_t>(i0) * 4u + ch]) / 65535.0;
    const double v1 = static_cast<double>(lut.rgba[static_cast<size_t>(i0 + 1u) * 4u + ch]) / 65535.0;
    return v0 * (1.0 - t) + v1 * t;
}

struct PushConstants {
    float yCoeffs[4];
    float cbCoeffs[4];
    float crCoeffs[4];
    float cursorRect[4];
    float invCursorSize[2];
    float srcOffset[2];
    float srcStepPx[2];
    float srcBasePx[2];
    float invSrcSize[2];
    uint32_t dstExtent[2];
};

struct SrcBinding {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkImageView srgb_view = VK_NULL_HANDLE;
    bool is_linear_fp16 = false;
};

struct CachedSrcImage {
    uint64_t inode_key = 0;
    uint64_t last_used_frame = 0;
    VkImage image = VK_NULL_HANDLE;
    std::array<VkDeviceMemory, 4> mem{};
    uint32_t num_mems = 0;
    VkImageView view = VK_NULL_HANDLE;
    VkImageView srgb_view = VK_NULL_HANDLE;
    bool is_linear_fp16 = false;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t drm_fourcc = 0;
    uint64_t modifier = DRM_FORMAT_MOD_INVALID;
    bool has_modifier = false;
    uint32_t num_planes = 0;
    std::array<uint32_t, 4> plane_offsets{};
    std::array<uint32_t, 4> plane_strides{};
    std::array<uint64_t, 4> plane_inodes{};
};

struct CachedDstAlias {
    VkImage key_img = VK_NULL_HANDLE;
    VkImage image = VK_NULL_HANDLE;
    std::array<VkDeviceMemory, 2> mem{};
    uint32_t num_mems = 0;
    VkImageView y_view = VK_NULL_HANDLE;
    VkImageView uv_view = VK_NULL_HANDLE;
};

struct CrtcLutTex {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    uint32_t width = 0;
};

struct CrtcColorUboData {
    float ctm0[4];          // xyz = CTM row 0, w = hasDegamma
    float ctm1[4];          // xyz = CTM row 1, w = hasCtm
    float ctm2[4];          // xyz = CTM row 2, w = hasGamma
    float lutScaleBias[4];  // xy = degamma (N-1)/N, 0.5/N; zw = gamma (N-1)/N, 0.5/N
    uint32_t lutData[2048]; // Pre-composed 1024-entry 1D LUT (mono: float bits [0..1023]; RGB: R16G16/B16 [0..2047])
};
static_assert(sizeof(CrtcColorUboData) == 64u + 8192u, "CrtcColorUboData must match std140 UBO layout");

enum class CrtcFastLutKind : uint8_t {
    None = 0,  // CTM active or no 1D fast table -> use exact sampler2D CRTC pipeline
    Mono = 1,  // !has_ctm && R == G == B -> 1024 float entries in lutData[0..1023]
    Rgb  = 2,  // !has_ctm && per-channel RGB -> 1024 packed R16G16/B16 pairs in lutData[0..2047]
};

struct CmdSlot {
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkSemaphore ext_wait_sem = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkDescriptorSet desc_set = VK_NULL_HANDLE;
    VkQueryPool ts_pool = VK_NULL_HANDLE;
    VkBuffer scene_dev_buf = VK_NULL_HANDLE;
    VkDeviceMemory scene_dev_mem = VK_NULL_HANDLE;
    VkBuffer scene_buf = VK_NULL_HANDLE;
    VkDeviceMemory scene_mem = VK_NULL_HANDLE;
    uint32_t *scene_ptr = nullptr;
    std::atomic<bool> in_use{false};
    std::chrono::steady_clock::time_point submit_t0{};
};

// Matches a DRM /dev/dri/card* node to its Vulkan physical device index via VK_EXT_physical_device_drm.
// Skips creating a temporary VkInstance on single-GPU systems so no extra Vulkan layers are loaded.
uint32_t resolve_vulkan_device_index(uint32_t default_idx, bool explicit_dev, std::string_view drm_card_path) {
    if (explicit_dev || drm_card_path.empty()) return default_idx;

    size_t card_count = 0;
    std::error_code ec;
    for (const auto &entry : std::filesystem::directory_iterator("/dev/dri", ec)) {
        std::string name = entry.path().filename().string();
        if (name.starts_with("card") && name.size() > 4 && std::isdigit(static_cast<unsigned char>(name[4]))) {
            ++card_count;
        }
    }
    if (card_count <= 1) return default_idx;

    struct stat st{};
    std::string path_str(drm_card_path);
    if (::stat(path_str.c_str(), &st) != 0) return default_idx;
    const int64_t want_major = static_cast<int64_t>(major(st.st_rdev));
    const int64_t want_minor = static_cast<int64_t>(minor(st.st_rdev));

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    VkInstance tmp_inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &tmp_inst) != VK_SUCCESS || !tmp_inst) {
        return default_idx;
    }

    uint32_t matched_idx = default_idx;
    uint32_t dev_count = 0;
    if (vkEnumeratePhysicalDevices(tmp_inst, &dev_count, nullptr) == VK_SUCCESS && dev_count > 0) {
        std::vector<VkPhysicalDevice> devs(dev_count);
        if (vkEnumeratePhysicalDevices(tmp_inst, &dev_count, devs.data()) == VK_SUCCESS) {
            for (uint32_t i = 0; i < dev_count; ++i) {
                uint32_t ext_cnt = 0;
                vkEnumerateDeviceExtensionProperties(devs[i], nullptr, &ext_cnt, nullptr);
                std::vector<VkExtensionProperties> exts(ext_cnt);
                vkEnumerateDeviceExtensionProperties(devs[i], nullptr, &ext_cnt, exts.data());
                bool has_drm = false;
                for (const auto &e : exts) {
                    if (std::strcmp(e.extensionName, VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME) == 0) {
                        has_drm = true;
                        break;
                    }
                }
                if (!has_drm) continue;

                VkPhysicalDeviceDrmPropertiesEXT drm_props{};
                drm_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT;
                VkPhysicalDeviceProperties2 props2{};
                props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                props2.pNext = &drm_props;
                vkGetPhysicalDeviceProperties2(devs[i], &props2);

                if ((drm_props.hasPrimary && drm_props.primaryMajor == want_major && drm_props.primaryMinor == want_minor) ||
                    (drm_props.hasRender && drm_props.renderMajor == want_major && drm_props.renderMinor == want_minor)) {
                    matched_idx = i;
                    break;
                }
            }
        }
    }
    vkDestroyInstance(tmp_inst, nullptr);
    return matched_idx;
}

GpuEncodeSupport probe_physical_device_encode_support(
    VkPhysicalDevice phys,
    PFN_vkGetPhysicalDeviceProperties pfn_get_props,
    PFN_vkEnumerateDeviceExtensionProperties pfn_enum_exts,
    PFN_vkGetPhysicalDeviceVideoCapabilitiesKHR pfn_get_caps) {
    GpuEncodeSupport out{};
    if (!phys || !pfn_enum_exts) return out;

    if (pfn_get_props) {
        VkPhysicalDeviceProperties props{};
        pfn_get_props(phys, &props);
        out.device_name = props.deviceName;
    }

    uint32_t ext_cnt = 0;
    if (pfn_enum_exts(phys, nullptr, &ext_cnt, nullptr) != VK_SUCCESS) {
        return out;
    }
    std::vector<VkExtensionProperties> exts(ext_cnt);
    pfn_enum_exts(phys, nullptr, &ext_cnt, exts.data());
    out.probed = true;
    out.av1 = {};
    out.hevc = {};
    out.h264 = {};
    for (const auto &e : exts) {
        if (std::strcmp(e.extensionName, VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME) == 0) out.av1.supported = true;
        else if (std::strcmp(e.extensionName, VK_KHR_VIDEO_ENCODE_H265_EXTENSION_NAME) == 0) out.hevc.supported = true;
        else if (std::strcmp(e.extensionName, VK_KHR_VIDEO_ENCODE_H264_EXTENSION_NAME) == 0) out.h264.supported = true;
    }

    if (!pfn_get_caps || !out.has_any_codec()) return out;

    auto probe_codec = [&](Codec codec, CodecEncodeCaps &dst) {
        if (!dst.supported) return;
        auto query_profile = [&](VkVideoComponentBitDepthFlagBitsKHR bd,
                                 VkVideoCapabilitiesKHR &vcaps,
                                 VkVideoEncodeCapabilitiesKHR &enc_c,
                                 bool *out_supports_b = nullptr) -> bool {
            VkVideoProfileInfoKHR prof{};
            prof.sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR;
            prof.chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR;
            prof.lumaBitDepth = bd;
            prof.chromaBitDepth = bd;

            VkVideoEncodeAV1ProfileInfoKHR av1_p{VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PROFILE_INFO_KHR, nullptr, STD_VIDEO_AV1_PROFILE_MAIN};
            VkVideoEncodeH265ProfileInfoKHR h265_p{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_PROFILE_INFO_KHR, nullptr,
                                                   (bd == VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR)
                                                       ? STD_VIDEO_H265_PROFILE_IDC_MAIN_10
                                                       : STD_VIDEO_H265_PROFILE_IDC_MAIN};
            VkVideoEncodeH264ProfileInfoKHR h264_p{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PROFILE_INFO_KHR, nullptr, STD_VIDEO_H264_PROFILE_IDC_HIGH};

            VkVideoEncodeAV1CapabilitiesKHR av1_c{};
            av1_c.sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_CAPABILITIES_KHR;
            VkVideoEncodeH265CapabilitiesKHR h265_c{};
            h265_c.sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_CAPABILITIES_KHR;
            VkVideoEncodeH264CapabilitiesKHR h264_c{};
            h264_c.sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_CAPABILITIES_KHR;

            enc_c = {};
            enc_c.sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_CAPABILITIES_KHR;
            switch (codec) {
                case Codec::Av1:
                    prof.videoCodecOperation = VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR;
                    prof.pNext = &av1_p;
                    enc_c.pNext = &av1_c;
                    break;
                case Codec::Hevc:
                    prof.videoCodecOperation = VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR;
                    prof.pNext = &h265_p;
                    enc_c.pNext = &h265_c;
                    break;
                case Codec::H264:
                    if (bd == VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR) return false;
                    prof.videoCodecOperation = VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR;
                    prof.pNext = &h264_p;
                    enc_c.pNext = &h264_c;
                    break;
            }

            vcaps = {};
            vcaps.sType = VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR;
            vcaps.pNext = &enc_c;
            if (pfn_get_caps(phys, &prof, &vcaps) != VK_SUCCESS) {
                return false;
            }
            if (out_supports_b) {
                switch (codec) {
                    case Codec::Av1:
                        *out_supports_b = (av1_c.maxBidirectionalCompoundReferenceCount > 0 &&
                                           av1_c.maxBidirectionalCompoundGroup1ReferenceCount > 0 &&
                                           av1_c.maxBidirectionalCompoundGroup2ReferenceCount > 0);
                        break;
                    case Codec::Hevc:
                        *out_supports_b = (h265_c.maxBPictureL0ReferenceCount > 0 &&
                                           h265_c.maxL1ReferenceCount > 0);
                        break;
                    case Codec::H264:
                        *out_supports_b = (h264_c.maxBPictureL0ReferenceCount > 0 &&
                                           h264_c.maxL1ReferenceCount > 0);
                        break;
                }
            }
            return true;
        };

        auto apply_caps = [&](const VkVideoCapabilitiesKHR &vc,
                              const VkVideoEncodeCapabilitiesKHR &ec,
                              bool b_ok) {
            if (ec.maxQualityLevels > 0) {
                dst.max_quality_levels = ec.maxQualityLevels;
            }
            dst.max_coded_width = vc.maxCodedExtent.width;
            dst.max_coded_height = vc.maxCodedExtent.height;
            dst.max_hw_bitrate = ec.maxBitrate;
            dst.supports_b_frames = b_ok;
            dst.max_active_refs = vc.maxActiveReferencePictures;
            if (ec.rateControlModes != 0) {
                dst.supports_vbr = (ec.rateControlModes & VK_VIDEO_ENCODE_RATE_CONTROL_MODE_VBR_BIT_KHR) != 0;
                dst.supports_cbr = (ec.rateControlModes & VK_VIDEO_ENCODE_RATE_CONTROL_MODE_CBR_BIT_KHR) != 0;
                dst.supports_cqp = (ec.rateControlModes &
                    (VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR |
                     VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DEFAULT_KHR)) != 0;
            }
        };

        VkVideoCapabilitiesKHR vcaps8{};
        VkVideoEncodeCapabilitiesKHR enc_c8{};
        bool supports_b8 = false;
        const bool supports_8bit =
            query_profile(VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR, vcaps8, enc_c8, &supports_b8);
        if (supports_8bit) {
            apply_caps(vcaps8, enc_c8, supports_b8);
        }

        // Probe actual 10-bit P010 hardware support for this codec
        VkVideoCapabilitiesKHR vcaps10{};
        VkVideoEncodeCapabilitiesKHR enc_c10{};
        bool supports_b10 = false;
        dst.supports_10bit =
            query_profile(VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR, vcaps10, enc_c10, &supports_b10);
        if (!supports_8bit) {
            if (dst.supports_10bit) {
                apply_caps(vcaps10, enc_c10, supports_b10);
            } else {
                dst.supported = false;
            }
        }
    };

    probe_codec(Codec::Av1, out.av1);
    probe_codec(Codec::Hevc, out.hevc);
    probe_codec(Codec::H264, out.h264);
    return out;
}

}  // namespace

GpuEncodeSupport probe_gpu_encode_support(uint32_t device_index,
                                          bool explicit_dev,
                                          std::string_view drm_card_path) {
    GpuEncodeSupport out{};
    const uint32_t target_idx = resolve_vulkan_device_index(device_index, explicit_dev, drm_card_path);

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS || !inst) {
        return out;
    }

    uint32_t dev_count = 0;
    if (vkEnumeratePhysicalDevices(inst, &dev_count, nullptr) == VK_SUCCESS && dev_count > 0) {
        std::vector<VkPhysicalDevice> devs(dev_count);
        if (vkEnumeratePhysicalDevices(inst, &dev_count, devs.data()) == VK_SUCCESS) {
            VkPhysicalDevice phys = devs[std::min<uint32_t>(target_idx, dev_count - 1)];
            auto pfn_get_caps = reinterpret_cast<PFN_vkGetPhysicalDeviceVideoCapabilitiesKHR>(
                vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceVideoCapabilitiesKHR"));
            out = probe_physical_device_encode_support(
                phys, vkGetPhysicalDeviceProperties, vkEnumerateDeviceExtensionProperties, pfn_get_caps);
        }
    }

    vkDestroyInstance(inst, nullptr);
    return out;
}

GpuEncodeSupport probe_gpu_encode_support(AVBufferRef *hw_device_ref) {
    if (!hw_device_ref || !hw_device_ref->data) return {};
    auto *hwdev = reinterpret_cast<AVHWDeviceContext *>(hw_device_ref->data);
    auto *vkctx = reinterpret_cast<AVVulkanDeviceContext *>(hwdev->hwctx);
    if (!vkctx || !vkctx->inst || !vkctx->phys_dev || !vkctx->get_proc_addr) return {};
    auto pfn_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
        vkctx->get_proc_addr(vkctx->inst, "vkGetPhysicalDeviceProperties"));
    auto pfn_enum = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
        vkctx->get_proc_addr(vkctx->inst, "vkEnumerateDeviceExtensionProperties"));
    auto pfn_caps = reinterpret_cast<PFN_vkGetPhysicalDeviceVideoCapabilitiesKHR>(
        vkctx->get_proc_addr(vkctx->inst, "vkGetPhysicalDeviceVideoCapabilitiesKHR"));
    return probe_physical_device_encode_support(vkctx->phys_dev, pfn_props, pfn_enum, pfn_caps);
}

struct VulkanCompute::Impl {
    Config cfg;
    bool convert_gamut = false;
    bool hdr_pq = false;
    bool scene_detect_active = false;
    std::array<float, 9> gamut_matrix = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    std::array<float, 9> scrgb_to_bt2020_matrix = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    AVBufferRef *hw_device_ref = nullptr;
    AVBufferRef *hw_frames_ref = nullptr;
    AVVulkanDeviceContext *vkctx = nullptr;

    VkDevice compute_dev = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props{};
    uint32_t compute_qf_idx = 0;
    VkQueue compute_queue = VK_NULL_HANDLE;

    PFN_vkGetDeviceProcAddr pfn_get_dev_proc = nullptr;
    PFN_vkCreateDevice pfn_create_device = nullptr;
    PFN_vkDestroyDevice pfn_destroy_device = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties pfn_enum_dev_exts = nullptr;
    PFN_vkGetPhysicalDeviceFormatProperties2 pfn_get_fmt_props2 = nullptr;
    PFN_vkGetPhysicalDeviceImageFormatProperties2 pfn_get_img_fmt_props2 = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties pfn_get_mem_props = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 pfn_get_phys_props2 = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 pfn_get_phys_feats2 = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties pfn_get_qf_props = nullptr;
    PFN_vkGetMemoryFdKHR pfn_ff_get_mem_fd = nullptr;
    PFN_vkGetSemaphoreCounterValue pfn_ff_get_sem_val = nullptr;
    PFN_vkWaitSemaphores pfn_ff_wait_sems = nullptr;

    PFN_vkCreateImage pfn_create_image = nullptr;
    PFN_vkDestroyImage pfn_destroy_image = nullptr;
    PFN_vkGetImageMemoryRequirements2 pfn_get_img_mem_req2 = nullptr;
    PFN_vkBindImageMemory2 pfn_bind_image_mem2 = nullptr;
    PFN_vkAllocateMemory pfn_alloc_mem = nullptr;
    PFN_vkFreeMemory pfn_free_mem = nullptr;
    PFN_vkGetMemoryFdPropertiesKHR pfn_get_mem_fd_props = nullptr;
    PFN_vkGetMemoryFdKHR pfn_get_mem_fd = nullptr;
    PFN_vkCreateImageView pfn_create_img_view = nullptr;
    PFN_vkDestroyImageView pfn_destroy_img_view = nullptr;
    PFN_vkCreateSampler pfn_create_sampler = nullptr;
    PFN_vkDestroySampler pfn_destroy_sampler = nullptr;
    PFN_vkCreateShaderModule pfn_create_shader = nullptr;
    PFN_vkDestroyShaderModule pfn_destroy_shader = nullptr;
    PFN_vkCreateDescriptorSetLayout pfn_create_dsl = nullptr;
    PFN_vkDestroyDescriptorSetLayout pfn_destroy_dsl = nullptr;
    PFN_vkCreatePipelineLayout pfn_create_pl = nullptr;
    PFN_vkDestroyPipelineLayout pfn_destroy_pl = nullptr;
    PFN_vkCreateComputePipelines pfn_create_comp_pipe = nullptr;
    PFN_vkDestroyPipeline pfn_destroy_pipe = nullptr;
    PFN_vkCreatePipelineCache pfn_create_pipe_cache = nullptr;
    PFN_vkDestroyPipelineCache pfn_destroy_pipe_cache = nullptr;
    PFN_vkCreateDescriptorPool pfn_create_dp = nullptr;
    PFN_vkDestroyDescriptorPool pfn_destroy_dp = nullptr;
    PFN_vkAllocateDescriptorSets pfn_alloc_ds = nullptr;
    PFN_vkUpdateDescriptorSets pfn_update_ds = nullptr;
    PFN_vkCreateCommandPool pfn_create_cp = nullptr;
    PFN_vkDestroyCommandPool pfn_destroy_cp = nullptr;
    PFN_vkAllocateCommandBuffers pfn_alloc_cb = nullptr;
    PFN_vkBeginCommandBuffer pfn_begin_cb = nullptr;
    PFN_vkEndCommandBuffer pfn_end_cb = nullptr;
    PFN_vkResetCommandPool pfn_reset_cp = nullptr;
    PFN_vkCmdPipelineBarrier2 pfn_cmd_barrier2 = nullptr;
    PFN_vkCmdBindPipeline pfn_cmd_bind_pipe = nullptr;
    PFN_vkCmdBindDescriptorSets pfn_cmd_bind_ds = nullptr;
    PFN_vkCmdPushDescriptorSetKHR pfn_cmd_push_desc = nullptr;
    PFN_vkCmdPushConstants pfn_cmd_push = nullptr;
    PFN_vkCmdDispatch pfn_cmd_dispatch = nullptr;
    PFN_vkCmdCopyBufferToImage pfn_cmd_copy_buf_to_img = nullptr;
    PFN_vkCmdCopyBuffer pfn_cmd_copy_buf = nullptr;
    PFN_vkCmdFillBuffer pfn_cmd_fill_buf = nullptr;
    PFN_vkCreateFence pfn_create_fence = nullptr;
    PFN_vkDestroyFence pfn_destroy_fence = nullptr;
    PFN_vkWaitForFences pfn_wait_fences = nullptr;
    PFN_vkResetFences pfn_reset_fences = nullptr;
    PFN_vkCreateSemaphore pfn_create_sem = nullptr;
    PFN_vkDestroySemaphore pfn_destroy_sem = nullptr;
    PFN_vkImportSemaphoreFdKHR pfn_import_sem_fd = nullptr;
    PFN_vkQueueSubmit2 pfn_queue_submit2 = nullptr;
    PFN_vkDeviceWaitIdle pfn_device_wait_idle = nullptr;
    PFN_vkGetDeviceQueue pfn_get_dev_queue = nullptr;
    PFN_vkCreateBuffer pfn_create_buf = nullptr;
    PFN_vkDestroyBuffer pfn_destroy_buf = nullptr;
    PFN_vkGetBufferMemoryRequirements pfn_get_buf_mem_req = nullptr;
    PFN_vkBindBufferMemory pfn_bind_buf_mem = nullptr;
    PFN_vkMapMemory pfn_map_mem = nullptr;
    PFN_vkUnmapMemory pfn_unmap_mem = nullptr;
    PFN_vkGetImageDrmFormatModifierPropertiesEXT pfn_get_img_drm_mod = nullptr;
    PFN_vkCreateQueryPool pfn_create_query_pool = nullptr;
    PFN_vkDestroyQueryPool pfn_destroy_query_pool = nullptr;
    PFN_vkCmdResetQueryPool pfn_cmd_reset_query_pool = nullptr;
    PFN_vkCmdWriteTimestamp2 pfn_cmd_write_ts2 = nullptr;
    PFN_vkGetQueryPoolResults pfn_get_query_results = nullptr;

    bool compute_has_video_enc_ext = false;
    bool compute_has_video_maint1 = false;
    bool use_push_descriptors = false;
    bool use_gpu_timestamps = false;
    double timestamp_period_ns = 0.0;
    uint64_t timestamp_mask = UINT64_MAX;

    VkSampler linear_sampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkShaderModule shader_mod = VK_NULL_HANDLE;
    VkPipelineCache pipe_cache = VK_NULL_HANDLE;
    // Specialized pipelines: [exact1To1 ? 1 : 0][hasCursor ? 1 : 0][srcMode]:
    //   0 = SDR, 1 = Linear/scRGB, 2 = PQ passthrough,
    //   3 = CRTC full texture fallback, 4 = CRTC LDS mono direct,
    //   5 = CRTC LDS RGB direct, 6 = CRTC LDS mono lerp
    static constexpr uint32_t kNumSrcModes = 7u;
    VkPipeline pipes[2][2][kNumSrcModes]{};

    // 1x1 transparent dummy cursor image so binding 1 is always valid
    CachedSrcImage dummy_cursor{};

    // Dynamic DRM CRTC DEGAMMA_LUT / CTM / GAMMA_LUT GPU resources (bindings 5, 6, 7)
    CrtcLutTex crtc_degamma_tex{};
    CrtcLutTex crtc_gamma_tex{};
    VkBuffer crtc_ubo_buf = VK_NULL_HANDLE;
    VkDeviceMemory crtc_ubo_mem = VK_NULL_HANDLE;
    CrtcColorUboData *crtc_ubo_ptr = nullptr;
    uint64_t uploaded_crtc_gen = 0;
    CrtcFastLutKind crtc_fast_lut_kind = CrtcFastLutKind::None;

    static constexpr size_t kMaxCachedSurfaces = 12;
    static constexpr uint64_t kStaleSurfaceFrames = 180;
    std::deque<CmdSlot> slots;
    size_t slot_cursor = 0;
    uint64_t frame_seq = 0;

    // Flat L1-cache-resident MRU tables (no mutex or hash overhead on single capture thread)
    std::vector<CachedSrcImage> src_cache;
    std::vector<CachedDstAlias> dst_alias_cache;
    std::array<AVFrame *, 8> probe_shells{};

    uint32_t out_width = 0;
    uint32_t out_height = 0;
    PushConstants base_pc{};
    std::atomic<uint64_t> stat_frames_processed{0};
    std::atomic<uint64_t> stat_total_compute_ns{0};

    template <typename T>
    T load_inst(const char *name) const {
        return reinterpret_cast<T>(vkctx->get_proc_addr(vkctx->inst, name));
    }

    template <typename T>
    T load_dev(const char *name) const {
        return reinterpret_cast<T>(pfn_get_dev_proc(compute_dev, name));
    }

    int find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags req_flags) const {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) &&
                (mem_props.memoryTypes[i].propertyFlags & req_flags) == req_flags) {
                return static_cast<int>(i);
            }
        }
        return -1;
    }

    void destroy_src_image(CachedSrcImage &s) {
        if (s.srgb_view) pfn_destroy_img_view(compute_dev, s.srgb_view, nullptr);
        if (s.view) pfn_destroy_img_view(compute_dev, s.view, nullptr);
        if (s.image) pfn_destroy_image(compute_dev, s.image, nullptr);
        for (uint32_t i = 0; i < s.num_mems; ++i) {
            if (s.mem[i]) pfn_free_mem(compute_dev, s.mem[i], nullptr);
        }
        s = {};
    }

    void destroy_dst_alias(CachedDstAlias &d) {
        if (d.y_view) pfn_destroy_img_view(compute_dev, d.y_view, nullptr);
        if (d.uv_view) pfn_destroy_img_view(compute_dev, d.uv_view, nullptr);
        if (d.image) pfn_destroy_image(compute_dev, d.image, nullptr);
        for (uint32_t i = 0; i < d.num_mems; ++i) {
            if (d.mem[i]) pfn_free_mem(compute_dev, d.mem[i], nullptr);
        }
        d = {};
    }

    void clear_caches() {
        if (pfn_device_wait_idle && compute_dev) {
            pfn_device_wait_idle(compute_dev);
        }
        for (auto &img : src_cache) destroy_src_image(img);
        src_cache.clear();
        for (auto &da : dst_alias_cache) destroy_dst_alias(da);
        dst_alias_cache.clear();
    }

    void destroy_lut_tex(CrtcLutTex &t) {
        if (t.view) pfn_destroy_img_view(compute_dev, t.view, nullptr);
        if (t.image) pfn_destroy_image(compute_dev, t.image, nullptr);
        if (t.mem) pfn_free_mem(compute_dev, t.mem, nullptr);
        t = {};
    }

    std::expected<void, std::string> upload_lut_tex(CmdSlot &sl, CrtcLutTex &tex,
                                                    const uint16_t *rgba, uint32_t width) {
        if (width < 2u || !rgba) return {};
        if (tex.width != width || tex.image == VK_NULL_HANDLE) {
            destroy_lut_tex(tex);
            VkImageCreateInfo ici{};
            ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.imageType = VK_IMAGE_TYPE_2D;
            ici.format = VK_FORMAT_R16G16B16A16_UNORM;
            ici.extent = {width, 1, 1};
            ici.mipLevels = 1;
            ici.arrayLayers = 1;
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            if (pfn_create_image(compute_dev, &ici, nullptr, &tex.image) != VK_SUCCESS) {
                return std::unexpected("Failed to create CRTC LUT texture");
            }
            VkImageMemoryRequirementsInfo2 rinfo{VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2, nullptr, tex.image};
            VkMemoryRequirements2 mreq{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, nullptr, {}};
            pfn_get_img_mem_req2(compute_dev, &rinfo, &mreq);
            int midx = find_memory_type(mreq.memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (midx < 0) midx = find_memory_type(mreq.memoryRequirements.memoryTypeBits, 0);
            if (midx < 0) {
                destroy_lut_tex(tex);
                return std::unexpected("No compatible memory type for CRTC LUT texture");
            }
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mreq.memoryRequirements.size, static_cast<uint32_t>(midx)};
            if (pfn_alloc_mem(compute_dev, &mai, nullptr, &tex.mem) != VK_SUCCESS) {
                destroy_lut_tex(tex);
                return std::unexpected("Failed to allocate CRTC LUT memory");
            }
            VkBindImageMemoryInfo bimi{VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO, nullptr, tex.image, tex.mem, 0};
            if (pfn_bind_image_mem2(compute_dev, 1, &bimi) != VK_SUCCESS) {
                destroy_lut_tex(tex);
                return std::unexpected("Failed to bind CRTC LUT memory");
            }
            VkImageViewCreateInfo ivci{};
            ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            ivci.image = tex.image;
            ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ivci.format = VK_FORMAT_R16G16B16A16_UNORM;
            ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            if (pfn_create_img_view(compute_dev, &ivci, nullptr, &tex.view) != VK_SUCCESS) {
                destroy_lut_tex(tex);
                return std::unexpected("Failed to create CRTC LUT image view");
            }
            tex.width = width;
        }

        const VkDeviceSize bytes = static_cast<VkDeviceSize>(width) * 4u * sizeof(uint16_t);
        VkBuffer st_buf = VK_NULL_HANDLE;
        VkDeviceMemory st_mem = VK_NULL_HANDLE;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bytes,
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        if (pfn_create_buf(compute_dev, &bci, nullptr, &st_buf) != VK_SUCCESS) {
            return std::unexpected("Failed to create CRTC LUT staging buffer");
        }
        VkMemoryRequirements sreq{};
        pfn_get_buf_mem_req(compute_dev, st_buf, &sreq);
        int smidx = find_memory_type(sreq.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (smidx < 0) {
            pfn_destroy_buf(compute_dev, st_buf, nullptr);
            return std::unexpected("No host-coherent memory type for CRTC LUT staging buffer");
        }
        VkMemoryAllocateInfo smai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, sreq.size, static_cast<uint32_t>(smidx)};
        void *mapped = nullptr;
        if (pfn_alloc_mem(compute_dev, &smai, nullptr, &st_mem) != VK_SUCCESS ||
            pfn_bind_buf_mem(compute_dev, st_buf, st_mem, 0) != VK_SUCCESS ||
            pfn_map_mem(compute_dev, st_mem, 0, bytes, 0, &mapped) != VK_SUCCESS) {
            if (st_buf) pfn_destroy_buf(compute_dev, st_buf, nullptr);
            if (st_mem) pfn_free_mem(compute_dev, st_mem, nullptr);
            return std::unexpected("Failed to map CRTC LUT staging buffer");
        }
        std::memcpy(mapped, rgba, static_cast<size_t>(bytes));
        pfn_unmap_mem(compute_dev, st_mem);

        pfn_reset_cp(compute_dev, sl.pool, 0);
        pfn_reset_fences(compute_dev, 1, &sl.fence);
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                      VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        pfn_begin_cb(sl.cmd, &cbbi);

        VkImageMemoryBarrier2 b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, nullptr,
                                 VK_PIPELINE_STAGE_2_NONE, 0,
                                 VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                 tex.image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        VkDependencyInfo d1{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 0, nullptr, 1, &b1};
        pfn_cmd_barrier2(sl.cmd, &d1);

        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {width, 1, 1};
        pfn_cmd_copy_buf_to_img(sl.cmd, st_buf, tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);

        VkImageMemoryBarrier2 b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, nullptr,
                                 VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                 tex.image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        VkDependencyInfo d2{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 0, nullptr, 1, &b2};
        pfn_cmd_barrier2(sl.cmd, &d2);
        pfn_end_cb(sl.cmd);

        VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, sl.cmd, 0};
        VkSubmitInfo2 si2{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1, &cbsi, 0, nullptr};
        VkResult sub_r = pfn_queue_submit2(compute_queue, 1, &si2, sl.fence);
        if (sub_r == VK_SUCCESS) {
            sub_r = pfn_wait_fences(compute_dev, 1, &sl.fence, VK_TRUE, UINT64_MAX);
        }

        pfn_destroy_buf(compute_dev, st_buf, nullptr);
        pfn_free_mem(compute_dev, st_mem, nullptr);
        if (sub_r != VK_SUCCESS) {
            return std::unexpected("Failed to submit/wait CRTC LUT upload");
        }
        return {};
    }

    std::expected<void, std::string> init_crtc_color_resources() {
        constexpr std::array<uint16_t, 8> kIdentLut = {
            0x0000u, 0x0000u, 0x0000u, 0xFFFFu,
            0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu,
        };
        if (auto r = upload_lut_tex(slots[0], crtc_degamma_tex, kIdentLut.data(), 2u); !r) return r;
        if (auto r = upload_lut_tex(slots[0], crtc_gamma_tex, kIdentLut.data(), 2u); !r) return r;

        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sizeof(CrtcColorUboData),
                               VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        if (pfn_create_buf(compute_dev, &bci, nullptr, &crtc_ubo_buf) != VK_SUCCESS) {
            return std::unexpected("Failed to create CRTC color UBO");
        }
        VkMemoryRequirements mreq{};
        pfn_get_buf_mem_req(compute_dev, crtc_ubo_buf, &mreq);
        int midx = find_memory_type(mreq.memoryTypeBits,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (midx < 0) {
            return std::unexpected("No host-coherent memory type for CRTC color UBO");
        }
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mreq.size, static_cast<uint32_t>(midx)};
        if (pfn_alloc_mem(compute_dev, &mai, nullptr, &crtc_ubo_mem) != VK_SUCCESS ||
            pfn_bind_buf_mem(compute_dev, crtc_ubo_buf, crtc_ubo_mem, 0) != VK_SUCCESS) {
            return std::unexpected("Failed to allocate/bind CRTC color UBO");
        }
        void *mapped = nullptr;
        if (pfn_map_mem(compute_dev, crtc_ubo_mem, 0, sizeof(CrtcColorUboData), 0, &mapped) != VK_SUCCESS) {
            return std::unexpected("Failed to map CRTC color UBO");
        }
        crtc_ubo_ptr = static_cast<CrtcColorUboData *>(mapped);
        std::memset(crtc_ubo_ptr, 0, sizeof(CrtcColorUboData));
        crtc_ubo_ptr->ctm0[0] = 1.0f;
        crtc_ubo_ptr->ctm1[1] = 1.0f;
        crtc_ubo_ptr->ctm2[2] = 1.0f;
        crtc_ubo_ptr->lutScaleBias[0] = 0.5f; crtc_ubo_ptr->lutScaleBias[1] = 0.25f;
        crtc_ubo_ptr->lutScaleBias[2] = 0.5f; crtc_ubo_ptr->lutScaleBias[3] = 0.25f;
        return {};
    }

    std::expected<void, std::string> sync_crtc_color(CmdSlot &sl, const CrtcColorState &st) {
        if (st.generation == uploaded_crtc_gen) return {};
        // Ensure no older async slot is still sampling the previous LUT image before replacing it
        pfn_device_wait_idle(compute_dev);
        if (st.has_degamma && st.degamma_lut.active()) {
            if (auto r = upload_lut_tex(sl, crtc_degamma_tex, st.degamma_lut.rgba.data(), st.degamma_lut.size); !r) {
                return r;
            }
        }
        if (st.has_gamma && st.gamma_lut.active()) {
            if (auto r = upload_lut_tex(sl, crtc_gamma_tex, st.gamma_lut.rgba.data(), st.gamma_lut.size); !r) {
                return r;
            }
        }
        crtc_fast_lut_kind = CrtcFastLutKind::None;
        if (crtc_ubo_ptr) {
            const float dn = static_cast<float>(std::max<uint32_t>(2u, crtc_degamma_tex.width));
            const float gn = static_cast<float>(std::max<uint32_t>(2u, crtc_gamma_tex.width));
            crtc_ubo_ptr->ctm0[0] = st.ctm[0]; crtc_ubo_ptr->ctm0[1] = st.ctm[1]; crtc_ubo_ptr->ctm0[2] = st.ctm[2];
            crtc_ubo_ptr->ctm0[3] = st.has_degamma ? 1.0f : 0.0f;
            crtc_ubo_ptr->ctm1[0] = st.ctm[3]; crtc_ubo_ptr->ctm1[1] = st.ctm[4]; crtc_ubo_ptr->ctm1[2] = st.ctm[5];
            crtc_ubo_ptr->ctm1[3] = st.has_ctm ? 1.0f : 0.0f;
            crtc_ubo_ptr->ctm2[0] = st.ctm[6]; crtc_ubo_ptr->ctm2[1] = st.ctm[7]; crtc_ubo_ptr->ctm2[2] = st.ctm[8];
            crtc_ubo_ptr->ctm2[3] = st.has_gamma ? 1.0f : 0.0f;
            crtc_ubo_ptr->lutScaleBias[0] = (dn - 1.0f) / dn;
            crtc_ubo_ptr->lutScaleBias[1] = 0.5f / dn;
            crtc_ubo_ptr->lutScaleBias[2] = (gn - 1.0f) / gn;
            crtc_ubo_ptr->lutScaleBias[3] = 0.5f / gn;

            // When 3x3 CTM is inactive, DEGAMMA_LUT -> GAMMA_LUT is a pure 1D per-channel curve.
            // Pre-compose it at all 1024 10-bit code points into the 8 KB UBO so the shader can
            // load it into workgroup LDS with zero TMU sampler ops (bit-exact for 10-bit 1:1).
            if (!st.has_ctm && (st.has_degamma || st.has_gamma)) {
                std::array<float, 1024> r_vals{}, g_vals{}, b_vals{};
                bool is_mono = true;
                for (uint32_t k = 0; k < 1024u; ++k) {
                    const double x = static_cast<double>(k) / 1023.0;
                    double r = x, g = x, b = x;
                    if (st.has_degamma && st.degamma_lut.active()) {
                        r = eval_crtc_lut_channel(st.degamma_lut, 0u, r);
                        g = eval_crtc_lut_channel(st.degamma_lut, 1u, g);
                        b = eval_crtc_lut_channel(st.degamma_lut, 2u, b);
                    }
                    if (st.has_gamma && st.gamma_lut.active()) {
                        r = eval_crtc_lut_channel(st.gamma_lut, 0u, r);
                        g = eval_crtc_lut_channel(st.gamma_lut, 1u, g);
                        b = eval_crtc_lut_channel(st.gamma_lut, 2u, b);
                    }
                    r_vals[k] = static_cast<float>(std::clamp(r, 0.0, 1.0));
                    g_vals[k] = static_cast<float>(std::clamp(g, 0.0, 1.0));
                    b_vals[k] = static_cast<float>(std::clamp(b, 0.0, 1.0));
                    if (std::abs(r_vals[k] - g_vals[k]) > 1e-6f || std::abs(r_vals[k] - b_vals[k]) > 1e-6f) {
                        is_mono = false;
                    }
                }
                if (is_mono) {
                    for (uint32_t k = 0; k < 1024u; ++k) {
                        crtc_ubo_ptr->lutData[k] = std::bit_cast<uint32_t>(r_vals[k]);
                    }
                    crtc_fast_lut_kind = CrtcFastLutKind::Mono;
                } else {
                    for (uint32_t k = 0; k < 1024u; ++k) {
                        const uint32_t r16 = static_cast<uint32_t>(std::clamp<long long>(std::llround(r_vals[k] * 65535.0), 0, 65535));
                        const uint32_t g16 = static_cast<uint32_t>(std::clamp<long long>(std::llround(g_vals[k] * 65535.0), 0, 65535));
                        const uint32_t b16 = static_cast<uint32_t>(std::clamp<long long>(std::llround(b_vals[k] * 65535.0), 0, 65535));
                        crtc_ubo_ptr->lutData[k * 2u + 0u] = r16 | (g16 << 16u);
                        crtc_ubo_ptr->lutData[k * 2u + 1u] = b16;
                    }
                    crtc_fast_lut_kind = CrtcFastLutKind::Rgb;
                }
            }
        }
        uploaded_crtc_gen = st.generation;
        return {};
    }

    ~Impl() {
        for (auto *&f : probe_shells) {
            if (f) av_frame_free(&f);
        }
        if (!compute_dev) {
            av_buffer_unref(&hw_frames_ref);
            av_buffer_unref(&hw_device_ref);
            return;
        }
        clear_caches();
        destroy_src_image(dummy_cursor);
        destroy_lut_tex(crtc_degamma_tex);
        destroy_lut_tex(crtc_gamma_tex);
        if (crtc_ubo_ptr && crtc_ubo_mem) {
            pfn_unmap_mem(compute_dev, crtc_ubo_mem);
            crtc_ubo_ptr = nullptr;
        }
        if (crtc_ubo_buf) pfn_destroy_buf(compute_dev, crtc_ubo_buf, nullptr);
        if (crtc_ubo_mem) pfn_free_mem(compute_dev, crtc_ubo_mem, nullptr);

        for (auto &sl : slots) {
            if (sl.scene_ptr && sl.scene_mem) {
                pfn_unmap_mem(compute_dev, sl.scene_mem);
                sl.scene_ptr = nullptr;
            }
            if (sl.scene_dev_buf) pfn_destroy_buf(compute_dev, sl.scene_dev_buf, nullptr);
            if (sl.scene_dev_mem) pfn_free_mem(compute_dev, sl.scene_dev_mem, nullptr);
            if (sl.scene_buf) pfn_destroy_buf(compute_dev, sl.scene_buf, nullptr);
            if (sl.scene_mem) pfn_free_mem(compute_dev, sl.scene_mem, nullptr);
            if (sl.ts_pool && pfn_destroy_query_pool) pfn_destroy_query_pool(compute_dev, sl.ts_pool, nullptr);
            if (sl.ext_wait_sem) pfn_destroy_sem(compute_dev, sl.ext_wait_sem, nullptr);
            if (sl.fence) pfn_destroy_fence(compute_dev, sl.fence, nullptr);
            if (sl.desc_pool) pfn_destroy_dp(compute_dev, sl.desc_pool, nullptr);
            if (sl.pool) pfn_destroy_cp(compute_dev, sl.pool, nullptr);
        }
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                for (uint32_t k = 0; k < kNumSrcModes; ++k) {
                    if (pipes[i][j][k]) pfn_destroy_pipe(compute_dev, pipes[i][j][k], nullptr);
                }
            }
        }
        if (pipe_cache) pfn_destroy_pipe_cache(compute_dev, pipe_cache, nullptr);
        if (shader_mod) pfn_destroy_shader(compute_dev, shader_mod, nullptr);
        if (pipe_layout) pfn_destroy_pl(compute_dev, pipe_layout, nullptr);
        if (dsl) pfn_destroy_dsl(compute_dev, dsl, nullptr);
        if (linear_sampler) pfn_destroy_sampler(compute_dev, linear_sampler, nullptr);

        pfn_destroy_device(compute_dev, nullptr);
        compute_dev = VK_NULL_HANDLE;

        av_buffer_unref(&hw_frames_ref);
        av_buffer_unref(&hw_device_ref);
    }

    std::expected<void, std::string> init_dummy_cursor() {
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_B8G8R8A8_UNORM;
        ici.extent = {1, 1, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (pfn_create_image(compute_dev, &ici, nullptr, &dummy_cursor.image) != VK_SUCCESS) {
            return std::unexpected("Failed to create dummy cursor image");
        }
        VkImageMemoryRequirementsInfo2 rinfo{VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2, nullptr, dummy_cursor.image};
        VkMemoryRequirements2 mreq{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, nullptr, {}};
        pfn_get_img_mem_req2(compute_dev, &rinfo, &mreq);
        int midx = find_memory_type(mreq.memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (midx < 0) midx = find_memory_type(mreq.memoryRequirements.memoryTypeBits, 0);
        if (midx < 0) {
            return std::unexpected("No compatible memory type for dummy cursor image");
        }
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mreq.memoryRequirements.size, static_cast<uint32_t>(midx)};
        if (pfn_alloc_mem(compute_dev, &mai, nullptr, &dummy_cursor.mem[0]) != VK_SUCCESS) {
            return std::unexpected("Failed to allocate dummy cursor memory");
        }
        dummy_cursor.num_mems = 1;
        VkBindImageMemoryInfo bimi{VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO, nullptr, dummy_cursor.image, dummy_cursor.mem[0], 0};
        if (pfn_bind_image_mem2(compute_dev, 1, &bimi) != VK_SUCCESS) {
            return std::unexpected("Failed to bind dummy cursor memory");
        }
        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = dummy_cursor.image;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = VK_FORMAT_B8G8R8A8_UNORM;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (pfn_create_img_view(compute_dev, &ivci, nullptr, &dummy_cursor.view) != VK_SUCCESS) {
            return std::unexpected("Failed to create dummy cursor view");
        }

        // Transition dummy cursor to GENERAL once
        CmdSlot &sl = slots[0];
        pfn_reset_cp(compute_dev, sl.pool, 0);
        pfn_reset_fences(compute_dev, 1, &sl.fence);
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        pfn_begin_cb(sl.cmd, &cbbi);
        VkImageMemoryBarrier2 b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.image = dummy_cursor.image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 0, nullptr, 1, &b};
        pfn_cmd_barrier2(sl.cmd, &dep);
        pfn_end_cb(sl.cmd);
        VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, sl.cmd, 0};
        VkSubmitInfo2 si2{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1, &cbsi, 0, nullptr};
        if (pfn_queue_submit2(compute_queue, 1, &si2, sl.fence) != VK_SUCCESS ||
            pfn_wait_fences(compute_dev, 1, &sl.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
            return std::unexpected("Failed to transition dummy cursor image");
        }
        return {};
    }

    std::expected<void, std::string> init_vulkan_objects() {
        pfn_get_dev_proc = load_inst<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");
        pfn_create_device = load_inst<PFN_vkCreateDevice>("vkCreateDevice");
        pfn_enum_dev_exts = load_inst<PFN_vkEnumerateDeviceExtensionProperties>("vkEnumerateDeviceExtensionProperties");
        pfn_get_fmt_props2 = load_inst<PFN_vkGetPhysicalDeviceFormatProperties2>("vkGetPhysicalDeviceFormatProperties2");
        pfn_get_img_fmt_props2 = load_inst<PFN_vkGetPhysicalDeviceImageFormatProperties2>("vkGetPhysicalDeviceImageFormatProperties2");
        pfn_get_mem_props = load_inst<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties");
        pfn_get_phys_props2 = load_inst<PFN_vkGetPhysicalDeviceProperties2>("vkGetPhysicalDeviceProperties2");
        pfn_get_phys_feats2 = load_inst<PFN_vkGetPhysicalDeviceFeatures2>("vkGetPhysicalDeviceFeatures2");
        pfn_get_qf_props = load_inst<PFN_vkGetPhysicalDeviceQueueFamilyProperties>("vkGetPhysicalDeviceQueueFamilyProperties");

        if (pfn_get_phys_props2) {
            VkPhysicalDeviceSubgroupProperties sg_props{};
            sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
            VkPhysicalDeviceProperties2 p2{};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &sg_props;
            pfn_get_phys_props2(vkctx->phys_dev, &p2);
            timestamp_period_ns = static_cast<double>(p2.properties.limits.timestampPeriod);
            if ((sg_props.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) == 0) {
                return std::unexpected("GPU does not support Vulkan subgroupShuffleUp (VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT)");
            }
            scene_detect_active = cfg.scene_cut;
        }

        pfn_ff_get_mem_fd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(pfn_get_dev_proc(vkctx->act_dev, "vkGetMemoryFdKHR"));
        if (!pfn_ff_get_mem_fd) {
            return std::unexpected("FFmpeg Vulkan device does not expose vkGetMemoryFdKHR");
        }
        pfn_ff_get_sem_val = reinterpret_cast<PFN_vkGetSemaphoreCounterValue>(pfn_get_dev_proc(vkctx->act_dev, "vkGetSemaphoreCounterValue"));
        pfn_ff_wait_sems = reinterpret_cast<PFN_vkWaitSemaphores>(pfn_get_dev_proc(vkctx->act_dev, "vkWaitSemaphores"));

        pfn_get_mem_props(vkctx->phys_dev, &mem_props);

        bool found_compute = false;
        for (int i = 0; i < vkctx->nb_qf; ++i) {
            const auto &q = vkctx->qf[i];
            if ((q.flags & VK_QUEUE_COMPUTE_BIT) && !(q.flags & VK_QUEUE_GRAPHICS_BIT)) {
                compute_qf_idx = static_cast<uint32_t>(q.idx);
                found_compute = true;
                break;
            }
        }
        if (!found_compute) {
            for (int i = 0; i < vkctx->nb_qf; ++i) {
                if (vkctx->qf[i].flags & VK_QUEUE_COMPUTE_BIT) {
                    compute_qf_idx = static_cast<uint32_t>(vkctx->qf[i].idx);
                    found_compute = true;
                    break;
                }
            }
        }
        if (!found_compute) {
            return std::unexpected("No Vulkan compute queue family exposed by AVVulkanDeviceContext");
        }

        uint32_t ext_cnt = 0;
        pfn_enum_dev_exts(vkctx->phys_dev, nullptr, &ext_cnt, nullptr);
        std::vector<VkExtensionProperties> avail_exts(ext_cnt);
        pfn_enum_dev_exts(vkctx->phys_dev, nullptr, &ext_cnt, avail_exts.data());
        auto has_ext = [&](const char *name) {
            for (const auto &e : avail_exts) {
                if (std::strcmp(e.extensionName, name) == 0) return true;
            }
            return false;
        };

        std::vector<const char *> req_exts = {
            VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
            VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
            VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME,
            VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
        };
        VkPhysicalDeviceVideoMaintenance1FeaturesKHR vm1_feat{};
        vm1_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_MAINTENANCE_1_FEATURES_KHR;
        if (has_ext(VK_KHR_VIDEO_QUEUE_EXTENSION_NAME) &&
            has_ext(VK_KHR_VIDEO_ENCODE_QUEUE_EXTENSION_NAME)) {
            req_exts.push_back(VK_KHR_VIDEO_QUEUE_EXTENSION_NAME);
            req_exts.push_back(VK_KHR_VIDEO_ENCODE_QUEUE_EXTENSION_NAME);
            compute_has_video_enc_ext = true;
            if (has_ext(VK_KHR_VIDEO_MAINTENANCE_1_EXTENSION_NAME) && pfn_get_phys_feats2) {
                VkPhysicalDeviceVideoMaintenance1FeaturesKHR vm1_query{};
                vm1_query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_MAINTENANCE_1_FEATURES_KHR;
                VkPhysicalDeviceFeatures2 feats2{};
                feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                feats2.pNext = &vm1_query;
                pfn_get_phys_feats2(vkctx->phys_dev, &feats2);
                if (vm1_query.videoMaintenance1 == VK_TRUE) {
                    req_exts.push_back(VK_KHR_VIDEO_MAINTENANCE_1_EXTENSION_NAME);
                    vm1_feat.videoMaintenance1 = VK_TRUE;
                    compute_has_video_maint1 = true;
                }
            }
        }
        if (has_ext(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)) {
            req_exts.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
            use_push_descriptors = true;
        }
        const bool has_global_prio = has_ext(VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME);
        if (has_global_prio) {
            req_exts.push_back(VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME);
        }

        float q_prio = 0.0f;
        VkDeviceQueueGlobalPriorityCreateInfoKHR gprio{};
        gprio.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR;
        gprio.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR;

        VkDeviceQueueCreateInfo dqci{};
        dqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        dqci.pNext = has_global_prio ? &gprio : nullptr;
        dqci.queueFamilyIndex = compute_qf_idx;
        dqci.queueCount = 1;
        dqci.pQueuePriorities = &q_prio;

        VkPhysicalDeviceVulkan13Features f13{};
        f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        f13.pNext = compute_has_video_maint1 ? &vm1_feat : nullptr;
        f13.synchronization2 = VK_TRUE;

        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        f12.pNext = &f13;
        f12.timelineSemaphore = VK_TRUE;

        VkPhysicalDeviceSamplerYcbcrConversionFeatures ycbcr_feat{};
        ycbcr_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES;
        ycbcr_feat.pNext = &f12;
        ycbcr_feat.samplerYcbcrConversion = VK_TRUE;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &ycbcr_feat;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &dqci;
        dci.enabledExtensionCount = static_cast<uint32_t>(req_exts.size());
        dci.ppEnabledExtensionNames = req_exts.data();

        if (pfn_create_device(vkctx->phys_dev, &dci, nullptr, &compute_dev) != VK_SUCCESS) {
            dqci.pNext = nullptr;
            if (pfn_create_device(vkctx->phys_dev, &dci, nullptr, &compute_dev) != VK_SUCCESS) {
                return std::unexpected("Failed to create isolated Vulkan compute device");
            }
        }

        pfn_destroy_device = load_dev<PFN_vkDestroyDevice>("vkDestroyDevice");
        pfn_create_image = load_dev<PFN_vkCreateImage>("vkCreateImage");
        pfn_destroy_image = load_dev<PFN_vkDestroyImage>("vkDestroyImage");
        pfn_get_img_mem_req2 = load_dev<PFN_vkGetImageMemoryRequirements2>("vkGetImageMemoryRequirements2");
        pfn_bind_image_mem2 = load_dev<PFN_vkBindImageMemory2>("vkBindImageMemory2");
        pfn_alloc_mem = load_dev<PFN_vkAllocateMemory>("vkAllocateMemory");
        pfn_free_mem = load_dev<PFN_vkFreeMemory>("vkFreeMemory");
        pfn_get_mem_fd_props = load_dev<PFN_vkGetMemoryFdPropertiesKHR>("vkGetMemoryFdPropertiesKHR");
        pfn_get_mem_fd = load_dev<PFN_vkGetMemoryFdKHR>("vkGetMemoryFdKHR");
        pfn_create_img_view = load_dev<PFN_vkCreateImageView>("vkCreateImageView");
        pfn_destroy_img_view = load_dev<PFN_vkDestroyImageView>("vkDestroyImageView");
        pfn_create_sampler = load_dev<PFN_vkCreateSampler>("vkCreateSampler");
        pfn_destroy_sampler = load_dev<PFN_vkDestroySampler>("vkDestroySampler");
        pfn_create_shader = load_dev<PFN_vkCreateShaderModule>("vkCreateShaderModule");
        pfn_destroy_shader = load_dev<PFN_vkDestroyShaderModule>("vkDestroyShaderModule");
        pfn_create_dsl = load_dev<PFN_vkCreateDescriptorSetLayout>("vkCreateDescriptorSetLayout");
        pfn_destroy_dsl = load_dev<PFN_vkDestroyDescriptorSetLayout>("vkDestroyDescriptorSetLayout");
        pfn_create_pl = load_dev<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout");
        pfn_destroy_pl = load_dev<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout");
        pfn_create_comp_pipe = load_dev<PFN_vkCreateComputePipelines>("vkCreateComputePipelines");
        pfn_destroy_pipe = load_dev<PFN_vkDestroyPipeline>("vkDestroyPipeline");
        pfn_create_pipe_cache = load_dev<PFN_vkCreatePipelineCache>("vkCreatePipelineCache");
        pfn_destroy_pipe_cache = load_dev<PFN_vkDestroyPipelineCache>("vkDestroyPipelineCache");
        pfn_create_dp = load_dev<PFN_vkCreateDescriptorPool>("vkCreateDescriptorPool");
        pfn_destroy_dp = load_dev<PFN_vkDestroyDescriptorPool>("vkDestroyDescriptorPool");
        pfn_alloc_ds = load_dev<PFN_vkAllocateDescriptorSets>("vkAllocateDescriptorSets");
        pfn_update_ds = load_dev<PFN_vkUpdateDescriptorSets>("vkUpdateDescriptorSets");
        pfn_create_cp = load_dev<PFN_vkCreateCommandPool>("vkCreateCommandPool");
        pfn_destroy_cp = load_dev<PFN_vkDestroyCommandPool>("vkDestroyCommandPool");
        pfn_alloc_cb = load_dev<PFN_vkAllocateCommandBuffers>("vkAllocateCommandBuffers");
        pfn_begin_cb = load_dev<PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer");
        pfn_end_cb = load_dev<PFN_vkEndCommandBuffer>("vkEndCommandBuffer");
        pfn_reset_cp = load_dev<PFN_vkResetCommandPool>("vkResetCommandPool");
        pfn_cmd_barrier2 = load_dev<PFN_vkCmdPipelineBarrier2>("vkCmdPipelineBarrier2");
        pfn_cmd_bind_pipe = load_dev<PFN_vkCmdBindPipeline>("vkCmdBindPipeline");
        pfn_cmd_bind_ds = load_dev<PFN_vkCmdBindDescriptorSets>("vkCmdBindDescriptorSets");
        if (use_push_descriptors) {
            pfn_cmd_push_desc = load_dev<PFN_vkCmdPushDescriptorSetKHR>("vkCmdPushDescriptorSetKHR");
            if (!pfn_cmd_push_desc) use_push_descriptors = false;
        }
        pfn_cmd_push = load_dev<PFN_vkCmdPushConstants>("vkCmdPushConstants");
        pfn_cmd_dispatch = load_dev<PFN_vkCmdDispatch>("vkCmdDispatch");
        pfn_cmd_copy_buf_to_img = load_dev<PFN_vkCmdCopyBufferToImage>("vkCmdCopyBufferToImage");
        pfn_cmd_copy_buf = load_dev<PFN_vkCmdCopyBuffer>("vkCmdCopyBuffer");
        pfn_cmd_fill_buf = load_dev<PFN_vkCmdFillBuffer>("vkCmdFillBuffer");
        pfn_create_fence = load_dev<PFN_vkCreateFence>("vkCreateFence");
        pfn_destroy_fence = load_dev<PFN_vkDestroyFence>("vkDestroyFence");
        pfn_wait_fences = load_dev<PFN_vkWaitForFences>("vkWaitForFences");
        pfn_reset_fences = load_dev<PFN_vkResetFences>("vkResetFences");
        pfn_create_sem = load_dev<PFN_vkCreateSemaphore>("vkCreateSemaphore");
        pfn_destroy_sem = load_dev<PFN_vkDestroySemaphore>("vkDestroySemaphore");
        pfn_import_sem_fd = load_dev<PFN_vkImportSemaphoreFdKHR>("vkImportSemaphoreFdKHR");
        pfn_queue_submit2 = load_dev<PFN_vkQueueSubmit2>("vkQueueSubmit2");
        pfn_device_wait_idle = load_dev<PFN_vkDeviceWaitIdle>("vkDeviceWaitIdle");
        pfn_get_dev_queue = load_dev<PFN_vkGetDeviceQueue>("vkGetDeviceQueue");
        pfn_create_buf = load_dev<PFN_vkCreateBuffer>("vkCreateBuffer");
        pfn_destroy_buf = load_dev<PFN_vkDestroyBuffer>("vkDestroyBuffer");
        pfn_get_buf_mem_req = load_dev<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements");
        pfn_bind_buf_mem = load_dev<PFN_vkBindBufferMemory>("vkBindBufferMemory");
        pfn_map_mem = load_dev<PFN_vkMapMemory>("vkMapMemory");
        pfn_unmap_mem = load_dev<PFN_vkUnmapMemory>("vkUnmapMemory");
        pfn_get_img_drm_mod = load_dev<PFN_vkGetImageDrmFormatModifierPropertiesEXT>("vkGetImageDrmFormatModifierPropertiesEXT");
        pfn_create_query_pool = load_dev<PFN_vkCreateQueryPool>("vkCreateQueryPool");
        pfn_destroy_query_pool = load_dev<PFN_vkDestroyQueryPool>("vkDestroyQueryPool");
        pfn_cmd_reset_query_pool = load_dev<PFN_vkCmdResetQueryPool>("vkCmdResetQueryPool");
        pfn_cmd_write_ts2 = load_dev<PFN_vkCmdWriteTimestamp2>("vkCmdWriteTimestamp2");
        pfn_get_query_results = load_dev<PFN_vkGetQueryPoolResults>("vkGetQueryPoolResults");

        if (pfn_get_qf_props && timestamp_period_ns > 0.0 &&
            pfn_create_query_pool && pfn_destroy_query_pool &&
            pfn_cmd_reset_query_pool && pfn_cmd_write_ts2 && pfn_get_query_results) {
            uint32_t qf_cnt = 0;
            pfn_get_qf_props(vkctx->phys_dev, &qf_cnt, nullptr);
            if (compute_qf_idx < qf_cnt) {
                std::vector<VkQueueFamilyProperties> qf_props(qf_cnt);
                pfn_get_qf_props(vkctx->phys_dev, &qf_cnt, qf_props.data());
                const uint32_t valid_bits = qf_props[compute_qf_idx].timestampValidBits;
                if (valid_bits > 0) {
                    use_gpu_timestamps = true;
                    timestamp_mask = (valid_bits >= 64u) ? UINT64_MAX : ((uint64_t{1} << valid_bits) - 1u);
                }
            }
        }

        pfn_get_dev_queue(compute_dev, compute_qf_idx, 0, &compute_queue);

        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (pfn_create_sampler(compute_dev, &sci, nullptr, &linear_sampler) != VK_SUCCESS) {
            return std::unexpected("Failed to create Vulkan sampler");
        }

        // Bindings: 0=uSrc, 1=uCursor, 2=uDstY, 3=uDstUV, 4=uScene, 5=uCrtcDegamma, 6=uCrtcGamma, 7=uCrtc
        std::array<VkDescriptorSetLayoutBinding, 8> bindings{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[5] = {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[6] = {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[7] = {7, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};

        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.flags = use_push_descriptors ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR : 0;
        dslci.bindingCount = static_cast<uint32_t>(bindings.size());
        dslci.pBindings = bindings.data();
        if (pfn_create_dsl(compute_dev, &dslci, nullptr, &dsl) != VK_SUCCESS) {
            return std::unexpected("Failed to create descriptor set layout");
        }

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (pfn_create_pl(compute_dev, &plci, nullptr, &pipe_layout) != VK_SUCCESS) {
            return std::unexpected("Failed to create pipeline layout");
        }

        // Keep shader module + pipeline cache so specialized pipelines are compiled lazily
        // (typically only 1 variant for --no-cursor or 1-2 variants with cursor, instead of all 4).
        const bool is_p010 = (cfg.pixfmt == PixelFormat::P010);
        const uint32_t *spv_words = is_p010 ? kRgbToYuvP010Spv.data() : kRgbToYuvNv12Spv.data();
        const size_t spv_count = is_p010 ? kRgbToYuvP010Spv.size() : kRgbToYuvNv12Spv.size();

        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                      spv_count * sizeof(uint32_t), spv_words};
        if (pfn_create_shader(compute_dev, &smci, nullptr, &shader_mod) != VK_SUCCESS) {
            return std::unexpected("Failed to create Vulkan compute shader module");
        }
        VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, nullptr, 0, 0, nullptr};
        (void)pfn_create_pipe_cache(compute_dev, &pcci, nullptr, &pipe_cache);

        src_cache.reserve(kMaxCachedSurfaces);
        dst_alias_cache.reserve(32);

        // Pre-compile both 1:1 and scaled pipeline variants upfront (sharing pipe_cache) so
        // frame 0 AND mid-recording fullscreen/HDR direct-scanout transitions have zero compile stalls.
        auto precompile = [&](bool exact_1to1, uint32_t src_mode) -> std::expected<void, std::string> {
            if (auto p = get_or_create_pipeline(exact_1to1, false, src_mode); !p) {
                return std::unexpected(p.error());
            }
            if (cfg.capture_cursor) {
                if (auto p = get_or_create_pipeline(exact_1to1, true, src_mode); !p) {
                    return std::unexpected(p.error());
                }
            }
            return {};
        };
        if (hdr_pq) {
            if (auto r = precompile(true, 1u); !r) return r;   // FP16 scRGB -> HDR10 PQ
            if (auto r = precompile(true, 2u); !r) return r;   // 10-bit PQ passthrough
            if (auto r = precompile(true, 3u); !r) return r;   // CRTC full texture fallback -> HDR10 PQ
            if (auto r = precompile(true, 4u); !r) return r;   // CRTC fast LDS mono direct -> HDR10 PQ
            if (auto r = precompile(true, 5u); !r) return r;   // CRTC fast LDS RGB direct -> HDR10 PQ
            if (auto r = precompile(false, 1u); !r) return r;  // Scaled FP16 scRGB -> HDR10 PQ
            if (auto r = precompile(false, 2u); !r) return r;  // Scaled 10-bit PQ
            if (auto r = precompile(false, 3u); !r) return r;  // Scaled CRTC full texture fallback -> HDR10 PQ
            if (cfg.sharpen <= 0.001f) {
                if (auto r = precompile(true, 6u); !r) return r;   // 1:1 8-bit CRTC fast LDS mono lerp -> HDR10 PQ
                if (auto r = precompile(false, 6u); !r) return r;  // Scaled CRTC fast LDS mono lerp -> HDR10 PQ
            }
        } else {
            const uint32_t likely_1to1_mode = convert_gamut ? 1u : 0u;
            if (auto r = precompile(true, likely_1to1_mode); !r) return r;
            if (auto r = precompile(false, 1u); !r) return r;
            if (auto r = precompile(false, 0u); !r) return r;
        }

        const size_t num_slots = std::max<size_t>(cfg.queue_size + 3, 6);
        slots.clear();
        for (size_t i = 0; i < num_slots; ++i) slots.emplace_back();
        for (auto &sl : slots) {
            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                         VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, compute_qf_idx};
            if (pfn_create_cp(compute_dev, &cpci, nullptr, &sl.pool) != VK_SUCCESS) {
                return std::unexpected("Failed to create command pool");
            }
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                             sl.pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (pfn_alloc_cb(compute_dev, &cbai, &sl.cmd) != VK_SUCCESS) {
                return std::unexpected("Failed to allocate command buffer");
            }
            VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
            if (pfn_create_fence(compute_dev, &fci, nullptr, &sl.fence) != VK_SUCCESS) {
                return std::unexpected("Failed to create fence");
            }
            VkSemaphoreCreateInfo semci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, nullptr, 0};
            if (pfn_create_sem(compute_dev, &semci, nullptr, &sl.ext_wait_sem) != VK_SUCCESS) {
                return std::unexpected("Failed to create external wait semaphore");
            }
            // Tiny 1024-byte DEVICE_LOCAL (L2-cached VRAM) scene-cut stats buffer (binding 4)
            // + matching HOST_COHERENT readback buffer (populated via 1 KB vkCmdCopyBuffer)
            {
                constexpr VkDeviceSize kSceneBytes = SceneStats::kU32Count * sizeof(uint32_t);
                VkBufferCreateInfo dbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, kSceneBytes,
                                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                        VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
                if (pfn_create_buf(compute_dev, &dbci, nullptr, &sl.scene_dev_buf) != VK_SUCCESS) {
                    return std::unexpected("Failed to create DEVICE_LOCAL scene-cut stats buffer");
                }
                VkMemoryRequirements dmreq{};
                pfn_get_buf_mem_req(compute_dev, sl.scene_dev_buf, &dmreq);
                int dmidx = find_memory_type(dmreq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                if (dmidx < 0) dmidx = find_memory_type(dmreq.memoryTypeBits, 0);
                VkMemoryAllocateInfo dmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, dmreq.size, static_cast<uint32_t>(dmidx)};
                if (pfn_alloc_mem(compute_dev, &dmai, nullptr, &sl.scene_dev_mem) != VK_SUCCESS ||
                    pfn_bind_buf_mem(compute_dev, sl.scene_dev_buf, sl.scene_dev_mem, 0) != VK_SUCCESS) {
                    return std::unexpected("Failed to allocate/bind DEVICE_LOCAL scene-cut stats memory");
                }

                VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, kSceneBytes,
                                       VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
                if (pfn_create_buf(compute_dev, &bci, nullptr, &sl.scene_buf) != VK_SUCCESS) {
                    return std::unexpected("Failed to create host scene-cut readback buffer");
                }
                VkMemoryRequirements mreq{};
                pfn_get_buf_mem_req(compute_dev, sl.scene_buf, &mreq);
                int midx = find_memory_type(mreq.memoryTypeBits,
                                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                if (midx < 0) {
                    return std::unexpected("No host-coherent memory type for scene-cut stats buffer");
                }
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mreq.size, static_cast<uint32_t>(midx)};
                if (pfn_alloc_mem(compute_dev, &mai, nullptr, &sl.scene_mem) != VK_SUCCESS) {
                    return std::unexpected("Failed to allocate scene-cut stats memory");
                }
                if (pfn_bind_buf_mem(compute_dev, sl.scene_buf, sl.scene_mem, 0) != VK_SUCCESS) {
                    return std::unexpected("Failed to bind scene-cut stats memory");
                }
                void *mapped = nullptr;
                if (pfn_map_mem(compute_dev, sl.scene_mem, 0, kSceneBytes, 0, &mapped) == VK_SUCCESS) {
                    sl.scene_ptr = static_cast<uint32_t *>(mapped);
                    std::memset(sl.scene_ptr, 0, kSceneBytes);
                } else {
                    scene_detect_active = false;
                }
            }
            if (use_gpu_timestamps) {
                VkQueryPoolCreateInfo qpci{};
                qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
                qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
                qpci.queryCount = 2;
                if (pfn_create_query_pool(compute_dev, &qpci, nullptr, &sl.ts_pool) != VK_SUCCESS) {
                    sl.ts_pool = VK_NULL_HANDLE;
                    use_gpu_timestamps = false;
                }
            }
            if (!use_push_descriptors) {
                std::array<VkDescriptorPoolSize, 4> psizes = {{
                    {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4},
                    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2},
                    {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
                    {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
                }};
                VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr,
                                                0, 1, static_cast<uint32_t>(psizes.size()), psizes.data()};
                if (pfn_create_dp(compute_dev, &dpci, nullptr, &sl.desc_pool) != VK_SUCCESS) {
                    return std::unexpected("Failed to create descriptor pool");
                }
                VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr,
                                                 sl.desc_pool, 1, &dsl};
                if (pfn_alloc_ds(compute_dev, &dsai, &sl.desc_set) != VK_SUCCESS) {
                    return std::unexpected("Failed to allocate descriptor set");
                }
            }
        }

        if (auto r = init_dummy_cursor(); !r) return r;
        return init_crtc_color_resources();
    }

    std::expected<VkPipeline, std::string> get_or_create_pipeline(bool exact_1to1, bool has_cursor, uint32_t src_mode) {
        if (src_mode >= kNumSrcModes) src_mode = 0u;
        VkPipeline &slot = pipes[exact_1to1 ? 1 : 0][has_cursor ? 1 : 0][src_mode];
        if (slot != VK_NULL_HANDLE) return slot;

        struct SpecData {
            VkBool32 exact1To1;
            VkBool32 hasCursor;
            VkBool32 enableDither;
            VkBool32 convertGamut;
            float gm[9];
            VkBool32 srcLinear;
            VkBool32 dstBt2020Trc;
            VkBool32 sharpChroma;
            VkBool32 enableSharpen;
            VkBool32 sceneDetect;
            VkBool32 dstPq;
            VkBool32 srcPq;
            float hdrSdrNits;
            float hdrScrgbNits;
            float sharpenStrength;
            uint32_t crtcLutMode;
        };
        constexpr std::array<VkSpecializationMapEntry, 24> spec_entries = {{
            {0,  offsetof(SpecData, exact1To1),       sizeof(VkBool32)},
            {1,  offsetof(SpecData, hasCursor),       sizeof(VkBool32)},
            {2,  offsetof(SpecData, enableDither),    sizeof(VkBool32)},
            {3,  offsetof(SpecData, convertGamut),    sizeof(VkBool32)},
            {4,  offsetof(SpecData, gm[0]),           sizeof(float)},
            {5,  offsetof(SpecData, gm[1]),           sizeof(float)},
            {6,  offsetof(SpecData, gm[2]),           sizeof(float)},
            {7,  offsetof(SpecData, gm[3]),           sizeof(float)},
            {8,  offsetof(SpecData, gm[4]),           sizeof(float)},
            {9,  offsetof(SpecData, gm[5]),           sizeof(float)},
            {10, offsetof(SpecData, gm[6]),           sizeof(float)},
            {11, offsetof(SpecData, gm[7]),           sizeof(float)},
            {12, offsetof(SpecData, gm[8]),           sizeof(float)},
            {13, offsetof(SpecData, srcLinear),       sizeof(VkBool32)},
            {14, offsetof(SpecData, dstBt2020Trc),    sizeof(VkBool32)},
            {15, offsetof(SpecData, sharpChroma),     sizeof(VkBool32)},
            {16, offsetof(SpecData, enableSharpen),   sizeof(VkBool32)},
            {17, offsetof(SpecData, sceneDetect),     sizeof(VkBool32)},
            {18, offsetof(SpecData, dstPq),           sizeof(VkBool32)},
            {19, offsetof(SpecData, srcPq),           sizeof(VkBool32)},
            {20, offsetof(SpecData, hdrSdrNits),      sizeof(float)},
            {21, offsetof(SpecData, hdrScrgbNits),    sizeof(float)},
            {22, offsetof(SpecData, sharpenStrength), sizeof(float)},
            {23, offsetof(SpecData, crtcLutMode),     sizeof(uint32_t)},
        }};

        const bool src_linear = (src_mode == 1u);
        const bool src_pq = (src_mode == 2u);
        const uint32_t crtc_lut_mode = (src_mode >= 3u) ? (src_mode - 2u) : 0u;
        // Both linear FP16 scRGB (src_mode=1) and forced-PQ 8-bit sRGB (src_mode=0) need BT.709 -> BT.2020
        const bool use_scrgb_mat = hdr_pq && (src_mode == 0u || src_mode == 1u);
        const bool eff_convert_gamut = hdr_pq ? use_scrgb_mat : convert_gamut;
        const auto &eff_gm = use_scrgb_mat ? scrgb_to_bt2020_matrix : gamut_matrix;

        SpecData sd{};
        sd.exact1To1 = exact_1to1 ? VK_TRUE : VK_FALSE;
        sd.hasCursor = has_cursor ? VK_TRUE : VK_FALSE;
        sd.enableDither = cfg.dither ? VK_TRUE : VK_FALSE;
        sd.convertGamut = eff_convert_gamut ? VK_TRUE : VK_FALSE;
        for (size_t k = 0; k < 9; ++k) sd.gm[k] = eff_gm[k];
        sd.srcLinear = src_linear ? VK_TRUE : VK_FALSE;
        sd.dstBt2020Trc = (!hdr_pq && cfg.color_space == ColorSpace::Bt2020) ? VK_TRUE : VK_FALSE;
        sd.sharpChroma = cfg.sharp_chroma ? VK_TRUE : VK_FALSE;
        sd.enableSharpen = (!exact_1to1 && cfg.sharpen > 0.001f) ? VK_TRUE : VK_FALSE;
        sd.sceneDetect = scene_detect_active ? VK_TRUE : VK_FALSE;
        sd.dstPq = hdr_pq ? VK_TRUE : VK_FALSE;
        sd.srcPq = src_pq ? VK_TRUE : VK_FALSE;
        sd.hdrSdrNits = cfg.hdr_sdr_nits;
        sd.hdrScrgbNits = cfg.hdr_scrgb_nits;
        sd.sharpenStrength = std::clamp(cfg.sharpen, 0.0f, 1.0f);
        sd.crtcLutMode = crtc_lut_mode;

        VkSpecializationInfo sinfo{static_cast<uint32_t>(spec_entries.size()), spec_entries.data(),
                                   sizeof(SpecData), &sd};
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                      VK_SHADER_STAGE_COMPUTE_BIT, shader_mod, "main", &sinfo};
        cpci.layout = pipe_layout;

        if (pfn_create_comp_pipe(compute_dev, pipe_cache, 1, &cpci, nullptr, &slot) != VK_SUCCESS) {
            slot = VK_NULL_HANDLE;
            return std::unexpected("Failed to create specialized Vulkan RGB->YUV compute pipeline");
        }
        return slot;
    }

    bool supports_srgb_sampling(VkFormat srgb_fmt, bool has_modifier, uint64_t drm_modifier) const {
        if (srgb_fmt == VK_FORMAT_UNDEFINED || !pfn_get_fmt_props2) return false;
        constexpr VkFormatFeatureFlags kReq =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
        if (has_modifier) {
            VkDrmFormatModifierPropertiesListEXT mod_list{
                VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT, nullptr, 0, nullptr};
            VkFormatProperties2 fp2{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, &mod_list, {}};
            pfn_get_fmt_props2(vkctx->phys_dev, srgb_fmt, &fp2);
            if (mod_list.drmFormatModifierCount == 0) return false;
            std::vector<VkDrmFormatModifierPropertiesEXT> mods(mod_list.drmFormatModifierCount);
            mod_list.pDrmFormatModifierProperties = mods.data();
            pfn_get_fmt_props2(vkctx->phys_dev, srgb_fmt, &fp2);
            for (const auto &m : mods) {
                if (m.drmFormatModifier == drm_modifier) {
                    return (m.drmFormatModifierTilingFeatures & kReq) == kReq;
                }
            }
            return false;
        }
        VkFormatProperties2 fp2{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, nullptr, {}};
        pfn_get_fmt_props2(vkctx->phys_dev, srgb_fmt, &fp2);
        return (fp2.formatProperties.linearTilingFeatures & kReq) == kReq;
    }

    std::expected<CachedSrcImage, std::string> import_dmabuf(const KmsSurface &surf) {
        const DrmFormatMapping *fm = find_drm_format(surf.drm_fourcc);
        if (!fm) {
            return std::unexpected(std::format("Unsupported DRM fourcc 0x{:08x}", surf.drm_fourcc));
        }

        const uint32_t num_planes = std::clamp<uint32_t>(surf.num_planes, 1u, 4u);
        // For legacy no-modifier FBs with explicit stride/offset, prefer DRM_FORMAT_MOD_LINEAR
        // explicit layout so rowPitch and offset are honored; fall back to VK_IMAGE_TILING_LINEAR.
        const bool try_explicit_linear = !surf.has_modifier && surf.planes[0].stride > 0;
        bool use_mod_tiling = surf.has_modifier || try_explicit_linear;
        const uint64_t eff_modifier = surf.has_modifier ? surf.drm_modifier : DRM_FORMAT_MOD_LINEAR;

        bool disjoint = false;
        if (surf.has_modifier && num_planes > 1) {
            for (uint32_t i = 1; i < num_planes; ++i) {
                if (surf.planes[i].fd != surf.planes[0].fd) {
                    disjoint = true;
                    break;
                }
            }
        }

        std::array<VkSubresourceLayout, 4> layouts{};
        for (uint32_t i = 0; i < num_planes; ++i) {
            layouts[i].offset = surf.planes[i].offset;
            layouts[i].rowPitch = surf.planes[i].stride;
        }

        VkExternalMemoryImageCreateInfo ext_img{
            VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, nullptr,
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};

        VkImageDrmFormatModifierExplicitCreateInfoEXT mod_info{};
        mod_info.sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT;
        mod_info.drmFormatModifier = eff_modifier;
        mod_info.drmFormatModifierPlaneCount = surf.has_modifier ? num_planes : 1u;
        mod_info.pPlaneLayouts = layouts.data();

        bool allow_srgb_view = supports_srgb_sampling(fm->srgb_format, use_mod_tiling, eff_modifier);
        const std::array<VkFormat, 2> view_fmts = {fm->vk_format, fm->srgb_format};
        VkImageFormatListCreateInfo fmt_list{
            VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO, nullptr,
            static_cast<uint32_t>(view_fmts.size()), view_fmts.data()};

        auto wire_pnext = [&]() {
            mod_info.pNext = nullptr;
            if (use_mod_tiling) {
                ext_img.pNext = &mod_info;
                if (allow_srgb_view) mod_info.pNext = &fmt_list;
            } else {
                ext_img.pNext = allow_srgb_view ? static_cast<void *>(&fmt_list) : nullptr;
            }
        };
        wire_pnext();

        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.pNext = &ext_img;
        ici.flags = (disjoint ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_DISJOINT_BIT) : VkImageCreateFlags{0}) |
                    (allow_srgb_view ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) : VkImageCreateFlags{0});
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = fm->vk_format;
        ici.extent = {surf.width, surf.height, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = use_mod_tiling ? VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT : VK_IMAGE_TILING_LINEAR;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        CachedSrcImage out{};
        out.is_linear_fp16 = fm->is_linear_fp16;
        out.width = surf.width;
        out.height = surf.height;
        out.drm_fourcc = surf.drm_fourcc;
        out.modifier = surf.drm_modifier;
        out.has_modifier = surf.has_modifier;
        out.num_planes = num_planes;
        for (uint32_t i = 0; i < num_planes; ++i) {
            out.plane_offsets[i] = surf.planes[i].offset;
            out.plane_strides[i] = surf.planes[i].stride;
            if (i == 0) {
                out.plane_inodes[i] = surf.inode_key;
            } else if (surf.planes[i].fd == surf.planes[0].fd) {
                out.plane_inodes[i] = surf.inode_key;
            } else if (surf.planes[i].fd >= 0) {
                struct stat pst{};
                out.plane_inodes[i] = (::fstat(surf.planes[i].fd, &pst) == 0)
                    ? static_cast<uint64_t>(pst.st_ino)
                    : 0u;
            }
        }

        if (pfn_create_image(compute_dev, &ici, nullptr, &out.image) != VK_SUCCESS) {
            bool created = false;
            if (allow_srgb_view) {
                // Retry without mutable _SRGB view if a driver/modifier rejects MUTABLE_FORMAT
                allow_srgb_view = false;
                ici.flags = disjoint ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_DISJOINT_BIT) : VkImageCreateFlags{0};
                wire_pnext();
                created = (pfn_create_image(compute_dev, &ici, nullptr, &out.image) == VK_SUCCESS);
            }
            if (!created && try_explicit_linear && use_mod_tiling) {
                // Fall back from DRM_FORMAT_MOD_LINEAR to VK_IMAGE_TILING_LINEAR
                use_mod_tiling = false;
                allow_srgb_view = supports_srgb_sampling(fm->srgb_format, false, DRM_FORMAT_MOD_INVALID);
                ici.tiling = VK_IMAGE_TILING_LINEAR;
                ici.flags = allow_srgb_view ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) : VkImageCreateFlags{0};
                wire_pnext();
                created = (pfn_create_image(compute_dev, &ici, nullptr, &out.image) == VK_SUCCESS);
                if (!created && allow_srgb_view) {
                    allow_srgb_view = false;
                    ici.flags = 0;
                    wire_pnext();
                    created = (pfn_create_image(compute_dev, &ici, nullptr, &out.image) == VK_SUCCESS);
                }
            }
            if (!created) {
                return std::unexpected(std::format("vkCreateImage failed for KMS DMA-BUF {}x{} mod=0x{:x}",
                                                   surf.width, surf.height, surf.drm_modifier));
            }
        }

        if (!disjoint) {
            VkImageMemoryRequirementsInfo2 req_info{VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2, nullptr, out.image};
            VkMemoryDedicatedRequirements ded_req{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS, nullptr, VK_FALSE, VK_FALSE};
            VkMemoryRequirements2 mem_req{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &ded_req, {}};
            pfn_get_img_mem_req2(compute_dev, &req_info, &mem_req);

            int dup_fd = ::dup(surf.planes[0].fd);
            if (dup_fd < 0) {
                destroy_src_image(out);
                return std::unexpected("dup() failed on KMS DMA-BUF fd");
            }

            VkMemoryFdPropertiesKHR fd_props{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR, nullptr, 0};
            if (pfn_get_mem_fd_props(compute_dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dup_fd, &fd_props) != VK_SUCCESS) {
                ::close(dup_fd);
                destroy_src_image(out);
                return std::unexpected("vkGetMemoryFdPropertiesKHR failed");
            }

            uint32_t valid_bits = mem_req.memoryRequirements.memoryTypeBits & fd_props.memoryTypeBits;
            int mem_idx = find_memory_type(valid_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (mem_idx < 0) mem_idx = find_memory_type(valid_bits, 0);
            if (mem_idx < 0) {
                ::close(dup_fd);
                destroy_src_image(out);
                return std::unexpected("No compatible memory type for KMS DMA-BUF import");
            }

            const VkDeviceSize bind_offset = use_mod_tiling ? 0u : static_cast<VkDeviceSize>(surf.planes[0].offset);
            VkImportMemoryFdInfoKHR imp_fd{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, nullptr,
                                           VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dup_fd};
            VkMemoryDedicatedAllocateInfo ded_alloc{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, nullptr, out.image, VK_NULL_HANDLE};
            if (bind_offset == 0 && (ded_req.prefersDedicatedAllocation || ded_req.requiresDedicatedAllocation)) {
                imp_fd.pNext = &ded_alloc;
            }

            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp_fd,
                                     mem_req.memoryRequirements.size + bind_offset,
                                     static_cast<uint32_t>(mem_idx)};
            if (pfn_alloc_mem(compute_dev, &mai, nullptr, &out.mem[0]) != VK_SUCCESS) {
                ::close(dup_fd);
                destroy_src_image(out);
                return std::unexpected("vkAllocateMemory(KMS DMA-BUF import) failed");
            }
            out.num_mems = 1;

            VkBindImageMemoryInfo bimi{VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO, nullptr, out.image, out.mem[0], bind_offset};
            if (pfn_bind_image_mem2(compute_dev, 1, &bimi) != VK_SUCCESS) {
                destroy_src_image(out);
                return std::unexpected("vkBindImageMemory2 failed on KMS DMA-BUF");
            }
        } else {
            static constexpr std::array<VkImageAspectFlagBits, 4> kMemPlaneAspects = {
                VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT,
                VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT,
                VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT,
                VK_IMAGE_ASPECT_MEMORY_PLANE_3_BIT_EXT,
            };
            std::array<VkBindImagePlaneMemoryInfo, 4> plane_binds{};
            std::array<VkBindImageMemoryInfo, 4> bind_infos{};
            std::array<int, 4> imported_fds{-1, -1, -1, -1};
            std::array<VkDeviceMemory, 4> plane_mems{};

            for (uint32_t p = 0; p < num_planes; ++p) {
                VkDeviceMemory chosen_mem = VK_NULL_HANDLE;
                for (uint32_t prev = 0; prev < p; ++prev) {
                    if (imported_fds[prev] == surf.planes[p].fd) {
                        chosen_mem = plane_mems[prev];
                        break;
                    }
                }
                if (chosen_mem == VK_NULL_HANDLE) {
                    VkImagePlaneMemoryRequirementsInfo plane_req{
                        VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO, nullptr, kMemPlaneAspects[p]};
                    VkImageMemoryRequirementsInfo2 req_info{
                        VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2, &plane_req, out.image};
                    VkMemoryDedicatedRequirements ded_req{
                        VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS, nullptr, VK_FALSE, VK_FALSE};
                    VkMemoryRequirements2 mem_req{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &ded_req, {}};
                    pfn_get_img_mem_req2(compute_dev, &req_info, &mem_req);

                    int dup_fd = ::dup(surf.planes[p].fd);
                    if (dup_fd < 0) {
                        destroy_src_image(out);
                        return std::unexpected("dup() failed on multi-plane KMS DMA-BUF fd");
                    }
                    VkMemoryFdPropertiesKHR fd_props{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR, nullptr, 0};
                    if (pfn_get_mem_fd_props(compute_dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dup_fd, &fd_props) != VK_SUCCESS) {
                        ::close(dup_fd);
                        destroy_src_image(out);
                        return std::unexpected("vkGetMemoryFdPropertiesKHR failed on multi-plane KMS DMA-BUF");
                    }
                    uint32_t valid_bits = mem_req.memoryRequirements.memoryTypeBits & fd_props.memoryTypeBits;
                    int mem_idx = find_memory_type(valid_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                    if (mem_idx < 0) mem_idx = find_memory_type(valid_bits, 0);
                    if (mem_idx < 0) {
                        ::close(dup_fd);
                        destroy_src_image(out);
                        return std::unexpected("No compatible memory type for multi-plane KMS DMA-BUF import");
                    }
                    VkImportMemoryFdInfoKHR imp_fd{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, nullptr,
                                                   VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dup_fd};
                    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp_fd,
                                             mem_req.memoryRequirements.size,
                                             static_cast<uint32_t>(mem_idx)};
                    if (pfn_alloc_mem(compute_dev, &mai, nullptr, &chosen_mem) != VK_SUCCESS) {
                        ::close(dup_fd);
                        destroy_src_image(out);
                        return std::unexpected("vkAllocateMemory(multi-plane KMS DMA-BUF) failed");
                    }
                    out.mem[out.num_mems++] = chosen_mem;
                }
                imported_fds[p] = surf.planes[p].fd;
                plane_mems[p] = chosen_mem;
                plane_binds[p] = {VK_STRUCTURE_TYPE_BIND_IMAGE_PLANE_MEMORY_INFO, nullptr, kMemPlaneAspects[p]};
                bind_infos[p] = {VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO, &plane_binds[p], out.image, chosen_mem, 0};
            }

            if (pfn_bind_image_mem2(compute_dev, num_planes, bind_infos.data()) != VK_SUCCESS) {
                destroy_src_image(out);
                return std::unexpected("vkBindImageMemory2 failed on multi-plane KMS DMA-BUF");
            }
        }

        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = out.image;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = fm->vk_format;
        ivci.components = fm->swizzle;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (pfn_create_img_view(compute_dev, &ivci, nullptr, &out.view) != VK_SUCCESS) {
            destroy_src_image(out);
            return std::unexpected("vkCreateImageView failed on imported KMS DMA-BUF");
        }
        if (allow_srgb_view && fm->srgb_format != VK_FORMAT_UNDEFINED) {
            ivci.format = fm->srgb_format;
            if (pfn_create_img_view(compute_dev, &ivci, nullptr, &out.srgb_view) != VK_SUCCESS) {
                out.srgb_view = VK_NULL_HANDLE;
            }
        }
        return out;
    }

    void evict_stale_src_surfaces() {
        while (!src_cache.empty() &&
               (frame_seq - src_cache.back().last_used_frame) > kStaleSurfaceFrames) {
            destroy_src_image(src_cache.back());
            src_cache.pop_back();
        }
    }

    std::expected<SrcBinding, std::string> get_or_import_surface(const KmsSurface &surf) {
        const uint32_t num_planes = std::clamp<uint32_t>(surf.num_planes, 1u, 4u);
        auto planes_match = [&](const CachedSrcImage &c) -> bool {
            if (c.num_planes != num_planes) return false;
            for (uint32_t p = 0; p < num_planes; ++p) {
                if (c.plane_offsets[p] != surf.planes[p].offset ||
                    c.plane_strides[p] != surf.planes[p].stride) {
                    return false;
                }
                if (p > 0) {
                    uint64_t ino = surf.inode_key;
                    if (surf.planes[p].fd != surf.planes[0].fd) {
                        struct stat pst{};
                        ino = (surf.planes[p].fd >= 0 && ::fstat(surf.planes[p].fd, &pst) == 0)
                            ? static_cast<uint64_t>(pst.st_ino)
                            : 0u;
                    }
                    if (c.plane_inodes[p] != ino) return false;
                }
            }
            return true;
        };

        // Flat MRU search: steady-state triple-buffered scanout hits index 0..2 in L1 cache
        for (size_t i = 0; i < src_cache.size(); ++i) {
            if (src_cache[i].inode_key == surf.inode_key) {
                auto &c = src_cache[i];
                if (c.width == surf.width && c.height == surf.height &&
                    c.drm_fourcc == surf.drm_fourcc && c.modifier == surf.drm_modifier &&
                    c.has_modifier == surf.has_modifier && planes_match(c)) {
                    c.last_used_frame = frame_seq;
                    if (i > 0) {
                        CachedSrcImage tmp = c;
                        for (size_t k = i; k > 0; --k) src_cache[k] = src_cache[k - 1];
                        src_cache[0] = tmp;
                    }
                    return SrcBinding{src_cache[0].image, src_cache[0].view, src_cache[0].srgb_view, src_cache[0].is_linear_fp16};
                }
                // Guard against in-flight async slots before destroying a mismatched cached surface
                if ((frame_seq - c.last_used_frame) <= slots.size()) {
                    pfn_device_wait_idle(compute_dev);
                }
                destroy_src_image(c);
                src_cache.erase(src_cache.begin() + static_cast<ptrdiff_t>(i));
                break;
            }
        }

        // Evict least-recently-used tail entry when full (guard against in-flight async slots)
        if (src_cache.size() >= kMaxCachedSurfaces) {
            if ((frame_seq - src_cache.back().last_used_frame) <= slots.size()) {
                pfn_device_wait_idle(compute_dev);
            }
            destroy_src_image(src_cache.back());
            src_cache.pop_back();
        }

        auto imported = import_dmabuf(surf);
        if (!imported) return std::unexpected(imported.error());
        imported->inode_key = surf.inode_key;
        imported->last_used_frame = frame_seq;
        src_cache.insert(src_cache.begin(), *imported);
        return SrcBinding{src_cache[0].image, src_cache[0].view, src_cache[0].srgb_view, src_cache[0].is_linear_fp16};
    }

    std::expected<CachedDstAlias *, std::string> get_or_create_dst_alias(const AVVkFrame *vkf) {
        const VkImage key = vkf->img[0];
        for (auto &da : dst_alias_cache) {
            if (da.key_img == key) return &da;
        }

        const bool disjoint_planes = (vkf->mem[1] != VK_NULL_HANDLE && vkf->mem[1] != vkf->mem[0]);

        const bool is_p010 = (cfg.pixfmt == PixelFormat::P010);
        const std::array<VkFormat, 3> dst_view_fmts = is_p010
            ? std::array<VkFormat, 3>{
                  VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
                  VK_FORMAT_R16_UNORM,
                  VK_FORMAT_R16G16_UNORM}
            : std::array<VkFormat, 3>{
                  VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                  VK_FORMAT_R8_UNORM,
                  VK_FORMAT_R8G8_UNORM};
        VkImageFormatListCreateInfo dst_fmt_list{
            VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO, nullptr,
            static_cast<uint32_t>(dst_view_fmts.size()), dst_view_fmts.data()};

        VkExternalMemoryImageCreateInfo ext_img{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, &dst_fmt_list,
                                                VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT};
        VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (compute_has_video_enc_ext) usage |= VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR;

        VkImageCreateFlags create_flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                                          VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |
                                          VK_IMAGE_CREATE_ALIAS_BIT;
        if (compute_has_video_maint1) {
            create_flags |= VK_IMAGE_CREATE_VIDEO_PROFILE_INDEPENDENT_BIT_KHR;
        }
        if (disjoint_planes) {
            create_flags |= VK_IMAGE_CREATE_DISJOINT_BIT;
        }

        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.pNext = &ext_img;
        ici.flags = create_flags;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = dst_view_fmts[0];
        ici.extent = {out_width, out_height, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = vkf->tiling;
        ici.usage = usage;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        CachedDstAlias da{};
        da.key_img = key;
        if (pfn_create_image(compute_dev, &ici, nullptr, &da.image) != VK_SUCCESS) {
            return std::unexpected("Failed to create aliased AVVkFrame image on compute_dev");
        }

        const uint32_t n_mems = disjoint_planes ? 2u : 1u;
        static constexpr std::array<VkImageAspectFlagBits, 2> kPlaneAspects = {
            VK_IMAGE_ASPECT_PLANE_0_BIT, VK_IMAGE_ASPECT_PLANE_1_BIT};
        std::array<VkBindImagePlaneMemoryInfo, 2> plane_binds{};
        std::array<VkBindImageMemoryInfo, 2> bind_infos{};

        for (uint32_t p = 0; p < n_mems; ++p) {
            int mem_fd = -1;
            VkMemoryGetFdInfoKHR gfdi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR, nullptr,
                                      vkf->mem[p], VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT};
            if (pfn_ff_get_mem_fd(vkctx->act_dev, &gfdi, &mem_fd) != VK_SUCCESS || mem_fd < 0) {
                destroy_dst_alias(da);
                return std::unexpected("Failed to export AVVkFrame memory as OPAQUE_FD");
            }

            VkImagePlaneMemoryRequirementsInfo preq{
                VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO, nullptr, kPlaneAspects[p]};
            VkImageMemoryRequirementsInfo2 rinfo{
                VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2, disjoint_planes ? &preq : nullptr, da.image};
            VkMemoryDedicatedRequirements ded_req{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS, nullptr, VK_FALSE, VK_FALSE};
            VkMemoryRequirements2 mreq{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &ded_req, {}};
            pfn_get_img_mem_req2(compute_dev, &rinfo, &mreq);

            int midx = find_memory_type(mreq.memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (midx < 0) midx = find_memory_type(mreq.memoryRequirements.memoryTypeBits, 0);
            if (midx < 0) {
                ::close(mem_fd);
                destroy_dst_alias(da);
                return std::unexpected("No compatible memory type for aliased AVVkFrame");
            }

            VkImportMemoryFdInfoKHR imp_fd{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, nullptr,
                                           VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, mem_fd};
            VkMemoryDedicatedAllocateInfo ded_alloc{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, nullptr, da.image, VK_NULL_HANDLE};
            if (!disjoint_planes && (ded_req.prefersDedicatedAllocation || ded_req.requiresDedicatedAllocation)) {
                imp_fd.pNext = &ded_alloc;
            }

            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp_fd,
                                     std::max<VkDeviceSize>(mreq.memoryRequirements.size, vkf->size[p]),
                                     static_cast<uint32_t>(midx)};
            if (pfn_alloc_mem(compute_dev, &mai, nullptr, &da.mem[p]) != VK_SUCCESS) {
                ::close(mem_fd);
                destroy_dst_alias(da);
                return std::unexpected("Failed to import AVVkFrame OPAQUE_FD memory on compute_dev");
            }
            da.num_mems = p + 1;

            if (disjoint_planes) {
                plane_binds[p] = {VK_STRUCTURE_TYPE_BIND_IMAGE_PLANE_MEMORY_INFO, nullptr, kPlaneAspects[p]};
                bind_infos[p] = {VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO, &plane_binds[p],
                                 da.image, da.mem[p], static_cast<VkDeviceSize>(vkf->offset[p])};
            } else {
                bind_infos[0] = {VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO, nullptr,
                                 da.image, da.mem[0], static_cast<VkDeviceSize>(vkf->offset[0])};
            }
        }

        if (pfn_bind_image_mem2(compute_dev, n_mems, bind_infos.data()) != VK_SUCCESS) {
            destroy_dst_alias(da);
            return std::unexpected("Failed to bind aliased AVVkFrame memory on compute_dev");
        }

        // Restrict storage image view usage strictly to STORAGE_BIT (avoids inheriting
        // VIDEO_ENCODE_SRC_BIT_KHR onto single-plane views; satisfies VUID-VkImageViewCreateInfo-image-08336)
        // and use exact R16_UNORM / R16G16_UNORM for P010 to match shader r16/rg16 format exactly.
        VkImageViewUsageCreateInfo view_usage{
            VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO, nullptr, VK_IMAGE_USAGE_STORAGE_BIT};
        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.pNext = &view_usage;
        ivci.image = da.image;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = dst_view_fmts[1];
        ivci.subresourceRange = {VK_IMAGE_ASPECT_PLANE_0_BIT, 0, 1, 0, 1};
        if (pfn_create_img_view(compute_dev, &ivci, nullptr, &da.y_view) != VK_SUCCESS) {
            destroy_dst_alias(da);
            return std::unexpected("Failed to create Y plane image view on aliased AVVkFrame");
        }

        ivci.format = dst_view_fmts[2];
        ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_PLANE_1_BIT;
        if (pfn_create_img_view(compute_dev, &ivci, nullptr, &da.uv_view) != VK_SUCCESS) {
            destroy_dst_alias(da);
            return std::unexpected("Failed to create UV plane image view on aliased AVVkFrame");
        }

        dst_alias_cache.push_back(da);
        return &dst_alias_cache.back();
    }
};

VulkanCompute::~VulkanCompute() = default;

std::expected<std::unique_ptr<VulkanCompute>, std::string> VulkanCompute::create(
    const Config &cfg,
    bool convert_gamut,
    const std::array<float, 9> &gamut_matrix,
    std::string_view drm_card_path,
    bool hdr_pq) {
    auto vc = std::unique_ptr<VulkanCompute>(new VulkanCompute());
    vc->impl_ = std::make_unique<Impl>();
    Impl *impl = vc->impl_.get();
    impl->cfg = cfg;
    impl->convert_gamut = convert_gamut;
    impl->hdr_pq = hdr_pq;
    impl->gamut_matrix = gamut_matrix;
    impl->scrgb_to_bt2020_matrix = compute_gamut_matrix(kPrimariesBt709, kPrimariesBt2020);

    const uint32_t resolved_dev_idx = resolve_vulkan_device_index(
        cfg.device_index, cfg.device_explicit, drm_card_path);
    std::string dev_str = std::to_string(resolved_dev_idx);
    int err = av_hwdevice_ctx_create(&impl->hw_device_ref, AV_HWDEVICE_TYPE_VULKAN, dev_str.c_str(), nullptr, 0);
    if (err < 0) {
        char buf[128];
        av_strerror(err, buf, sizeof(buf));
        return std::unexpected(std::format("Failed to create FFmpeg Vulkan device '{}': {}", dev_str, buf));
    }

    auto *hwdev = reinterpret_cast<AVHWDeviceContext *>(impl->hw_device_ref->data);
    impl->vkctx = reinterpret_cast<AVVulkanDeviceContext *>(hwdev->hwctx);

    auto res = impl->init_vulkan_objects();
    if (!res) return std::unexpected(res.error());

    if (cfg.verbose) {
        VkPhysicalDeviceProperties props{};
        auto pfn_get_props = impl->load_inst<PFN_vkGetPhysicalDeviceProperties>("vkGetPhysicalDeviceProperties");
        pfn_get_props(impl->vkctx->phys_dev, &props);
        std::cerr << std::format(
            "[vulkan] device[{}]='{}' isolated compute_qf={} push_desc={} video_maint1={} gpu_ts={} scene_det={} hdr_pq={} sharp_chroma={} sharpen={:.2f}\n",
            resolved_dev_idx, props.deviceName, impl->compute_qf_idx,
            impl->use_push_descriptors ? "yes" : "no",
            impl->compute_has_video_maint1 ? "yes" : "no",
            impl->use_gpu_timestamps ? "yes" : "no",
            impl->scene_detect_active ? "yes" : "no",
            impl->hdr_pq ? "yes" : "no",
            cfg.sharp_chroma ? "yes" : "no",
            cfg.sharpen);
    }

    return vc;
}

std::expected<void, std::string> VulkanCompute::configure_output(uint32_t width, uint32_t height) {
    width &= ~1u;
    height &= ~1u;
    if (width == 0 || height == 0) {
        return std::unexpected("Output dimensions must be non-zero even integers");
    }
    if (impl_->hw_frames_ref && impl_->out_width == width && impl_->out_height == height) {
        return {};
    }

    impl_->clear_caches();
    av_buffer_unref(&impl_->hw_frames_ref);

    AVBufferRef *fref = av_hwframe_ctx_alloc(impl_->hw_device_ref);
    if (!fref) return std::unexpected("av_hwframe_ctx_alloc failed");

    auto *fc = reinterpret_cast<AVHWFramesContext *>(fref->data);
    auto *vkfc = reinterpret_cast<AVVulkanFramesContext *>(fc->hwctx);
    fc->format = AV_PIX_FMT_VULKAN;
    fc->sw_format = (impl_->cfg.pixfmt == PixelFormat::P010) ? AV_PIX_FMT_P010LE : AV_PIX_FMT_NV12;
    fc->width = static_cast<int>(width);
    fc->height = static_cast<int>(height);
    fc->initial_pool_size = static_cast<int>(impl_->cfg.queue_size) + impl_->cfg.async_depth + 6;
    vkfc->usage = static_cast<VkImageUsageFlagBits>(
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
        VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR);

    int err = av_hwframe_ctx_init(fref);
    if (err < 0) {
        av_buffer_unref(&fref);
        char buf[128];
        av_strerror(err, buf, sizeof(buf));
        return std::unexpected(std::format("av_hwframe_ctx_init({}x{}) failed: {}", width, height, buf));
    }

    impl_->hw_frames_ref = fref;
    impl_->out_width = width;
    impl_->out_height = height;

    // Precompute static color-space/range affine matrix & output extent once
    const bool use_bt2020 = (impl_->cfg.color_space == ColorSpace::Bt2020) || impl_->hdr_pq;
    const float kr = use_bt2020 ? 0.2627f : 0.2126f;
    const float kb = use_bt2020 ? 0.0593f : 0.0722f;
    const float kg = 1.0f - kr - kb;

    const bool is_p010 = (impl_->cfg.pixfmt == PixelFormat::P010);
    const bool is_limited = (impl_->cfg.color_range == ColorRange::Limited) || impl_->hdr_pq;
    const float y_scale  = is_limited ? (is_p010 ? (876.0f / 1023.0f) : (219.0f / 255.0f)) : 1.0f;
    const float y_offset = is_limited ? (is_p010 ? (64.0f / 1023.0f)  : (16.0f / 255.0f))  : 0.0f;
    const float c_scale  = is_limited ? (is_p010 ? (896.0f / 1023.0f) : (224.0f / 255.0f)) : 1.0f;
    const float c_offset = is_p010 ? (512.0f / 1023.0f) : (128.0f / 255.0f);
    const float cb_norm  = c_scale / (2.0f * (1.0f - kb));
    const float cr_norm  = c_scale / (2.0f * (1.0f - kr));

    PushConstants &bpc = impl_->base_pc;
    bpc = {};
    bpc.yCoeffs[0]  = kr * y_scale;
    bpc.yCoeffs[1]  = kg * y_scale;
    bpc.yCoeffs[2]  = kb * y_scale;
    bpc.yCoeffs[3]  = y_offset;
    bpc.cbCoeffs[0] = -kr * cb_norm;
    bpc.cbCoeffs[1] = -kg * cb_norm;
    bpc.cbCoeffs[2] = (1.0f - kb) * cb_norm;
    bpc.cbCoeffs[3] = c_offset;
    bpc.crCoeffs[0] = (1.0f - kr) * cr_norm;
    bpc.crCoeffs[1] = -kg * cr_norm;
    bpc.crCoeffs[2] = -kb * cr_norm;
    bpc.crCoeffs[3] = c_offset;
    bpc.dstExtent[0] = width;
    bpc.dstExtent[1] = height;
    return {};
}

std::expected<VulkanCompute::SubmittedFrame, std::string> VulkanCompute::submit_frame(const KmsFrame &kf) {
    if (!impl_->hw_frames_ref) return std::unexpected("VulkanCompute output not configured");

    ++impl_->frame_seq;
    if ((impl_->frame_seq % 60) == 0) {
        impl_->evict_stale_src_surfaces();
    }

    // LIFO pool probing using reusable empty AVFrame shells to avoid malloc/free thrashing
    size_t nb_busy = 0;
    AVFrame *dst_frame = nullptr;

    for (size_t attempt = 0; attempt < impl_->probe_shells.size(); ++attempt) {
        if (!impl_->probe_shells[attempt]) {
            impl_->probe_shells[attempt] = av_frame_alloc();
            if (!impl_->probe_shells[attempt]) break;
        }
        AVFrame *cand = impl_->probe_shells[attempt];
        int err = av_hwframe_get_buffer(impl_->hw_frames_ref, cand, 0);
        if (err < 0) {
            if (attempt == 0) {
                char buf[128];
                av_strerror(err, buf, sizeof(buf));
                return std::unexpected(std::format("av_hwframe_get_buffer failed: {}", buf));
            }
            break;
        }
        auto *vkf_cand = reinterpret_cast<AVVkFrame *>(cand->data[0]);
        uint64_t cur_val = 0;
        if (!impl_->pfn_ff_get_sem_val ||
            (impl_->pfn_ff_get_sem_val(impl_->vkctx->act_dev, vkf_cand->sem[0], &cur_val) == VK_SUCCESS &&
             cur_val >= vkf_cand->sem_value[0])) {
            dst_frame = cand;
            impl_->probe_shells[attempt] = nullptr;
            break;
        }
        nb_busy = attempt + 1;
    }

    if (!dst_frame && nb_busy > 0) {
        --nb_busy;
        dst_frame = impl_->probe_shells[nb_busy];
        impl_->probe_shells[nb_busy] = nullptr;
        auto *vkf_wait = reinterpret_cast<AVVkFrame *>(dst_frame->data[0]);
        if (impl_->pfn_ff_wait_sems) {
            VkSemaphoreWaitInfo swi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1,
                                    &vkf_wait->sem[0], &vkf_wait->sem_value[0]};
            impl_->pfn_ff_wait_sems(impl_->vkctx->act_dev, &swi, UINT64_MAX);
        }
    }
    for (size_t i = 0; i < nb_busy; ++i) {
        if (impl_->probe_shells[i]) av_frame_unref(impl_->probe_shells[i]);
    }
    if (!dst_frame) return std::unexpected("Failed to acquire AVVkFrame from pool");

    auto *vkf = reinterpret_cast<AVVkFrame *>(dst_frame->data[0]);
    auto dst_alias_res = impl_->get_or_create_dst_alias(vkf);
    if (!dst_alias_res) {
        av_frame_free(&dst_frame);
        return std::unexpected(dst_alias_res.error());
    }
    CachedDstAlias *dst_alias = *dst_alias_res;

    auto src_res = impl_->get_or_import_surface(kf.primary);
    if (!src_res) {
        av_frame_free(&dst_frame);
        return std::unexpected(src_res.error());
    }
    const SrcBinding src = *src_res;

    SrcBinding cur_img{impl_->dummy_cursor.image, impl_->dummy_cursor.view, VK_NULL_HANDLE, false};
    bool has_cursor = false;
    if (kf.cursor.visible && kf.cursor.surface.num_planes > 0 &&
        kf.cursor.width > 0 && kf.cursor.height > 0) {
        auto cur_res = impl_->get_or_import_surface(kf.cursor.surface);
        if (cur_res) {
            cur_img = *cur_res;
            has_cursor = true;
        }
    }

    const float crop_x = kf.crop.valid() ? static_cast<float>(kf.crop.x)
                       : (kf.plane_src.valid() ? static_cast<float>(kf.plane_src.x) : 0.0f);
    const float crop_y = kf.crop.valid() ? static_cast<float>(kf.crop.y)
                       : (kf.plane_src.valid() ? static_cast<float>(kf.plane_src.y) : 0.0f);
    const float crop_w = kf.crop.valid() ? static_cast<float>(kf.crop.width)
                       : (kf.plane_src.valid() ? static_cast<float>(kf.plane_src.width)
                                               : static_cast<float>(kf.primary.width));
    const float crop_h = kf.crop.valid() ? static_cast<float>(kf.crop.height)
                       : (kf.plane_src.valid() ? static_cast<float>(kf.plane_src.height)
                                               : static_cast<float>(kf.primary.height));

    const bool exact_1to1 =
        (static_cast<uint32_t>(crop_w) == impl_->out_width) &&
        (static_cast<uint32_t>(crop_h) == impl_->out_height);

    const size_t nslots = impl_->slots.size();
    uint32_t slot_idx = static_cast<uint32_t>(impl_->slot_cursor);
    for (size_t probe = 0; probe < nslots; ++probe) {
        const uint32_t cand = static_cast<uint32_t>((impl_->slot_cursor + probe) % nslots);
        if (!impl_->slots[cand].in_use.load(std::memory_order_acquire)) {
            slot_idx = cand;
            break;
        }
    }
    while (impl_->slots[slot_idx].in_use.load(std::memory_order_acquire)) {
        impl_->slots[slot_idx].in_use.wait(true, std::memory_order_acquire);
    }
    impl_->slot_cursor = (slot_idx + 1) % nslots;
    CmdSlot &sl = impl_->slots[slot_idx];

    const bool use_crtc_lut = impl_->hdr_pq && kf.crtc_color && kf.crtc_color->has_gamma;
    if (use_crtc_lut) {
        if (auto lut_res = impl_->sync_crtc_color(sl, *kf.crtc_color); !lut_res) {
            av_frame_free(&dst_frame);
            return std::unexpected(lut_res.error());
        }
    }

    uint32_t src_mode = 0u;
    VkImageView active_src_view = src.view;
    if (impl_->hdr_pq) {
        // In HDR10 PQ mode:
        //   - When CRTC GAMMA_LUT is active (e.g. KWin 6.2+ gamma-2.2 -> PQ offloading):
        //     - src_mode=4: Fast LDS mono 1D LUT (direct index, bit-exact on 10-bit 1:1, 0 TMU ops)
        //     - src_mode=5: Fast LDS RGB 1D LUT (direct index, bit-exact on 10-bit 1:1 Night Light/ICC)
        //     - src_mode=6: Fast LDS mono 1D LUT (linear interp, 8-bit or downscale without CAS)
        //     - src_mode=3: Exact sampler2D DEGAMMA_LUT -> 3x3 CTM -> GAMMA_LUT fallback
        //   - src_mode=1: FP16 linear scRGB without CRTC GAMMA_LUT -> BT.2020 + ST.2084 PQ
        //   - src_mode=2: Direct-scanout 10-bit PQ without CRTC GAMMA_LUT -> passthrough + nit cursor
        if (use_crtc_lut) {
            const bool is_10bit = is_10bit_unorm_fourcc(kf.primary.drm_fourcc);
            const bool cas_active = (!exact_1to1 && impl_->cfg.sharpen > 0.001f);
            if (impl_->crtc_fast_lut_kind == CrtcFastLutKind::Mono) {
                if (exact_1to1 && is_10bit) {
                    src_mode = 4u;
                } else if (!src.is_linear_fp16 && !cas_active) {
                    src_mode = 6u;
                } else {
                    src_mode = 3u;
                }
            } else if (impl_->crtc_fast_lut_kind == CrtcFastLutKind::Rgb && exact_1to1 && is_10bit) {
                src_mode = 5u;
            } else {
                src_mode = 3u;
            }
        } else {
            // FP16 linear scRGB -> mode 1; 10-bit direct-scanout PQ -> mode 2; 8-bit SDR forced to PQ -> mode 0
            src_mode = src.is_linear_fp16 ? 1u
                     : (is_10bit_unorm_fourcc(kf.primary.drm_fourcc) ? 2u : 0u);
        }
        active_src_view = src.view;
    } else {
        // Use hardware _SRGB texture view for free exact sRGB->linear decoding whenever
        // scaling (true linear-light filtering) or gamut-converting 8-bit inputs.
        const bool want_srgb_view = !src.is_linear_fp16 &&
                                    src.srgb_view != VK_NULL_HANDLE &&
                                    (!exact_1to1 || impl_->convert_gamut);
        const bool src_linear = src.is_linear_fp16 || want_srgb_view;
        src_mode = src_linear ? 1u : 0u;
        active_src_view = want_srgb_view ? src.srgb_view : src.view;
    }

    auto pipe_res = impl_->get_or_create_pipeline(exact_1to1, has_cursor, src_mode);
    if (!pipe_res) {
        av_frame_free(&dst_frame);
        return std::unexpected(pipe_res.error());
    }
    VkPipeline pipe = *pipe_res;
    sl.submit_t0 = std::chrono::steady_clock::now();

    impl_->pfn_reset_cp(impl_->compute_dev, sl.pool, 0);
    impl_->pfn_reset_fences(impl_->compute_dev, 1, &sl.fence);

    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                  VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    if (impl_->pfn_begin_cb(sl.cmd, &cbbi) != VK_SUCCESS) {
        av_frame_free(&dst_frame);
        return std::unexpected("vkBeginCommandBuffer failed");
    }

    int sync_fd = -1;
#ifdef DMA_BUF_IOCTL_EXPORT_SYNC_FILE
    if (kf.primary.planes[0].fd >= 0) {
        dma_buf_export_sync_file ex{DMA_BUF_SYNC_READ, -1};
        if (::ioctl(kf.primary.planes[0].fd, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &ex) == 0 && ex.fd >= 0) {
            pollfd pfd{ex.fd, POLLIN, 0};
            if (::poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN) != 0) {
                ::close(ex.fd);
            } else {
                sync_fd = ex.fd;
            }
        }
    }
#endif

    bool has_ext_sem = false;
    if (sync_fd >= 0) {
        VkImportSemaphoreFdInfoKHR isfi{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR, nullptr,
                                        sl.ext_wait_sem, VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
                                        VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT, sync_fd};
        if (impl_->pfn_import_sem_fd(impl_->compute_dev, &isfi) == VK_SUCCESS) {
            has_ext_sem = true;
        } else {
            ::close(sync_fd);
        }
    }

    constexpr VkDeviceSize kSceneBytes = SceneStats::kU32Count * sizeof(uint32_t);
    VkDescriptorImageInfo src_di{impl_->linear_sampler, active_src_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo cur_di{impl_->linear_sampler, cur_img.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo y_di{VK_NULL_HANDLE, dst_alias->y_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo uv_di{VK_NULL_HANDLE, dst_alias->uv_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo scene_bi{sl.scene_dev_buf, 0, kSceneBytes};
    VkDescriptorImageInfo degamma_di{impl_->linear_sampler, impl_->crtc_degamma_tex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo gamma_di{impl_->linear_sampler, impl_->crtc_gamma_tex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorBufferInfo crtc_bi{impl_->crtc_ubo_buf, 0, sizeof(CrtcColorUboData)};

    VkDescriptorSet ds = impl_->use_push_descriptors ? VK_NULL_HANDLE : sl.desc_set;
    std::array<VkWriteDescriptorSet, 8> writes{};
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &src_di, nullptr, nullptr};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &cur_di, nullptr, nullptr};
    writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &y_di, nullptr, nullptr};
    writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &uv_di, nullptr, nullptr};
    writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &scene_bi, nullptr};
    writes[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &degamma_di, nullptr, nullptr};
    writes[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &gamma_di, nullptr, nullptr};
    writes[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 7, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &crtc_bi, nullptr};
    if (!impl_->use_push_descriptors) {
        impl_->pfn_update_ds(impl_->compute_dev, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }

    if (impl_->scene_detect_active && sl.scene_dev_buf != VK_NULL_HANDLE) {
        impl_->pfn_cmd_fill_buf(sl.cmd, sl.scene_dev_buf, 0, kSceneBytes, 0u);
    }

    std::array<VkImageMemoryBarrier2, 3> pre_barriers{};
    uint32_t nb_pre = 0;
    {
        auto &b = pre_barriers[nb_pre++];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        b.dstQueueFamilyIndex = impl_->compute_qf_idx;
        b.image = src.image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    if (has_cursor) {
        auto &b = pre_barriers[nb_pre++];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        b.dstQueueFamilyIndex = impl_->compute_qf_idx;
        b.image = cur_img.image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    {
        // Always discard previous dst contents (shader overwrites 100% of Y and UV pixels):
        // satisfies queue-family re-entry after EXTERNAL release and allows DCC/CCS fast discard.
        auto &b = pre_barriers[nb_pre++];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        b.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
        b.srcAccessMask = 0;
        b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = dst_alias->image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }

    VkBufferMemoryBarrier2 pre_scene_bar{};
    uint32_t nb_pre_buf = 0;
    if (impl_->scene_detect_active && sl.scene_dev_buf != VK_NULL_HANDLE) {
        pre_scene_bar.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        pre_scene_bar.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        pre_scene_bar.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        pre_scene_bar.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        pre_scene_bar.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        pre_scene_bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre_scene_bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre_scene_bar.buffer = sl.scene_dev_buf;
        pre_scene_bar.offset = 0;
        pre_scene_bar.size = kSceneBytes;
        nb_pre_buf = 1;
    }

    VkDependencyInfo dep_pre{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr,
                             nb_pre_buf, nb_pre_buf ? &pre_scene_bar : nullptr,
                             nb_pre, pre_barriers.data()};
    impl_->pfn_cmd_barrier2(sl.cmd, &dep_pre);

    impl_->pfn_cmd_bind_pipe(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    if (impl_->use_push_descriptors) {
        impl_->pfn_cmd_push_desc(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_layout, 0,
                                 static_cast<uint32_t>(writes.size()), writes.data());
    } else {
        impl_->pfn_cmd_bind_ds(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipe_layout, 0, 1, &sl.desc_set, 0, nullptr);
    }

    const float inv_src_w = 1.0f / static_cast<float>(kf.primary.width);
    const float inv_src_h = 1.0f / static_cast<float>(kf.primary.height);
    const float step_x = crop_w / static_cast<float>(impl_->out_width);
    const float step_y = crop_h / static_cast<float>(impl_->out_height);

    PushConstants pc = impl_->base_pc;
    if (has_cursor) {
        const float cw = static_cast<float>(kf.cursor.width);
        const float ch = static_cast<float>(kf.cursor.height);
        pc.cursorRect[0] = static_cast<float>(kf.cursor.x);
        pc.cursorRect[1] = static_cast<float>(kf.cursor.y);
        pc.cursorRect[2] = cw;
        pc.cursorRect[3] = ch;
        pc.invCursorSize[0] = 1.0f / cw;
        pc.invCursorSize[1] = 1.0f / ch;
    }
    pc.srcOffset[0] = crop_x;
    pc.srcOffset[1] = crop_y;
    pc.srcStepPx[0] = step_x;
    pc.srcStepPx[1] = step_y;
    pc.srcBasePx[0] = crop_x + 0.5f * step_x;
    pc.srcBasePx[1] = crop_y + 0.5f * step_y;
    pc.invSrcSize[0] = inv_src_w;
    pc.invSrcSize[1] = inv_src_h;
    impl_->pfn_cmd_push(sl.cmd, impl_->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

    if (impl_->use_gpu_timestamps && sl.ts_pool != VK_NULL_HANDLE) {
        impl_->pfn_cmd_reset_query_pool(sl.cmd, sl.ts_pool, 0, 2);
        impl_->pfn_cmd_write_ts2(sl.cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, sl.ts_pool, 0);
    }

    // Workgroup is 16x16 threads, each covering 2x2 luma = 32x32 pixels per workgroup
    impl_->pfn_cmd_dispatch(sl.cmd, (impl_->out_width + 31u) / 32u, (impl_->out_height + 31u) / 32u, 1);

    if (impl_->use_gpu_timestamps && sl.ts_pool != VK_NULL_HANDLE) {
        impl_->pfn_cmd_write_ts2(sl.cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, sl.ts_pool, 1);
    }

    std::array<VkImageMemoryBarrier2, 3> post_barriers{};
    uint32_t nb_post = 0;
    {
        auto &b = post_barriers[nb_post++];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = impl_->compute_qf_idx;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        b.image = dst_alias->image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    {
        // Read-only sampled source: srcAccessMask = 0 avoids unnecessary writeback cache flushes
        auto &b = post_barriers[nb_post++];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b.srcAccessMask = 0;
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = impl_->compute_qf_idx;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        b.image = src.image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    if (has_cursor) {
        auto &b = post_barriers[nb_post++];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b.srcAccessMask = 0;
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = impl_->compute_qf_idx;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        b.image = cur_img.image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    VkBufferMemoryBarrier2 post_scene_bar{};
    uint32_t nb_post_buf = 0;
    if (impl_->scene_detect_active && sl.scene_dev_buf != VK_NULL_HANDLE) {
        post_scene_bar.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        post_scene_bar.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        post_scene_bar.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        post_scene_bar.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        post_scene_bar.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        post_scene_bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post_scene_bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post_scene_bar.buffer = sl.scene_dev_buf;
        post_scene_bar.offset = 0;
        post_scene_bar.size = kSceneBytes;
        nb_post_buf = 1;
    }
    VkDependencyInfo dep_post{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr,
                              nb_post_buf, nb_post_buf ? &post_scene_bar : nullptr,
                              nb_post, post_barriers.data()};
    impl_->pfn_cmd_barrier2(sl.cmd, &dep_post);

    if (impl_->scene_detect_active && sl.scene_dev_buf != VK_NULL_HANDLE && sl.scene_buf != VK_NULL_HANDLE) {
        VkBufferCopy region{0, 0, kSceneBytes};
        impl_->pfn_cmd_copy_buf(sl.cmd, sl.scene_dev_buf, sl.scene_buf, 1, &region);
        VkBufferMemoryBarrier2 host_bar{
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            sl.scene_buf, 0, kSceneBytes};
        VkDependencyInfo dep_host{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 1, &host_bar, 0, nullptr};
        impl_->pfn_cmd_barrier2(sl.cmd, &dep_host);
    }

    if (impl_->pfn_end_cb(sl.cmd) != VK_SUCCESS) {
        av_frame_free(&dst_frame);
        return std::unexpected("vkEndCommandBuffer failed");
    }

    VkSemaphoreSubmitInfo wait_ext{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                                   sl.ext_wait_sem, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0};
    VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, sl.cmd, 0};
    VkSubmitInfo2 si2{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0,
                      has_ext_sem ? 1u : 0u, has_ext_sem ? &wait_ext : nullptr,
                      1, &cbsi, 0, nullptr};

    if (impl_->pfn_queue_submit2(impl_->compute_queue, 1, &si2, sl.fence) != VK_SUCCESS) {
        av_frame_free(&dst_frame);
        return std::unexpected("vkQueueSubmit2 failed for compute color conversion");
    }

    sl.in_use.store(true, std::memory_order_release);

    // Inform FFmpeg that compute_dev left the aliased AVVkFrame in VK_IMAGE_LAYOUT_GENERAL
    // so FFmpeg never transitions from VK_IMAGE_LAYOUT_UNDEFINED (which could discard contents
    // on drivers with compression like ANV CCS / NVIDIA DCC) or stale VIDEO_ENCODE_SRC_KHR.
    vkf->layout[0] = VK_IMAGE_LAYOUT_GENERAL;
    vkf->access[0] = 0;

    const bool use_bt2020 = (impl_->cfg.color_space == ColorSpace::Bt2020) || impl_->hdr_pq;
    dst_frame->color_range = (impl_->cfg.color_range == ColorRange::Full && !impl_->hdr_pq)
        ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
    dst_frame->colorspace = use_bt2020 ? AVCOL_SPC_BT2020_NCL : AVCOL_SPC_BT709;
    dst_frame->color_primaries = use_bt2020 ? AVCOL_PRI_BT2020 : AVCOL_PRI_BT709;
    dst_frame->color_trc = impl_->hdr_pq
        ? AVCOL_TRC_SMPTE2084
        : (use_bt2020 ? AVCOL_TRC_BT2020_10 : AVCOL_TRC_BT709);
    dst_frame->chroma_location = AVCHROMA_LOC_LEFT;

    return SubmittedFrame{dst_frame, slot_idx};
}

void VulkanCompute::wait_slot(uint32_t slot_idx, SceneStats *scene_out) noexcept {
    if (!impl_ || slot_idx >= impl_->slots.size()) return;
    CmdSlot &sl = impl_->slots[slot_idx];
    if (!sl.in_use.load(std::memory_order_acquire)) return;
    impl_->pfn_wait_fences(impl_->compute_dev, 1, &sl.fence, VK_TRUE, UINT64_MAX);

    if (scene_out) {
        if (impl_->scene_detect_active && sl.scene_ptr && impl_->out_width >= 2u && impl_->out_height >= 2u) {
            constexpr size_t kOffHistY  = SceneStats::kGridCells;
            constexpr size_t kOffHistCb = kOffHistY + SceneStats::kHistBins;
            constexpr size_t kOffHistCr = kOffHistCb + SceneStats::kChromaBins;
            std::memcpy(scene_out->grid.data(), sl.scene_ptr,
                        SceneStats::kGridCells * sizeof(uint32_t));
            std::memcpy(scene_out->hist.data(), sl.scene_ptr + kOffHistY,
                        SceneStats::kHistBins * sizeof(uint32_t));
            std::memcpy(scene_out->hist_cb.data(), sl.scene_ptr + kOffHistCb,
                        SceneStats::kChromaBins * sizeof(uint32_t));
            std::memcpy(scene_out->hist_cr.data(), sl.scene_ptr + kOffHistCr,
                        SceneStats::kChromaBins * sizeof(uint32_t));
            // Exact tile count emitted by lane 0 of each 32x32 workgroup (zero GPU totalBlocks atomic)
            scene_out->total_blocks = ((impl_->out_width + 31u) / 32u) * ((impl_->out_height + 31u) / 32u);
            scene_out->valid = (scene_out->total_blocks > 0u);
        } else {
            scene_out->valid = false;
            scene_out->total_blocks = 0;
        }
    }

    uint64_t comp_ns = 0;
    bool got_gpu_ts = false;
    if (impl_->use_gpu_timestamps && sl.ts_pool != VK_NULL_HANDLE) {
        uint64_t ts[2]{0, 0};
        if (impl_->pfn_get_query_results(impl_->compute_dev, sl.ts_pool, 0, 2,
                                         sizeof(ts), ts, sizeof(uint64_t),
                                         VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            const uint64_t delta = (ts[1] - ts[0]) & impl_->timestamp_mask;
            comp_ns = static_cast<uint64_t>(static_cast<double>(delta) * impl_->timestamp_period_ns);
            got_gpu_ts = true;
        }
    }
    if (!got_gpu_ts) {
        const auto t1 = std::chrono::steady_clock::now();
        comp_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - sl.submit_t0).count());
    }

    impl_->stat_frames_processed.fetch_add(1, std::memory_order_relaxed);
    impl_->stat_total_compute_ns.fetch_add(comp_ns, std::memory_order_relaxed);
    sl.in_use.store(false, std::memory_order_release);
    sl.in_use.notify_one();
}

std::expected<AVFrame *, std::string> VulkanCompute::process_frame(const KmsFrame &kf, SceneStats *scene_out) {
    auto res = submit_frame(kf);
    if (!res) return std::unexpected(res.error());
    wait_slot(res->slot_idx, scene_out);
    return res->frame;
}

bool VulkanCompute::scene_detect_enabled() const noexcept {
    return impl_ && impl_->scene_detect_active;
}

bool VulkanCompute::hdr_pq_enabled() const noexcept {
    return impl_ && impl_->hdr_pq;
}

AVBufferRef *VulkanCompute::hw_device_ref() const noexcept { return impl_->hw_device_ref; }
AVBufferRef *VulkanCompute::hw_frames_ref() const noexcept { return impl_->hw_frames_ref; }
uint32_t VulkanCompute::output_width() const noexcept { return impl_->out_width; }
uint32_t VulkanCompute::output_height() const noexcept { return impl_->out_height; }
ComputeStats VulkanCompute::stats() const noexcept {
    return {
        impl_->stat_frames_processed.load(std::memory_order_relaxed),
        impl_->stat_total_compute_ns.load(std::memory_order_relaxed),
    };
}

std::expected<VulkanCompute::TestDmaBuf, std::string> VulkanCompute::create_test_dmabuf(
    uint32_t width, uint32_t height, uint32_t frame_idx, bool is_cursor, bool is_fp16, bool is_rgb10, uint32_t scene_id) {
    const VkFormat test_fmt = is_fp16 ? VK_FORMAT_R16G16B16A16_SFLOAT
                            : (is_rgb10 ? VK_FORMAT_A2R10G10B10_UNORM_PACK32 : VK_FORMAT_B8G8R8A8_UNORM);
    VkDrmFormatModifierPropertiesListEXT mod_list{VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT, nullptr, 0, nullptr};
    VkFormatProperties2 fp2{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, &mod_list, {}};
    impl_->pfn_get_fmt_props2(impl_->vkctx->phys_dev, test_fmt, &fp2);
    std::vector<VkDrmFormatModifierPropertiesEXT> mods(mod_list.drmFormatModifierCount);
    if (!mods.empty()) {
        mod_list.pDrmFormatModifierProperties = mods.data();
        impl_->pfn_get_fmt_props2(impl_->vkctx->phys_dev, test_fmt, &fp2);
    }
    uint64_t mod = DRM_FORMAT_MOD_LINEAR;
    for (const auto &m : mods) {
        if (m.drmFormatModifier != DRM_FORMAT_MOD_LINEAR &&
            (m.drmFormatModifierTilingFeatures & (VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT)) ==
            (VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT)) {
            mod = m.drmFormatModifier;
            break;
        }
    }

    VkImageDrmFormatModifierListCreateInfoEXT mod_ci{VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT, nullptr, 1, &mod};
    VkExternalMemoryImageCreateInfo ext_img{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, &mod_ci,
                                            VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.pNext = &ext_img;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = test_fmt;
    ici.extent = {width, height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    TestDmaBuf out{};
    out.width = width;
    out.height = height;
    out.modifier = mod;

    if (impl_->pfn_create_image(impl_->compute_dev, &ici, nullptr, &out.img) != VK_SUCCESS) {
        return std::unexpected("create_test_dmabuf: vkCreateImage failed");
    }

    VkImageMemoryRequirementsInfo2 rinfo{VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2, nullptr, out.img};
    VkMemoryRequirements2 mreq{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, nullptr, {}};
    impl_->pfn_get_img_mem_req2(impl_->compute_dev, &rinfo, &mreq);

    int midx = impl_->find_memory_type(mreq.memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (midx < 0) midx = impl_->find_memory_type(mreq.memoryRequirements.memoryTypeBits, 0);
    if (midx < 0) {
        destroy_test_dmabuf(out);
        return std::unexpected("create_test_dmabuf: no compatible device memory type");
    }

    VkMemoryDedicatedAllocateInfo ded_ai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, nullptr, out.img, VK_NULL_HANDLE};
    VkExportMemoryAllocateInfo exp_ai{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, &ded_ai,
                                      VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &exp_ai, mreq.memoryRequirements.size, static_cast<uint32_t>(midx)};
    if (impl_->pfn_alloc_mem(impl_->compute_dev, &mai, nullptr, &out.mem) != VK_SUCCESS) {
        destroy_test_dmabuf(out);
        return std::unexpected("create_test_dmabuf: vkAllocateMemory failed");
    }

    VkBindImageMemoryInfo bimi{VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO, nullptr, out.img, out.mem, 0};
    if (impl_->pfn_bind_image_mem2(impl_->compute_dev, 1, &bimi) != VK_SUCCESS) {
        destroy_test_dmabuf(out);
        return std::unexpected("create_test_dmabuf: vkBindImageMemory2 failed");
    }

    VkImageDrmFormatModifierPropertiesEXT img_mod{VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_PROPERTIES_EXT, nullptr, 0};
    if (impl_->pfn_get_img_drm_mod(impl_->compute_dev, out.img, &img_mod) == VK_SUCCESS) {
        out.modifier = img_mod.drmFormatModifier;
    }

    auto pfn_sub_layout = impl_->load_dev<PFN_vkGetImageSubresourceLayout>("vkGetImageSubresourceLayout");
    VkImageSubresource sub{VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT, 0, 0};
    VkSubresourceLayout slayout{};
    pfn_sub_layout(impl_->compute_dev, out.img, &sub, &slayout);
    out.stride = static_cast<uint32_t>(slayout.rowPitch);

    const VkDeviceSize bpp = is_fp16 ? 8u : 4u;
    const VkDeviceSize buf_bytes = static_cast<VkDeviceSize>(width) * height * bpp;
    VkBuffer st_buf = VK_NULL_HANDLE;
    VkDeviceMemory st_mem = VK_NULL_HANDLE;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, buf_bytes,
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    if (impl_->pfn_create_buf(impl_->compute_dev, &bci, nullptr, &st_buf) != VK_SUCCESS) {
        destroy_test_dmabuf(out);
        return std::unexpected("create_test_dmabuf: staging vkCreateBuffer failed");
    }
    VkMemoryRequirements sreq{};
    impl_->pfn_get_buf_mem_req(impl_->compute_dev, st_buf, &sreq);
    int smidx = impl_->find_memory_type(sreq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (smidx < 0) {
        impl_->pfn_destroy_buf(impl_->compute_dev, st_buf, nullptr);
        destroy_test_dmabuf(out);
        return std::unexpected("create_test_dmabuf: no host-coherent memory type");
    }
    VkMemoryAllocateInfo smai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, sreq.size, static_cast<uint32_t>(smidx)};
    void *mapped = nullptr;
    if (impl_->pfn_alloc_mem(impl_->compute_dev, &smai, nullptr, &st_mem) != VK_SUCCESS ||
        impl_->pfn_bind_buf_mem(impl_->compute_dev, st_buf, st_mem, 0) != VK_SUCCESS ||
        impl_->pfn_map_mem(impl_->compute_dev, st_mem, 0, buf_bytes, 0, &mapped) != VK_SUCCESS) {
        if (st_buf) impl_->pfn_destroy_buf(impl_->compute_dev, st_buf, nullptr);
        if (st_mem) impl_->pfn_free_mem(impl_->compute_dev, st_mem, nullptr);
        destroy_test_dmabuf(out);
        return std::unexpected("create_test_dmabuf: failed to map staging buffer");
    }

    if (is_fp16) {
        // Fill linear scRGB FP16 pattern: R=0.5 (0x3800), G=0.25 (0x3400), B=0.125 (0x3000), A=1.0 (0x3C00)
        auto *px16 = static_cast<uint16_t *>(mapped);
        const uint16_t r_hi = 0x3C00u;  // 1.0 linear
        const uint16_t r_lo = 0x3400u;  // 0.25 linear
        const uint16_t g_v = 0x3400u;   // 0.25 linear
        const uint16_t b_v = 0x3000u;   // 0.125 linear
        const uint16_t a_v = 0x3C00u;   // 1.0
        const uint32_t bar_x = (frame_idx * 37u) % width;
        for (uint32_t y = 0; y < height; ++y) {
            for (uint32_t x = 0; x < width; ++x) {
                const size_t idx = (static_cast<size_t>(y) * width + x) * 4;
                px16[idx + 0] = (x >= bar_x && x < bar_x + 64) ? r_hi : r_lo;
                px16[idx + 1] = g_v;
                px16[idx + 2] = b_v;
                px16[idx + 3] = a_v;
            }
        }
    } else if (is_rgb10) {
        // Fill 10-bit A2R10G10B10 PQ-encoded BT.2020 test pattern (~500 nits highlights, ~100 nits midtones)
        auto *px = static_cast<uint32_t *>(mapped);
        const uint32_t bar_x = (frame_idx * 37u) % width;
        for (uint32_t y = 0; y < height; ++y) {
            for (uint32_t x = 0; x < width; ++x) {
                const bool in_bar = (x >= bar_x && x < bar_x + 64);
                const uint32_t r10 = in_bar ? 760u : static_cast<uint32_t>(180u + (x * 420u) / width);
                const uint32_t g10 = static_cast<uint32_t>(160u + (y * 400u) / height);
                const uint32_t b10 = 320u;
                px[static_cast<size_t>(y) * width + x] = (3u << 30) | ((r10 & 1023u) << 20) | ((g10 & 1023u) << 10) | (b10 & 1023u);
            }
        }
    } else {
        auto *px = static_cast<uint32_t *>(mapped);
        for (uint32_t y = 0; y < height; ++y) {
            for (uint32_t x = 0; x < width; ++x) {
                if (is_cursor) {
                    bool arrow = (x < 16 && y < 16 && x <= y);
                    px[static_cast<size_t>(y) * width + x] = arrow ? 0xFFFFFFFFu : 0x00000000u;
                } else if ((scene_id & 1u) != 0u) {
                    // Distinct bright/inverted scene for scene-cut detection tests
                    const uint32_t bar_x = (frame_idx * 37u) % width;
                    uint8_t r = (x >= bar_x && x < bar_x + 64) ? 20u : static_cast<uint8_t>(255u - (y * 120u) / height);
                    uint8_t g = static_cast<uint8_t>(220u - (x * 100u) / width);
                    uint8_t b = 240u;
                    px[static_cast<size_t>(y) * width + x] = (0xFFu << 24) | (r << 16) | (g << 8) | b;
                } else {
                    const uint32_t bar_x = (frame_idx * 37u) % width;
                    uint8_t r = (x >= bar_x && x < bar_x + 64) ? 240u : static_cast<uint8_t>((x * 255u) / width);
                    uint8_t g = static_cast<uint8_t>((y * 255u) / height);
                    px[static_cast<size_t>(y) * width + x] = (0xFFu << 24) | (r << 16) | (g << 8) | 128u;
                }
            }
        }
    }
    impl_->pfn_unmap_mem(impl_->compute_dev, st_mem);

    CmdSlot &sl = impl_->slots[0];
    impl_->pfn_reset_cp(impl_->compute_dev, sl.pool, 0);
    impl_->pfn_reset_fences(impl_->compute_dev, 1, &sl.fence);
    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    impl_->pfn_begin_cb(sl.cmd, &cbbi);

    VkImageMemoryBarrier2 b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, nullptr, 0, 0,
                             VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                             out.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo d1{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 0, nullptr, 1, &b1};
    impl_->pfn_cmd_barrier2(sl.cmd, &d1);

    VkBufferImageCopy reg{};
    reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    reg.imageExtent = {width, height, 1};
    impl_->pfn_cmd_copy_buf_to_img(sl.cmd, st_buf, out.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);

    VkImageMemoryBarrier2 b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, nullptr,
                             VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                             impl_->compute_qf_idx, VK_QUEUE_FAMILY_EXTERNAL,
                             out.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo d2{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 0, nullptr, 1, &b2};
    impl_->pfn_cmd_barrier2(sl.cmd, &d2);
    impl_->pfn_end_cb(sl.cmd);

    VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, sl.cmd, 0};
    VkSubmitInfo2 si2{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1, &cbsi, 0, nullptr};
    VkResult up_res = impl_->pfn_queue_submit2(impl_->compute_queue, 1, &si2, sl.fence);
    if (up_res == VK_SUCCESS) {
        up_res = impl_->pfn_wait_fences(impl_->compute_dev, 1, &sl.fence, VK_TRUE, UINT64_MAX);
    }

    impl_->pfn_destroy_buf(impl_->compute_dev, st_buf, nullptr);
    impl_->pfn_free_mem(impl_->compute_dev, st_mem, nullptr);
    if (up_res != VK_SUCCESS) {
        destroy_test_dmabuf(out);
        return std::unexpected("create_test_dmabuf: upload submit/wait failed");
    }

    VkMemoryGetFdInfoKHR gfdi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR, nullptr, out.mem, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
    if (impl_->pfn_get_mem_fd(impl_->compute_dev, &gfdi, &out.fd) != VK_SUCCESS) {
        destroy_test_dmabuf(out);
        return std::unexpected("create_test_dmabuf: vkGetMemoryFdKHR failed");
    }

    struct stat st{};
    if (::fstat(out.fd, &st) == 0) out.inode_key = static_cast<uint64_t>(st.st_ino);
    return out;
}

void VulkanCompute::destroy_test_dmabuf(TestDmaBuf &buf) {
    if (buf.fd >= 0) { ::close(buf.fd); buf.fd = -1; }
    if (buf.img) { impl_->pfn_destroy_image(impl_->compute_dev, buf.img, nullptr); buf.img = VK_NULL_HANDLE; }
    if (buf.mem) { impl_->pfn_free_mem(impl_->compute_dev, buf.mem, nullptr); buf.mem = VK_NULL_HANDLE; }
}

}  // namespace vkcap
