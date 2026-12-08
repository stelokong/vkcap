#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unistd.h>
#include <vector>

namespace vkcap {

/// Shared mutex to serialize terminal status/log output across capture, encode, and replay-save threads.
inline std::mutex &stderr_mutex() noexcept {
    static std::mutex mtx;
    return mtx;
}

struct DmaBufPlane {
    int fd = -1;
    uint32_t offset = 0;
    uint32_t stride = 0;
    uint32_t size = 0;
};

struct CropRect {
    int32_t x = 0;
    int32_t y = 0;
    int32_t width = 0;
    int32_t height = 0;
    bool valid() const noexcept { return width > 0 && height > 0; }
};

struct KmsSurface {
    uint64_t inode_key = 0;       // Unique kernel dma_buf inode (fstat st_ino)
    uint32_t fb_id = 0;
    uint32_t drm_fourcc = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t drm_modifier = 0;
    bool has_modifier = false;
    bool owns_fds = true;         // False for borrowed cached FDs (e.g. cursor cache hit)
    uint32_t num_planes = 0;
    std::array<DmaBufPlane, 4> planes{};

    void close_fds() noexcept {
        if (!owns_fds) {
            for (uint32_t i = 0; i < num_planes; ++i) planes[i].fd = -1;
            return;
        }
        for (uint32_t i = 0; i < num_planes; ++i) {
            if (planes[i].fd >= 0) {
                int fd = planes[i].fd;
                // Avoid double-closing if multiple planes share the same fd
                for (uint32_t j = i; j < num_planes; ++j) {
                    if (planes[j].fd == fd) planes[j].fd = -1;
                }
                ::close(fd);
            }
        }
    }
};

struct KmsCursor {
    bool visible = false;
    int32_t x = 0;
    int32_t y = 0;
    int32_t width = 0;
    int32_t height = 0;
    KmsSurface surface{};
};

/// Decodes Linux DRM S31.32 sign-magnitude (NOT two's complement) CTM fixed-point entries.
inline double decode_drm_ctm_s31_32(uint64_t raw) noexcept {
    const bool neg = (raw & (uint64_t{1} << 63)) != 0;
    const double mag = static_cast<double>(raw & ~(uint64_t{1} << 63)) /
                       static_cast<double>(uint64_t{1} << 32);
    return neg ? -mag : mag;
}

struct CrtcColorLut {
    std::vector<uint16_t> rgba;  // Packed RGBA16_UNORM (4 * size entries: R, G, B, 0xFFFF)
    uint32_t size = 0;
    bool active() const noexcept { return size >= 2 && rgba.size() == static_cast<size_t>(size) * 4; }
};

struct CrtcColorState {
    uint64_t generation = 0;      // Incremented only when any DRM CRTC color blob ID changes
    uint64_t degamma_blob_id = 0;
    uint64_t ctm_blob_id = 0;
    uint64_t gamma_blob_id = 0;
    bool has_degamma = false;
    bool has_ctm = false;
    bool has_gamma = false;
    std::array<float, 9> ctm = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    CrtcColorLut degamma_lut{};
    CrtcColorLut gamma_lut{};

    bool any_active() const noexcept { return has_degamma || has_ctm || has_gamma; }
};

struct KmsFrame {
    KmsSurface primary{};
    CropRect plane_src{};  // Optional DRM primary plane SRC_X/Y/W/H sub-rectangle (e.g. unified multi-monitor FB)
    CropRect crop{};
    KmsCursor cursor{};
    std::shared_ptr<const CrtcColorState> crtc_color{};  // Active DRM CRTC DEGAMMA/CTM/GAMMA pipeline (if HDR)

    KmsFrame() = default;
    ~KmsFrame() {
        primary.close_fds();
        cursor.surface.close_fds();
    }
    KmsFrame(const KmsFrame &) = delete;
    KmsFrame &operator=(const KmsFrame &) = delete;
    KmsFrame(KmsFrame &&other) noexcept
        : primary(other.primary), plane_src(other.plane_src), crop(other.crop),
          cursor(other.cursor), crtc_color(std::move(other.crtc_color)) {
        for (auto &p : other.primary.planes) p.fd = -1;
        for (auto &p : other.cursor.surface.planes) p.fd = -1;
        other.primary.owns_fds = false;
        other.cursor.surface.owns_fds = false;
    }
    KmsFrame &operator=(KmsFrame &&other) noexcept {
        if (this != &other) {
            primary.close_fds();
            cursor.surface.close_fds();
            primary = other.primary;
            plane_src = other.plane_src;
            crop = other.crop;
            cursor = other.cursor;
            crtc_color = std::move(other.crtc_color);
            for (auto &p : other.primary.planes) p.fd = -1;
            for (auto &p : other.cursor.surface.planes) p.fd = -1;
            other.primary.owns_fds = false;
            other.cursor.surface.owns_fds = false;
        }
        return *this;
    }
};

struct ColorPrimaries {
    double rx = 0.0, ry = 0.0;
    double gx = 0.0, gy = 0.0;
    double bx = 0.0, by = 0.0;
    double wx = 0.0, wy = 0.0;
    bool valid = false;
};

struct HdrMetadata {
    bool active = false;         // True when DRM HDR_OUTPUT_METADATA reports ST.2084 PQ active
    bool crtc_gamma_lut_active = false;  // True when CRTC GAMMA_LUT is offloading transfer curve (e.g. KWin)
    uint8_t eotf = 0;            // 2 = HDMI_EOTF_SMPTE_ST2084 (HDR10 PQ), 3 = HLG
    bool has_primaries = false;
    double rx = 0.708, ry = 0.292;
    double gx = 0.170, gy = 0.797;
    double bx = 0.131, by = 0.046;
    double wx = 0.3127, wy = 0.3290;
    double max_display_nits = 1000.0;
    double min_display_nits = 0.0001;
    uint32_t max_cll = 1000;
    uint32_t max_fall = 400;
};

struct SceneStats {
    static constexpr size_t kGridCols = 16;
    static constexpr size_t kGridRows = 9;
    static constexpr size_t kGridCells = kGridCols * kGridRows;  // 144
    static constexpr size_t kHistBins = 64;
    static constexpr size_t kChromaBins = 16;
    static constexpr size_t kU32Count = 256;  // 1024-byte fixed GPU buffer (144 + 64 + 16 + 16 + 16 pad)

    std::array<uint32_t, kGridCells> grid{};
    std::array<uint32_t, kHistBins> hist{};
    std::array<uint32_t, kChromaBins> hist_cb{};
    std::array<uint32_t, kChromaBins> hist_cr{};
    uint32_t total_blocks = 0;
    bool valid = false;
};

struct KmsDisplayInfo {
    std::string card_path;
    std::string connector_name;
    uint32_t connector_id = 0;
    uint32_t crtc_id = 0;
    uint32_t crtc_index = 0;
    uint32_t primary_plane_id = 0;
    uint32_t cursor_plane_id = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    double refresh_hz = 60.0;
    ColorPrimaries edid_primaries{};
    HdrMetadata hdr_metadata{};
};

}  // namespace vkcap
