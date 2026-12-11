#include "kms_capture.hpp"
#include "privileges.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <format>
#include <iostream>
#include <libdrm/drm.h>
#include <libdrm/drm_fourcc.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

namespace vkcap {

namespace {

struct PlaneProps {
    uint64_t type = 0;
    uint32_t crtc_id = 0;
    uint32_t fb_id = 0;
    int32_t crtc_x = 0;
    int32_t crtc_y = 0;
    uint32_t crtc_w = 0;
    uint32_t crtc_h = 0;
    uint32_t src_x = 0;  // 16.16 fixed point
    uint32_t src_y = 0;
    uint32_t src_w = 0;
    uint32_t src_h = 0;
};

PlaneProps read_plane_props(int fd, uint32_t plane_id) {
    PlaneProps out{};
    drmModeObjectPropertiesPtr props = drmModeObjectGetProperties(fd, plane_id, DRM_MODE_OBJECT_PLANE);
    if (!props) return out;
    for (uint32_t i = 0; i < props->count_props; ++i) {
        drmModePropertyPtr p = drmModeGetProperty(fd, props->props[i]);
        if (!p) continue;
        const uint64_t v = props->prop_values[i];
        if (std::strcmp(p->name, "type") == 0) out.type = v;
        else if (std::strcmp(p->name, "CRTC_ID") == 0) out.crtc_id = static_cast<uint32_t>(v);
        else if (std::strcmp(p->name, "FB_ID") == 0) out.fb_id = static_cast<uint32_t>(v);
        else if (std::strcmp(p->name, "CRTC_X") == 0) out.crtc_x = static_cast<int32_t>(v);
        else if (std::strcmp(p->name, "CRTC_Y") == 0) out.crtc_y = static_cast<int32_t>(v);
        else if (std::strcmp(p->name, "CRTC_W") == 0) out.crtc_w = static_cast<uint32_t>(v);
        else if (std::strcmp(p->name, "CRTC_H") == 0) out.crtc_h = static_cast<uint32_t>(v);
        else if (std::strcmp(p->name, "SRC_X") == 0) out.src_x = static_cast<uint32_t>(v);
        else if (std::strcmp(p->name, "SRC_Y") == 0) out.src_y = static_cast<uint32_t>(v);
        else if (std::strcmp(p->name, "SRC_W") == 0) out.src_w = static_cast<uint32_t>(v);
        else if (std::strcmp(p->name, "SRC_H") == 0) out.src_h = static_cast<uint32_t>(v);
        drmModeFreeProperty(p);
    }
    drmModeFreeObjectProperties(props);
    return out;
}

void close_gem_handles(int drm_fd, const uint32_t handles[4]) noexcept {
    for (int i = 0; i < 4; ++i) {
        if (handles[i] == 0) continue;
        bool dup = false;
        for (int j = 0; j < i; ++j) {
            if (handles[j] == handles[i]) { dup = true; break; }
        }
        if (dup) continue;
        drm_gem_close cl{};
        cl.handle = handles[i];
        ::ioctl(drm_fd, DRM_IOCTL_GEM_CLOSE, &cl);
    }
}

// Fast zero-allocation direct-ioctl export of a DRM framebuffer to KmsSurface.
// Caller must hold ScopedCapSysAdmin for the duration of this call.
std::expected<KmsSurface, std::string> export_fb_to_surface_locked(int drm_fd, uint32_t fb_id) {
    drm_mode_fb_cmd2 fb2{};
    fb2.fb_id = fb_id;
    if (::ioctl(drm_fd, DRM_IOCTL_MODE_GETFB2, &fb2) != 0) {
        int e = errno;
        if (e == EACCES || e == EPERM) {
            return std::unexpected(
                "drmModeGetFB2 denied (CAP_SYS_ADMIN required). Run once:\n"
                "  sudo setcap cap_sys_admin=p ./build/vkcap");
        }
        return std::unexpected(std::format("DRM_IOCTL_MODE_GETFB2(fb={}) failed: {}", fb_id, std::strerror(e)));
    }

    if (fb2.handles[0] == 0) {
        return std::unexpected(
            "drmModeGetFB2 returned null GEM handle (CAP_SYS_ADMIN required). Run once:\n"
            "  sudo setcap cap_sys_admin=p ./build/vkcap");
    }

    KmsSurface surf{};
    surf.fb_id = fb_id;
    surf.drm_fourcc = fb2.pixel_format;
    surf.width = fb2.width;
    surf.height = fb2.height;
    surf.has_modifier = ((fb2.flags & DRM_MODE_FB_MODIFIERS) != 0) &&
                        (fb2.modifier[0] != DRM_FORMAT_MOD_INVALID);
    surf.drm_modifier = surf.has_modifier ? fb2.modifier[0] : DRM_FORMAT_MOD_INVALID;

    uint32_t num_planes = 0;
    for (int i = 0; i < 4; ++i) {
        if (fb2.handles[i] != 0) num_planes = static_cast<uint32_t>(i + 1);
    }
    surf.num_planes = num_planes;

    int export_err = 0;
    for (uint32_t i = 0; i < num_planes; ++i) {
        int shared_fd = -1;
        for (uint32_t j = 0; j < i; ++j) {
            if (fb2.handles[j] == fb2.handles[i]) {
                shared_fd = surf.planes[j].fd;
                break;
            }
        }
        if (shared_fd >= 0) {
            surf.planes[i].fd = shared_fd;
        } else {
            drm_prime_handle prime{};
            prime.handle = fb2.handles[i];
            prime.flags = DRM_CLOEXEC;
            prime.fd = -1;
            if (::ioctl(drm_fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime) != 0 || prime.fd < 0) {
                export_err = errno;
                break;
            }
            surf.planes[i].fd = prime.fd;
        }
        surf.planes[i].offset = fb2.offsets[i];
        surf.planes[i].stride = fb2.pitches[i];
        // Query true dma-buf BO size via lseek(SEEK_END); avoids overestimating subsampled
        // auxiliary planes (CCS/DCC metadata) as pitches[i] * fb2.height.
        const off_t bo_sz = ::lseek(surf.planes[i].fd, 0, SEEK_END);
        if (bo_sz > 0) {
            (void)::lseek(surf.planes[i].fd, 0, SEEK_SET);
            surf.planes[i].size = static_cast<uint64_t>(bo_sz);
        } else {
            surf.planes[i].size = (i == 0) ? (static_cast<uint64_t>(fb2.pitches[i]) * fb2.height) : 0u;
        }
    }

    close_gem_handles(drm_fd, fb2.handles);

    if (export_err != 0) {
        surf.close_fds();
        return std::unexpected(std::format("DRM_IOCTL_PRIME_HANDLE_TO_FD(fb={}) failed: {}",
                                           fb_id, std::strerror(export_err)));
    }

    struct stat st{};
    if (::fstat(surf.planes[0].fd, &st) == 0) {
        surf.inode_key = static_cast<uint64_t>(st.st_ino);
    } else {
        surf.inode_key = static_cast<uint64_t>(fb_id) << 32;
    }

    return surf;
}

struct ConnectorColorInfo {
    ColorPrimaries edid_primaries{};
    HdrMetadata hdr_metadata{};
};

ConnectorColorInfo read_connector_color_info(int drm_fd, uint32_t connector_id) {
    ConnectorColorInfo out{};
    drmModeObjectPropertiesPtr props = drmModeObjectGetProperties(drm_fd, connector_id, DRM_MODE_OBJECT_CONNECTOR);
    if (!props) return out;

    uint64_t edid_blob_id = 0;
    uint64_t hdr_blob_id = 0;
    for (uint32_t i = 0; i < props->count_props; ++i) {
        drmModePropertyPtr p = drmModeGetProperty(drm_fd, props->props[i]);
        if (!p) continue;
        if (std::strcmp(p->name, "EDID") == 0) {
            edid_blob_id = props->prop_values[i];
        } else if (std::strcmp(p->name, "HDR_OUTPUT_METADATA") == 0) {
            hdr_blob_id = props->prop_values[i];
        }
        drmModeFreeProperty(p);
    }
    drmModeFreeObjectProperties(props);

    if (edid_blob_id != 0) {
        drmModePropertyBlobPtr blob = drmModeGetPropertyBlob(drm_fd, static_cast<uint32_t>(edid_blob_id));
        if (blob) {
            if (blob->length >= 128 && blob->data != nullptr) {
                const auto *d = static_cast<const uint8_t *>(blob->data);
                // Verify EDID header 00 FF FF FF FF FF FF 00
                if (d[0] == 0x00 && d[1] == 0xFF && d[6] == 0xFF && d[7] == 0x00) {
                    auto &p = out.edid_primaries;
                    const uint8_t rg_lsb = d[25];
                    const uint8_t bw_lsb = d[26];
                    p.rx = static_cast<double>((static_cast<uint32_t>(d[27]) << 2) | ((rg_lsb >> 6) & 3u)) / 1024.0;
                    p.ry = static_cast<double>((static_cast<uint32_t>(d[28]) << 2) | ((rg_lsb >> 4) & 3u)) / 1024.0;
                    p.gx = static_cast<double>((static_cast<uint32_t>(d[29]) << 2) | ((rg_lsb >> 2) & 3u)) / 1024.0;
                    p.gy = static_cast<double>((static_cast<uint32_t>(d[30]) << 2) | ((rg_lsb >> 0) & 3u)) / 1024.0;
                    p.bx = static_cast<double>((static_cast<uint32_t>(d[31]) << 2) | ((bw_lsb >> 6) & 3u)) / 1024.0;
                    p.by = static_cast<double>((static_cast<uint32_t>(d[32]) << 2) | ((bw_lsb >> 4) & 3u)) / 1024.0;
                    p.wx = static_cast<double>((static_cast<uint32_t>(d[33]) << 2) | ((bw_lsb >> 2) & 3u)) / 1024.0;
                    p.wy = static_cast<double>((static_cast<uint32_t>(d[34]) << 2) | ((bw_lsb >> 0) & 3u)) / 1024.0;
                    if (p.rx > 0.4 && p.ry > 0.2 && p.gx > 0.1 && p.gy > 0.4 &&
                        p.bx > 0.05 && p.by > 0.01 && p.wx > 0.2 && p.wy > 0.2) {
                        p.valid = true;
                    }
                }
            }
            drmModeFreePropertyBlob(blob);
        }
    }

    if (hdr_blob_id != 0) {
        drmModePropertyBlobPtr blob = drmModeGetPropertyBlob(drm_fd, static_cast<uint32_t>(hdr_blob_id));
        if (blob) {
            if (blob->length >= sizeof(hdr_output_metadata) && blob->data != nullptr) {
                hdr_output_metadata hm{};
                std::memcpy(&hm, blob->data, sizeof(hm));
                // HDMI_STATIC_METADATA_TYPE1 == 0; HDMI_EOTF_SMPTE_ST2084 == 2
                if (hm.metadata_type == 0 && hm.hdmi_metadata_type1.eotf == 2) {
                    const auto &m = hm.hdmi_metadata_type1;
                    auto &dst = out.hdr_metadata;
                    dst.active = true;
                    dst.eotf = m.eotf;

                    // Decode 3 primaries (units of 0.00002) and classify R/G/B by CIE coordinates
                    // so both RGB (CTA-861-G) and GBR (SMPTE ST 2086) compositor orderings work cleanly.
                    std::array<std::pair<double, double>, 3> pts{};
                    bool all_nonzero = true;
                    for (int k = 0; k < 3; ++k) {
                        pts[k].first = static_cast<double>(m.display_primaries[k].x) * 0.00002;
                        pts[k].second = static_cast<double>(m.display_primaries[k].y) * 0.00002;
                        if (pts[k].first <= 0.001 && pts[k].second <= 0.001) all_nonzero = false;
                    }
                    const double wx = static_cast<double>(m.white_point.x) * 0.00002;
                    const double wy = static_cast<double>(m.white_point.y) * 0.00002;
                    if (all_nonzero && wx > 0.2 && wy > 0.2) {
                        int r_idx = 0, g_idx = 0;
                        for (int k = 1; k < 3; ++k) {
                            if (pts[k].first > pts[r_idx].first) r_idx = k;
                            if (pts[k].second > pts[g_idx].second) g_idx = k;
                        }
                        if (r_idx != g_idx) {
                            int b_idx = 3 - r_idx - g_idx;
                            dst.rx = pts[r_idx].first; dst.ry = pts[r_idx].second;
                            dst.gx = pts[g_idx].first; dst.gy = pts[g_idx].second;
                            dst.bx = pts[b_idx].first; dst.by = pts[b_idx].second;
                            dst.wx = wx; dst.wy = wy;
                            dst.has_primaries = true;
                        }
                    }
                    if (m.max_display_mastering_luminance > 0) {
                        dst.max_display_nits = static_cast<double>(m.max_display_mastering_luminance);
                    }
                    if (m.min_display_mastering_luminance > 0) {
                        dst.min_display_nits = static_cast<double>(m.min_display_mastering_luminance) * 0.0001;
                    }
                    dst.max_cll = m.max_cll;
                    dst.max_fall = m.max_fall;
                }
            }
            drmModeFreePropertyBlob(blob);
        }
    }
    return out;
}

bool read_drm_lut_blob(int drm_fd, uint64_t blob_id, CrtcColorLut &out) {
    out = {};
    if (blob_id == 0) return false;
    drmModePropertyBlobPtr blob = drmModeGetPropertyBlob(drm_fd, static_cast<uint32_t>(blob_id));
    if (!blob) return false;
    bool non_identity = false;
    if (blob->data && blob->length >= 2 * sizeof(drm_color_lut)) {
        const size_t n = blob->length / sizeof(drm_color_lut);
        if (n >= 2 && n <= 16384) {
            const auto *lut = static_cast<const drm_color_lut *>(blob->data);
            const double inv_n1 = 65535.0 / static_cast<double>(n - 1);
            for (size_t i = 0; i < n; ++i) {
                const double expect = static_cast<double>(i) * inv_n1;
                if (std::fabs(static_cast<double>(lut[i].red) - expect) > 8.0 ||
                    std::fabs(static_cast<double>(lut[i].green) - expect) > 8.0 ||
                    std::fabs(static_cast<double>(lut[i].blue) - expect) > 8.0) {
                    non_identity = true;
                    break;
                }
            }
            if (non_identity) {
                out.size = static_cast<uint32_t>(n);
                out.rgba.resize(n * 4);
                for (size_t i = 0; i < n; ++i) {
                    out.rgba[i * 4 + 0] = lut[i].red;
                    out.rgba[i * 4 + 1] = lut[i].green;
                    out.rgba[i * 4 + 2] = lut[i].blue;
                    out.rgba[i * 4 + 3] = 0xFFFFu;
                }
            }
        }
    }
    drmModeFreePropertyBlob(blob);
    return non_identity;
}

bool read_drm_ctm_blob(int drm_fd, uint64_t blob_id, std::array<float, 9> &out) {
    out = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    if (blob_id == 0) return false;
    drmModePropertyBlobPtr blob = drmModeGetPropertyBlob(drm_fd, static_cast<uint32_t>(blob_id));
    if (!blob) return false;
    bool non_identity = false;
    if (blob->data && blob->length >= sizeof(drm_color_ctm)) {
        drm_color_ctm ctm{};
        std::memcpy(&ctm, blob->data, sizeof(ctm));
        for (size_t i = 0; i < 9; ++i) {
            const float v = static_cast<float>(decode_drm_ctm_s31_32(ctm.matrix[i]));
            out[i] = v;
            const float expected = ((i % 4) == 0) ? 1.0f : 0.0f;
            if (std::fabs(v - expected) > 1e-4f) non_identity = true;
        }
    }
    drmModeFreePropertyBlob(blob);
    return non_identity;
}

double pq_eotf_nits(double v) noexcept {
    constexpr double kM1 = 0.1593017578125;
    constexpr double kM2 = 78.84375;
    constexpr double kC1 = 0.8359375;
    constexpr double kC2 = 18.8515625;
    constexpr double kC3 = 18.6875;
    const double vp = std::clamp(v, 0.0, 1.0);
    if (vp <= 0.0) return 0.0;
    const double np = std::pow(vp, 1.0 / kM2);
    const double num = std::max(np - kC1, 0.0);
    const double den = std::max(kC2 - kC3 * np, 1e-9);
    return std::pow(num / den, 1.0 / kM1) * 10000.0;
}

double probe_crtc_gamma_lut_peak_nits(int drm_fd, uint32_t crtc_id, bool &out_has_lut) {
    out_has_lut = false;
    if (crtc_id == 0) return 0.0;
    drmModeObjectPropertiesPtr props = drmModeObjectGetProperties(drm_fd, crtc_id, DRM_MODE_OBJECT_CRTC);
    if (!props) return 0.0;
    uint64_t gamma_blob_id = 0;
    for (uint32_t i = 0; i < props->count_props; ++i) {
        drmModePropertyPtr p = drmModeGetProperty(drm_fd, props->props[i]);
        if (!p) continue;
        if (std::strcmp(p->name, "GAMMA_LUT") == 0) {
            gamma_blob_id = props->prop_values[i];
        }
        drmModeFreeProperty(p);
    }
    drmModeFreeObjectProperties(props);
    if (gamma_blob_id == 0) return 0.0;

    CrtcColorLut lut{};
    if (!read_drm_lut_blob(drm_fd, gamma_blob_id, lut) || !lut.active()) {
        return 0.0;
    }
    out_has_lut = true;
    const size_t base = static_cast<size_t>(lut.size - 1) * 4;
    const uint16_t max_ch = std::max({lut.rgba[base + 0], lut.rgba[base + 1], lut.rgba[base + 2]});
    return pq_eotf_nits(static_cast<double>(max_ch) / 65535.0);
}

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

}  // namespace

struct KmsCapture::Impl {
    Config cfg;
    KmsDisplayInfo display{};
    int drm_fd = -1;

    // Cached atomic property IDs for primary & cursor planes so per-frame queries are single-ioctl
    uint32_t prop_primary_fb = 0;
    uint32_t prop_primary_src_x = 0;
    uint32_t prop_primary_src_y = 0;
    uint32_t prop_primary_src_w = 0;
    uint32_t prop_primary_src_h = 0;
    uint32_t prop_primary_crtc_x = 0;
    uint32_t prop_primary_crtc_y = 0;
    uint32_t prop_primary_crtc_w = 0;
    uint32_t prop_primary_crtc_h = 0;

    uint32_t prop_cursor_fb = 0;
    uint32_t prop_cursor_crtc = 0;
    uint32_t prop_cursor_x = 0;
    uint32_t prop_cursor_y = 0;
    uint32_t prop_cursor_w = 0;
    uint32_t prop_cursor_h = 0;

    // Cached CRTC color pipeline property IDs (DEGAMMA_LUT / CTM / GAMMA_LUT) for HDR10 LUT offloading
    bool track_crtc_color = false;
    uint32_t prop_conn_hdr_meta = 0;
    uint32_t prop_crtc_degamma = 0;
    uint32_t prop_crtc_ctm = 0;
    uint32_t prop_crtc_gamma = 0;
    uint64_t crtc_color_gen = 0;
    uint64_t last_degamma_id = UINT64_MAX;
    uint64_t last_ctm_id = UINT64_MAX;
    uint64_t last_gamma_id = UINT64_MAX;
    std::shared_ptr<const CrtcColorState> cached_crtc_color{};

    // Cached cursor surface export (cursor fb_id rarely changes; avoids per-frame GETFB2 + PRIME ioctls)
    uint32_t cached_cursor_fb_id = 0;
    uint32_t cached_cursor_age = 0;
    KmsSurface cached_cursor_surface{};

    // Last-grab state for zero-ioctl duplicate-frame detection when CRTC vblank has not advanced
    uint64_t last_vblank_seq = 0;
    uint32_t last_primary_fb_id = 0;
    uint32_t last_primary_src_x = 0;
    uint32_t last_primary_src_y = 0;
    uint32_t last_primary_src_w = 0;
    uint32_t last_primary_src_h = 0;
    int32_t last_primary_crtc_x = 0;
    int32_t last_primary_crtc_y = 0;
    uint32_t last_primary_crtc_w = 0;
    uint32_t last_primary_crtc_h = 0;
    uint32_t last_cursor_fb_id = 0;
    int32_t last_cursor_x = 0;
    int32_t last_cursor_y = 0;
    uint32_t last_cursor_w = 0;
    uint32_t last_cursor_h = 0;

    ~Impl() {
        cached_cursor_surface.close_fds();
        if (drm_fd >= 0) {
            ::close(drm_fd);
            drm_fd = -1;
        }
    }
};

KmsCapture::~KmsCapture() = default;

std::expected<std::vector<KmsDisplayInfo>, std::string> KmsCapture::enumerate_displays() {
    std::vector<std::string> card_paths;
    std::error_code ec;
    for (const auto &entry : std::filesystem::directory_iterator("/dev/dri", ec)) {
        std::string name = entry.path().filename().string();
        if (name.starts_with("card") && name.size() > 4 && std::isdigit(static_cast<unsigned char>(name[4]))) {
            card_paths.push_back(entry.path().string());
        }
    }
    std::sort(card_paths.begin(), card_paths.end());

    std::vector<KmsDisplayInfo> displays;
    for (const auto &path : card_paths) {
        int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) continue;

        drmSetClientCap(fd, DRM_CLIENT_CAP_UNIVERSAL_PLANES, 1);
        drmSetClientCap(fd, DRM_CLIENT_CAP_ATOMIC, 1);

        drmModeResPtr res = drmModeGetResources(fd);
        if (!res) {
            ::close(fd);
            continue;
        }

        drmModePlaneResPtr pres = drmModeGetPlaneResources(fd);

        for (int ci = 0; ci < res->count_connectors; ++ci) {
            drmModeConnectorPtr conn = drmModeGetConnector(fd, res->connectors[ci]);
            if (!conn) continue;

            if (conn->connection == DRM_MODE_CONNECTED && conn->encoder_id != 0) {
                drmModeEncoderPtr enc = drmModeGetEncoder(fd, conn->encoder_id);
                if (enc && enc->crtc_id != 0) {
                    drmModeCrtcPtr crtc = drmModeGetCrtc(fd, enc->crtc_id);
                    if (crtc && crtc->mode_valid) {
                        uint32_t crtc_idx = 0;
                        for (int k = 0; k < res->count_crtcs; ++k) {
                            if (res->crtcs[k] == crtc->crtc_id) {
                                crtc_idx = static_cast<uint32_t>(k);
                                break;
                            }
                        }

                        KmsDisplayInfo info{};
                        info.card_path = path;
                        const char *tname = drmModeGetConnectorTypeName(conn->connector_type);
                        info.connector_name = std::format("{}-{}", tname ? tname : "Unknown", conn->connector_type_id);
                        info.connector_id = conn->connector_id;
                        info.crtc_id = crtc->crtc_id;
                        info.crtc_index = crtc_idx;
                        info.width = crtc->mode.hdisplay;
                        info.height = crtc->mode.vdisplay;
                        if (crtc->mode.htotal > 0 && crtc->mode.vtotal > 0) {
                            info.refresh_hz = (static_cast<double>(crtc->mode.clock) * 1000.0) /
                                              (static_cast<double>(crtc->mode.htotal) * crtc->mode.vtotal);
                        }
                        const auto cinfo = read_connector_color_info(fd, conn->connector_id);
                        info.edid_primaries = cinfo.edid_primaries;
                        info.hdr_metadata = cinfo.hdr_metadata;
                        if (info.hdr_metadata.active) {
                            bool has_gamma_lut = false;
                            const double lut_peak = probe_crtc_gamma_lut_peak_nits(fd, crtc->crtc_id, has_gamma_lut);
                            info.hdr_metadata.crtc_gamma_lut_active = has_gamma_lut;
                            if (has_gamma_lut && lut_peak > info.hdr_metadata.max_display_nits + 1.0 && lut_peak <= 10000.0) {
                                info.hdr_metadata.max_display_nits = std::round(lut_peak);
                                info.hdr_metadata.max_cll = std::max<uint32_t>(
                                    info.hdr_metadata.max_cll,
                                    static_cast<uint32_t>(std::lround(lut_peak)));
                            }
                        }

                        if (pres && crtc_idx < 32u) {
                            bool matched_primary = false;
                            bool matched_cursor = false;
                            for (uint32_t pi = 0; pi < pres->count_planes; ++pi) {
                                drmModePlanePtr pl = drmModeGetPlane(fd, pres->planes[pi]);
                                if (!pl) continue;
                                if ((pl->possible_crtcs & (1u << crtc_idx)) != 0) {
                                    PlaneProps pp = read_plane_props(fd, pl->plane_id);
                                    const uint32_t plane_crtc = (pp.crtc_id != 0) ? pp.crtc_id : pl->crtc_id;
                                    if (pp.type == DRM_PLANE_TYPE_PRIMARY) {
                                        if (plane_crtc == crtc->crtc_id) {
                                            info.primary_plane_id = pl->plane_id;
                                            matched_primary = true;
                                        } else if (!matched_primary && plane_crtc == 0 && info.primary_plane_id == 0) {
                                            info.primary_plane_id = pl->plane_id;
                                        }
                                    } else if (pp.type == DRM_PLANE_TYPE_CURSOR) {
                                        if (plane_crtc == crtc->crtc_id) {
                                            info.cursor_plane_id = pl->plane_id;
                                            matched_cursor = true;
                                        } else if (!matched_cursor && plane_crtc == 0 && info.cursor_plane_id == 0) {
                                            info.cursor_plane_id = pl->plane_id;
                                        }
                                    }
                                }
                                drmModeFreePlane(pl);
                            }
                        }
                        displays.push_back(std::move(info));
                    }
                    if (crtc) drmModeFreeCrtc(crtc);
                }
                if (enc) drmModeFreeEncoder(enc);
            }
            drmModeFreeConnector(conn);
        }

        if (pres) drmModeFreePlaneResources(pres);
        drmModeFreeResources(res);
        ::close(fd);
    }

    return displays;
}

std::expected<std::unique_ptr<KmsCapture>, std::string> KmsCapture::open(const Config &cfg) {
    auto disps_res = enumerate_displays();
    if (!disps_res) return std::unexpected(disps_res.error());
    const auto &disps = *disps_res;
    if (disps.empty()) {
        return std::unexpected("No connected active DRM/KMS displays found in /dev/dri/card*");
    }

    size_t selected = 0;
    if (!cfg.display.empty() && to_lower(cfg.display) != "auto") {
        bool found = false;
        size_t idx = 0;
        auto [p, ec] = std::from_chars(cfg.display.data(), cfg.display.data() + cfg.display.size(), idx);
        if (ec == std::errc() && p == cfg.display.data() + cfg.display.size() && idx < disps.size()) {
            selected = idx;
            found = true;
        } else {
            std::string want = to_lower(cfg.display);
            for (size_t i = 0; i < disps.size(); ++i) {
                if (to_lower(disps[i].connector_name) == want) {
                    selected = i;
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            return std::unexpected(std::format("Display '{}' not found. Run with --list-displays.", cfg.display));
        }
    }

    auto cap = std::unique_ptr<KmsCapture>(new KmsCapture());
    cap->impl_ = std::make_unique<Impl>();
    Impl *impl = cap->impl_.get();
    impl->cfg = cfg;
    impl->display = disps[selected];

    impl->drm_fd = ::open(impl->display.card_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (impl->drm_fd < 0) {
        return std::unexpected(std::format("Failed to open '{}': {}", impl->display.card_path, std::strerror(errno)));
    }
    drmSetClientCap(impl->drm_fd, DRM_CLIENT_CAP_UNIVERSAL_PLANES, 1);
    drmSetClientCap(impl->drm_fd, DRM_CLIENT_CAP_ATOMIC, 1);

    if (impl->display.primary_plane_id != 0) {
        drmModeObjectPropertiesPtr props = drmModeObjectGetProperties(
            impl->drm_fd, impl->display.primary_plane_id, DRM_MODE_OBJECT_PLANE);
        if (props) {
            for (uint32_t i = 0; i < props->count_props; ++i) {
                drmModePropertyPtr p = drmModeGetProperty(impl->drm_fd, props->props[i]);
                if (!p) continue;
                if (std::strcmp(p->name, "FB_ID") == 0) impl->prop_primary_fb = props->props[i];
                else if (std::strcmp(p->name, "SRC_X") == 0) impl->prop_primary_src_x = props->props[i];
                else if (std::strcmp(p->name, "SRC_Y") == 0) impl->prop_primary_src_y = props->props[i];
                else if (std::strcmp(p->name, "SRC_W") == 0) impl->prop_primary_src_w = props->props[i];
                else if (std::strcmp(p->name, "SRC_H") == 0) impl->prop_primary_src_h = props->props[i];
                else if (std::strcmp(p->name, "CRTC_X") == 0) impl->prop_primary_crtc_x = props->props[i];
                else if (std::strcmp(p->name, "CRTC_Y") == 0) impl->prop_primary_crtc_y = props->props[i];
                else if (std::strcmp(p->name, "CRTC_W") == 0) impl->prop_primary_crtc_w = props->props[i];
                else if (std::strcmp(p->name, "CRTC_H") == 0) impl->prop_primary_crtc_h = props->props[i];
                drmModeFreeProperty(p);
            }
            drmModeFreeObjectProperties(props);
        }
    }

    if (impl->display.cursor_plane_id != 0) {
        drmModeObjectPropertiesPtr props = drmModeObjectGetProperties(
            impl->drm_fd, impl->display.cursor_plane_id, DRM_MODE_OBJECT_PLANE);
        if (props) {
            for (uint32_t i = 0; i < props->count_props; ++i) {
                drmModePropertyPtr p = drmModeGetProperty(impl->drm_fd, props->props[i]);
                if (!p) continue;
                if (std::strcmp(p->name, "FB_ID") == 0) impl->prop_cursor_fb = props->props[i];
                else if (std::strcmp(p->name, "CRTC_ID") == 0) impl->prop_cursor_crtc = props->props[i];
                else if (std::strcmp(p->name, "CRTC_X") == 0) impl->prop_cursor_x = props->props[i];
                else if (std::strcmp(p->name, "CRTC_Y") == 0) impl->prop_cursor_y = props->props[i];
                else if (std::strcmp(p->name, "CRTC_W") == 0) impl->prop_cursor_w = props->props[i];
                else if (std::strcmp(p->name, "CRTC_H") == 0) impl->prop_cursor_h = props->props[i];
                drmModeFreeProperty(p);
            }
            drmModeFreeObjectProperties(props);
        }
    }

    if (impl->display.connector_id != 0) {
        drmModeObjectPropertiesPtr props = drmModeObjectGetProperties(
            impl->drm_fd, impl->display.connector_id, DRM_MODE_OBJECT_CONNECTOR);
        if (props) {
            for (uint32_t i = 0; i < props->count_props; ++i) {
                drmModePropertyPtr p = drmModeGetProperty(impl->drm_fd, props->props[i]);
                if (!p) continue;
                if (std::strcmp(p->name, "HDR_OUTPUT_METADATA") == 0) {
                    impl->prop_conn_hdr_meta = props->props[i];
                }
                drmModeFreeProperty(p);
            }
            drmModeFreeObjectProperties(props);
        }
    }

    impl->track_crtc_color = (cfg.hdr == HdrMode::Pq) ||
                             (cfg.hdr == HdrMode::Auto && impl->display.hdr_metadata.active);
    if (impl->track_crtc_color && impl->display.crtc_id != 0) {
        drmModeObjectPropertiesPtr props = drmModeObjectGetProperties(
            impl->drm_fd, impl->display.crtc_id, DRM_MODE_OBJECT_CRTC);
        if (props) {
            for (uint32_t i = 0; i < props->count_props; ++i) {
                drmModePropertyPtr p = drmModeGetProperty(impl->drm_fd, props->props[i]);
                if (!p) continue;
                if (std::strcmp(p->name, "DEGAMMA_LUT") == 0) impl->prop_crtc_degamma = props->props[i];
                else if (std::strcmp(p->name, "CTM") == 0) impl->prop_crtc_ctm = props->props[i];
                else if (std::strcmp(p->name, "GAMMA_LUT") == 0) impl->prop_crtc_gamma = props->props[i];
                drmModeFreeProperty(p);
            }
            drmModeFreeObjectProperties(props);
        }
    }

    if (cfg.verbose) {
        std::cerr << std::format(
            "[kms] opened {} ({} {}x{}@{:.1f}Hz, crtc={}, primary_plane={}, cursor_plane={})\n",
            impl->display.card_path, impl->display.connector_name,
            impl->display.width, impl->display.height, impl->display.refresh_hz,
            impl->display.crtc_id, impl->display.primary_plane_id, impl->display.cursor_plane_id);
    }

    return cap;
}

std::expected<KmsFrame, std::string> KmsCapture::grab_frame() {
    bool unused = false;
    return grab_frame_dedup(0, unused);
}

std::expected<KmsFrame, std::string> KmsCapture::grab_frame_dedup(uint64_t vblank_seq, bool &out_unchanged) {
    out_unchanged = false;
    // 1. Query primary plane FB_ID + SRC_X/Y/W/H via single stack ioctl (0 heap allocations)
    uint32_t fb_id = 0;
    uint32_t p_src_x = 0, p_src_y = 0, p_src_w = 0, p_src_h = 0;
    int32_t p_crtc_x = 0, p_crtc_y = 0;
    uint32_t p_crtc_w = 0, p_crtc_h = 0;
    if (impl_->display.primary_plane_id != 0 && impl_->prop_primary_fb != 0) {
        uint32_t prop_ids[64]{};
        uint64_t prop_vals[64]{};
        drm_mode_obj_get_properties req{};
        req.obj_id = impl_->display.primary_plane_id;
        req.obj_type = DRM_MODE_OBJECT_PLANE;
        req.count_props = 64;
        req.props_ptr = reinterpret_cast<uintptr_t>(prop_ids);
        req.prop_values_ptr = reinterpret_cast<uintptr_t>(prop_vals);
        auto scan_prim = [&](const uint32_t *ids, const uint64_t *vals, uint32_t n) {
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t id = ids[i];
                const uint64_t val = vals[i];
                if (id == impl_->prop_primary_fb) fb_id = static_cast<uint32_t>(val);
                else if (id == impl_->prop_primary_src_x) p_src_x = static_cast<uint32_t>(val >> 16);
                else if (id == impl_->prop_primary_src_y) p_src_y = static_cast<uint32_t>(val >> 16);
                else if (id == impl_->prop_primary_src_w) p_src_w = static_cast<uint32_t>(val >> 16);
                else if (id == impl_->prop_primary_src_h) p_src_h = static_cast<uint32_t>(val >> 16);
                else if (id == impl_->prop_primary_crtc_x) p_crtc_x = static_cast<int32_t>(val);
                else if (id == impl_->prop_primary_crtc_y) p_crtc_y = static_cast<int32_t>(val);
                else if (id == impl_->prop_primary_crtc_w) p_crtc_w = static_cast<uint32_t>(val);
                else if (id == impl_->prop_primary_crtc_h) p_crtc_h = static_cast<uint32_t>(val);
            }
        };
        if (::ioctl(impl_->drm_fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &req) == 0) {
            if (req.count_props <= 64u) {
                scan_prim(prop_ids, prop_vals, req.count_props);
            } else {
                std::vector<uint32_t> dyn_ids(req.count_props);
                std::vector<uint64_t> dyn_vals(req.count_props);
                req.props_ptr = reinterpret_cast<uintptr_t>(dyn_ids.data());
                req.prop_values_ptr = reinterpret_cast<uintptr_t>(dyn_vals.data());
                if (::ioctl(impl_->drm_fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &req) == 0) {
                    scan_prim(dyn_ids.data(), dyn_vals.data(),
                              std::min<uint32_t>(req.count_props, static_cast<uint32_t>(dyn_ids.size())));
                }
            }
        }
    }
    if (fb_id == 0 && impl_->display.primary_plane_id != 0) {
        drm_mode_get_plane pl{};
        pl.plane_id = impl_->display.primary_plane_id;
        if (::ioctl(impl_->drm_fd, DRM_IOCTL_MODE_GETPLANE, &pl) == 0) {
            fb_id = pl.fb_id;
        }
    }
    if (fb_id == 0) {
        drm_mode_crtc crtc{};
        crtc.crtc_id = impl_->display.crtc_id;
        if (::ioctl(impl_->drm_fd, DRM_IOCTL_MODE_GETCRTC, &crtc) == 0) {
            fb_id = crtc.fb_id;
            if (p_src_w == 0 && p_src_h == 0 && crtc.mode_valid) {
                p_src_x = crtc.x;
                p_src_y = crtc.y;
                p_src_w = crtc.mode.hdisplay;
                p_src_h = crtc.mode.vdisplay;
            }
        }
    }
    if (fb_id == 0) {
        return std::unexpected("No active framebuffer currently scanned out on selected display");
    }

    // 2. Query cursor plane properties via direct stack ioctl (1 ioctl instead of 2, 0 heap allocs)
    uint32_t c_fb = 0;
    uint32_t c_crtc = 0;
    int32_t cx = 0, cy = 0;
    uint32_t cw = 0, ch = 0;
    if (impl_->cfg.capture_cursor && impl_->display.cursor_plane_id != 0 && impl_->prop_cursor_fb != 0) {
        uint32_t prop_ids[64]{};
        uint64_t prop_vals[64]{};
        drm_mode_obj_get_properties req{};
        req.obj_id = impl_->display.cursor_plane_id;
        req.obj_type = DRM_MODE_OBJECT_PLANE;
        req.count_props = 64;
        req.props_ptr = reinterpret_cast<uintptr_t>(prop_ids);
        req.prop_values_ptr = reinterpret_cast<uintptr_t>(prop_vals);
        auto scan_props = [&](const uint32_t *ids, const uint64_t *vals, uint32_t n) {
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t id = ids[i];
                const uint64_t val = vals[i];
                if (id == impl_->prop_cursor_fb) c_fb = static_cast<uint32_t>(val);
                else if (id == impl_->prop_cursor_crtc) c_crtc = static_cast<uint32_t>(val);
                else if (id == impl_->prop_cursor_x) cx = static_cast<int32_t>(val);
                else if (id == impl_->prop_cursor_y) cy = static_cast<int32_t>(val);
                else if (id == impl_->prop_cursor_w) cw = static_cast<uint32_t>(val);
                else if (id == impl_->prop_cursor_h) ch = static_cast<uint32_t>(val);
            }
        };
        if (::ioctl(impl_->drm_fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &req) == 0) {
            if (req.count_props <= 64u) {
                scan_props(prop_ids, prop_vals, req.count_props);
            } else {
                std::vector<uint32_t> dyn_ids(req.count_props);
                std::vector<uint64_t> dyn_vals(req.count_props);
                req.props_ptr = reinterpret_cast<uintptr_t>(dyn_ids.data());
                req.prop_values_ptr = reinterpret_cast<uintptr_t>(dyn_vals.data());
                if (::ioctl(impl_->drm_fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &req) == 0) {
                    scan_props(dyn_ids.data(), dyn_vals.data(),
                               std::min<uint32_t>(req.count_props, static_cast<uint32_t>(dyn_ids.size())));
                }
            }
        }
    }

    // 2b. In HDR10 mode, poll CRTC DEGAMMA_LUT / CTM / GAMMA_LUT blob IDs (0 allocs when unchanged)
    uint64_t crtc_degamma_id = 0, crtc_ctm_id = 0, crtc_gamma_id = 0;
    bool crtc_color_changed = false;
    if (impl_->track_crtc_color && impl_->display.crtc_id != 0 &&
        (impl_->prop_crtc_degamma || impl_->prop_crtc_ctm || impl_->prop_crtc_gamma)) {
        uint32_t prop_ids[64]{};
        uint64_t prop_vals[64]{};
        drm_mode_obj_get_properties req{};
        req.obj_id = impl_->display.crtc_id;
        req.obj_type = DRM_MODE_OBJECT_CRTC;
        req.count_props = 64;
        req.props_ptr = reinterpret_cast<uintptr_t>(prop_ids);
        req.prop_values_ptr = reinterpret_cast<uintptr_t>(prop_vals);
        auto scan_crtc = [&](const uint32_t *ids, const uint64_t *vals, uint32_t n) {
            for (uint32_t i = 0; i < n; ++i) {
                if (ids[i] == impl_->prop_crtc_degamma) crtc_degamma_id = vals[i];
                else if (ids[i] == impl_->prop_crtc_ctm) crtc_ctm_id = vals[i];
                else if (ids[i] == impl_->prop_crtc_gamma) crtc_gamma_id = vals[i];
            }
        };
        if (::ioctl(impl_->drm_fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &req) == 0) {
            if (req.count_props <= 64u) {
                scan_crtc(prop_ids, prop_vals, req.count_props);
            } else {
                std::vector<uint32_t> dyn_ids(req.count_props);
                std::vector<uint64_t> dyn_vals(req.count_props);
                req.props_ptr = reinterpret_cast<uintptr_t>(dyn_ids.data());
                req.prop_values_ptr = reinterpret_cast<uintptr_t>(dyn_vals.data());
                if (::ioctl(impl_->drm_fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &req) == 0) {
                    scan_crtc(dyn_ids.data(), dyn_vals.data(),
                              std::min<uint32_t>(req.count_props, static_cast<uint32_t>(dyn_ids.size())));
                }
            }
        }
        if (!impl_->cached_crtc_color ||
            crtc_degamma_id != impl_->last_degamma_id ||
            crtc_ctm_id != impl_->last_ctm_id ||
            crtc_gamma_id != impl_->last_gamma_id) {
            crtc_color_changed = true;
            auto st = std::make_shared<CrtcColorState>();
            st->generation = ++impl_->crtc_color_gen;
            st->degamma_blob_id = crtc_degamma_id;
            st->ctm_blob_id = crtc_ctm_id;
            st->gamma_blob_id = crtc_gamma_id;
            st->has_degamma = read_drm_lut_blob(impl_->drm_fd, crtc_degamma_id, st->degamma_lut);
            st->has_ctm = read_drm_ctm_blob(impl_->drm_fd, crtc_ctm_id, st->ctm);
            st->has_gamma = read_drm_lut_blob(impl_->drm_fd, crtc_gamma_id, st->gamma_lut);
            impl_->cached_crtc_color = std::move(st);
            impl_->last_degamma_id = crtc_degamma_id;
            impl_->last_ctm_id = crtc_ctm_id;
            impl_->last_gamma_id = crtc_gamma_id;
            if (impl_->cfg.verbose) {
                std::cerr << std::format(
                    "[kms] CRTC color pipeline updated: degamma={} ({} entries), ctm={}, gamma={} ({} entries)\n",
                    impl_->cached_crtc_color->has_degamma ? "on" : "off",
                    impl_->cached_crtc_color->degamma_lut.size,
                    impl_->cached_crtc_color->has_ctm ? "on" : "off",
                    impl_->cached_crtc_color->has_gamma ? "on" : "off",
                    impl_->cached_crtc_color->gamma_lut.size);
            }
        }
    }

    const bool cursor_on_crtc = (impl_->prop_cursor_crtc == 0 || c_crtc == impl_->display.crtc_id);
    const bool cursor_active = (c_fb != 0 && cw > 0 && ch > 0 && cursor_on_crtc);
    const uint32_t eff_c_fb = cursor_active ? c_fb : 0u;

    // Zero-ioctl duplicate-frame fast-path: if the CRTC vblank sequence has not advanced since
    // our last grab AND primary fb_id + plane rect + cursor state + CRTC LUT are identical, no flip occurred.
    if (!crtc_color_changed &&
        vblank_seq != 0 &&
        vblank_seq == impl_->last_vblank_seq &&
        fb_id == impl_->last_primary_fb_id &&
        p_src_x == impl_->last_primary_src_x &&
        p_src_y == impl_->last_primary_src_y &&
        p_src_w == impl_->last_primary_src_w &&
        p_src_h == impl_->last_primary_src_h &&
        p_crtc_x == impl_->last_primary_crtc_x &&
        p_crtc_y == impl_->last_primary_crtc_y &&
        p_crtc_w == impl_->last_primary_crtc_w &&
        p_crtc_h == impl_->last_primary_crtc_h &&
        eff_c_fb == impl_->last_cursor_fb_id &&
        cx == impl_->last_cursor_x &&
        cy == impl_->last_cursor_y &&
        cw == impl_->last_cursor_w &&
        ch == impl_->last_cursor_h) {
        out_unchanged = true;
        return KmsFrame{};
    }

    auto dup_surface = [](const KmsSurface &src) -> std::optional<KmsSurface> {
        KmsSurface dst = src;
        dst.owns_fds = true;
        for (uint32_t i = 0; i < dst.num_planes; ++i) dst.planes[i].fd = -1;
        for (uint32_t i = 0; i < src.num_planes; ++i) {
            if (src.planes[i].fd < 0) continue;
            int shared_fd = -1;
            for (uint32_t j = 0; j < i; ++j) {
                if (src.planes[j].fd == src.planes[i].fd) {
                    shared_fd = dst.planes[j].fd;
                    break;
                }
            }
            if (shared_fd >= 0) {
                dst.planes[i].fd = shared_fd;
            } else {
                int dfd = ::fcntl(src.planes[i].fd, F_DUPFD_CLOEXEC, 0);
                if (dfd < 0) {
                    dst.close_fds();
                    return std::nullopt;
                }
                dst.planes[i].fd = dfd;
            }
        }
        return dst;
    };

    if (!cursor_active && impl_->cached_cursor_fb_id != 0) {
        impl_->cached_cursor_surface.close_fds();
        impl_->cached_cursor_fb_id = 0;
        impl_->cached_cursor_age = 0;
    }

    // Re-validate cached cursor fb_id every 60 frames (~1s) in case the compositor reused the ID.
    // Don't compare cached FB dimensions against CRTC_W/H (cw/ch), which differ for hardware-scaled cursors.
    const bool cursor_cache_hit = cursor_active &&
                                  impl_->cached_cursor_fb_id == c_fb &&
                                  impl_->cached_cursor_surface.num_planes > 0 &&
                                  impl_->cached_cursor_age < 60u;

    // 3. Single ScopedCapSysAdmin window for primary (+ cursor only on cursor fb_id change)
    KmsFrame frame{};
    {
        ScopedCapSysAdmin cap_guard;
        auto prim_res = export_fb_to_surface_locked(impl_->drm_fd, fb_id);
        if (!prim_res) {
            return std::unexpected(prim_res.error());
        }
        frame.primary = *prim_res;

        if (cursor_active && !cursor_cache_hit) {
            auto cur_res = export_fb_to_surface_locked(impl_->drm_fd, c_fb);
            if (cur_res) {
                impl_->cached_cursor_surface.close_fds();
                impl_->cached_cursor_fb_id = 0;
                impl_->cached_cursor_age = 0;
                if (auto cached_copy = dup_surface(*cur_res)) {
                    impl_->cached_cursor_surface = *cached_copy;
                    impl_->cached_cursor_fb_id = c_fb;
                }
                frame.cursor.visible = true;
                frame.cursor.x = cx;
                frame.cursor.y = cy;
                frame.cursor.width = static_cast<int32_t>(cw);
                frame.cursor.height = static_cast<int32_t>(ch);
                frame.cursor.surface = *cur_res;
            }
        }
    }

    if (cursor_cache_hit) {
        ++impl_->cached_cursor_age;
        // Borrow cached cursor FDs directly (0 fcntl/close syscalls per frame; VulkanCompute
        // only reads inode_key on cache hit and dups on miss; cached_cursor_surface outlives frame).
        frame.cursor.visible = true;
        frame.cursor.x = cx;
        frame.cursor.y = cy;
        frame.cursor.width = static_cast<int32_t>(cw);
        frame.cursor.height = static_cast<int32_t>(ch);
        frame.cursor.surface = impl_->cached_cursor_surface;
        frame.cursor.surface.owns_fds = false;
    }

    // Honor DRM primary plane SRC_X/Y/W/H for unified multi-monitor framebuffers (common on X11)
    uint32_t eff_src_x = 0, eff_src_y = 0;
    uint32_t eff_src_w = frame.primary.width;
    uint32_t eff_src_h = frame.primary.height;
    if (p_src_w >= 2 && p_src_h >= 2 &&
        p_src_x < frame.primary.width && p_src_y < frame.primary.height) {
        const uint32_t clamped_w = std::min(p_src_w, frame.primary.width - p_src_x);
        const uint32_t clamped_h = std::min(p_src_h, frame.primary.height - p_src_y);
        if (clamped_w >= 2 && clamped_h >= 2) {
            eff_src_x = p_src_x;
            eff_src_y = p_src_y;
            eff_src_w = clamped_w;
            eff_src_h = clamped_h;
            if (p_src_x != 0 || p_src_y != 0 ||
                clamped_w != frame.primary.width || clamped_h != frame.primary.height) {
                frame.plane_src = {
                    static_cast<int32_t>(p_src_x),
                    static_cast<int32_t>(p_src_y),
                    static_cast<int32_t>(clamped_w),
                    static_cast<int32_t>(clamped_h),
                };
            }
        }
    }

    // Map cursor from CRTC coordinates into primary framebuffer coordinates (handles both
    // multi-monitor plane_src offsets AND hardware plane scaling / letterboxing).
    if (frame.cursor.visible) {
        if (p_crtc_w > 0 && p_crtc_h > 0 &&
            (p_crtc_x != 0 || p_crtc_y != 0 || p_crtc_w != eff_src_w || p_crtc_h != eff_src_h)) {
            const double sx = static_cast<double>(eff_src_w) / static_cast<double>(p_crtc_w);
            const double sy = static_cast<double>(eff_src_h) / static_cast<double>(p_crtc_h);
            frame.cursor.x = static_cast<int32_t>(std::llround(static_cast<double>(cx - p_crtc_x) * sx)) +
                             static_cast<int32_t>(eff_src_x);
            frame.cursor.y = static_cast<int32_t>(std::llround(static_cast<double>(cy - p_crtc_y) * sy)) +
                             static_cast<int32_t>(eff_src_y);
            frame.cursor.width = std::max<int32_t>(1, static_cast<int32_t>(std::llround(static_cast<double>(cw) * sx)));
            frame.cursor.height = std::max<int32_t>(1, static_cast<int32_t>(std::llround(static_cast<double>(ch) * sy)));
        } else if (frame.plane_src.valid()) {
            frame.cursor.x += frame.plane_src.x;
            frame.cursor.y += frame.plane_src.y;
        }
    }

    frame.crtc_color = impl_->cached_crtc_color;

    impl_->last_vblank_seq = vblank_seq;
    impl_->last_primary_fb_id = fb_id;
    impl_->last_primary_src_x = p_src_x;
    impl_->last_primary_src_y = p_src_y;
    impl_->last_primary_src_w = p_src_w;
    impl_->last_primary_src_h = p_src_h;
    impl_->last_primary_crtc_x = p_crtc_x;
    impl_->last_primary_crtc_y = p_crtc_y;
    impl_->last_primary_crtc_w = p_crtc_w;
    impl_->last_primary_crtc_h = p_crtc_h;
    impl_->last_cursor_fb_id = eff_c_fb;
    impl_->last_cursor_x = cx;
    impl_->last_cursor_y = cy;
    impl_->last_cursor_w = cw;
    impl_->last_cursor_h = ch;

    return frame;
}

std::optional<KmsCapture::VblankInfo> KmsCapture::query_vblank() const noexcept {
    if (!impl_ || impl_->drm_fd < 0 || impl_->display.crtc_id == 0) {
        return std::nullopt;
    }
    drm_crtc_get_sequence seq{};
    seq.crtc_id = impl_->display.crtc_id;
    if (::ioctl(impl_->drm_fd, DRM_IOCTL_CRTC_GET_SEQUENCE, &seq) == 0 && seq.sequence_ns > 0) {
        return VblankInfo{seq.sequence, static_cast<int64_t>(seq.sequence_ns)};
    }
    return std::nullopt;
}

std::optional<int64_t> KmsCapture::query_vblank_ns() const noexcept {
    if (auto vb = query_vblank()) return vb->ns;
    return std::nullopt;
}

std::optional<double> KmsCapture::query_refresh_hz() const noexcept {
    if (!impl_ || impl_->drm_fd < 0 || impl_->display.crtc_id == 0) {
        return std::nullopt;
    }
    drm_mode_crtc crtc{};
    crtc.crtc_id = impl_->display.crtc_id;
    if (::ioctl(impl_->drm_fd, DRM_IOCTL_MODE_GETCRTC, &crtc) == 0 &&
        crtc.mode_valid && crtc.mode.htotal > 0 && crtc.mode.vtotal > 0) {
        return (static_cast<double>(crtc.mode.clock) * 1000.0) /
               (static_cast<double>(crtc.mode.htotal) * crtc.mode.vtotal);
    }
    return std::nullopt;
}

std::optional<bool> KmsCapture::query_hdr_active() const noexcept {
    if (!impl_ || impl_->drm_fd < 0 || impl_->display.connector_id == 0 || impl_->prop_conn_hdr_meta == 0) {
        return std::nullopt;
    }
    uint32_t prop_ids[64]{};
    uint64_t prop_vals[64]{};
    drm_mode_obj_get_properties req{};
    req.obj_id = impl_->display.connector_id;
    req.obj_type = DRM_MODE_OBJECT_CONNECTOR;
    req.count_props = 64;
    req.props_ptr = reinterpret_cast<uintptr_t>(prop_ids);
    req.prop_values_ptr = reinterpret_cast<uintptr_t>(prop_vals);
    uint64_t blob_id = 0;
    auto find_blob = [&](const uint32_t *ids, const uint64_t *vals, uint32_t n) {
        for (uint32_t i = 0; i < n; ++i) {
            if (ids[i] == impl_->prop_conn_hdr_meta) {
                blob_id = vals[i];
                break;
            }
        }
    };
    if (::ioctl(impl_->drm_fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &req) != 0) {
        return std::nullopt;
    }
    if (req.count_props <= 64u) {
        find_blob(prop_ids, prop_vals, req.count_props);
    } else {
        std::vector<uint32_t> dyn_ids(req.count_props);
        std::vector<uint64_t> dyn_vals(req.count_props);
        req.props_ptr = reinterpret_cast<uintptr_t>(dyn_ids.data());
        req.prop_values_ptr = reinterpret_cast<uintptr_t>(dyn_vals.data());
        if (::ioctl(impl_->drm_fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &req) != 0) {
            return std::nullopt;
        }
        find_blob(dyn_ids.data(), dyn_vals.data(),
                  std::min<uint32_t>(req.count_props, static_cast<uint32_t>(dyn_ids.size())));
    }
    if (blob_id == 0) return false;
    drmModePropertyBlobPtr blob = drmModeGetPropertyBlob(impl_->drm_fd, static_cast<uint32_t>(blob_id));
    if (!blob) return false;
    bool active = false;
    if (blob->length >= sizeof(hdr_output_metadata) && blob->data != nullptr) {
        hdr_output_metadata hm{};
        std::memcpy(&hm, blob->data, sizeof(hm));
        active = (hm.metadata_type == 0 && hm.hdmi_metadata_type1.eotf == 2);
    }
    drmModeFreePropertyBlob(blob);
    return active;
}

const KmsDisplayInfo &KmsCapture::display() const noexcept {
    return impl_->display;
}

}  // namespace vkcap
