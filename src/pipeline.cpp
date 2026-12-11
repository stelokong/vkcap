#include "pipeline.hpp"

#include "audio_capture.hpp"
#include "color_math.hpp"
#include "kms_capture.hpp"
#include "video_encoder.hpp"
#include "vulkan_compute.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <ctime>
#include <format>
#include <iostream>
#include <mutex>
#include <poll.h>
#include <pthread.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <termios.h>
#include <thread>
#include <unistd.h>
#include <vector>

extern "C" {
#include <libavutil/frame.h>
}

namespace vkcap {

namespace {

int64_t monotonic_now_ns() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1'000'000'000LL + ts.tv_nsec;
}

void sleep_until_monotonic_ns(int64_t target_ns, const std::atomic<bool> &stop_flag) {
    timespec ts{};
    ts.tv_sec = target_ns / 1'000'000'000LL;
    ts.tv_nsec = target_ns % 1'000'000'000LL;
    while (!stop_flag.load(std::memory_order_acquire) &&
           clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
    }
}

constexpr uint32_t kNoComputeSlot = UINT32_MAX;

struct EncodedInput {
    AVFrame *frame = nullptr;
    int64_t pts_ticks = 0;
    uint32_t compute_slot = kNoComputeSlot;
};

class EncodeFrameQueue {
public:
    EncodeFrameQueue(size_t capacity, VulkanCompute *vk)
        : capacity_(std::max<size_t>(1, capacity)), vk_(vk), ring_(capacity_) {}

    void push(AVFrame *frame, int64_t pts_ticks, uint32_t compute_slot) {
        EncodedInput evicted{};
        bool has_evicted = false;
        bool was_closed = false;
        {
            std::lock_guard lk(mtx_);
            if (closed_) {
                evicted = {frame, pts_ticks, compute_slot};
                has_evicted = true;
                was_closed = true;
            } else {
                if (count_ == capacity_) {
                    evicted = ring_[head_];
                    has_evicted = true;
                    head_ = (head_ + 1) % capacity_;
                    --count_;
                    ++dropped_;
                }
                ring_[tail_] = {frame, pts_ticks, compute_slot};
                tail_ = (tail_ + 1) % capacity_;
                ++count_;
            }
        }
        if (has_evicted) {
            if (vk_ && evicted.compute_slot != kNoComputeSlot) {
                vk_->wait_slot(evicted.compute_slot);
            }
            av_frame_free(&evicted.frame);
        }
        if (!was_closed) {
            cv_.notify_one();
        }
    }

    bool pop(EncodedInput &out) {
        std::unique_lock lk(mtx_);
        cv_.wait(lk, [this] { return closed_ || count_ > 0; });
        if (count_ == 0) return false;
        out = ring_[head_];
        head_ = (head_ + 1) % capacity_;
        --count_;
        return true;
    }

    ~EncodeFrameQueue() {
        // Free any leftover frames if encode_thread exited early due to an error
        while (count_ > 0) {
            EncodedInput item = ring_[head_];
            head_ = (head_ + 1) % capacity_;
            --count_;
            if (vk_ && item.compute_slot != kNoComputeSlot) {
                vk_->wait_slot(item.compute_slot);
            }
            av_frame_free(&item.frame);
        }
    }

    void close() {
        {
            std::lock_guard lk(mtx_);
            closed_ = true;
        }
        cv_.notify_all();
    }

    uint64_t dropped() const {
        std::lock_guard lk(mtx_);
        return dropped_;
    }

private:
    size_t capacity_;
    VulkanCompute *vk_ = nullptr;
    mutable std::mutex mtx_;
    std::condition_variable cv_;
    std::vector<EncodedInput> ring_;
    size_t head_ = 0;
    size_t tail_ = 0;
    size_t count_ = 0;
    bool closed_ = false;
    uint64_t dropped_ = 0;
};

struct SignalTermiosState {
    std::atomic<bool> active{false};
    termios orig{};
    termios raw{};
};
static_assert(std::atomic<bool>::is_always_lock_free, "SignalTermiosState::active must be lock-free");
SignalTermiosState g_tty_state{};

struct ScopedRawKeyReader {
    bool active = false;
    termios orig{};

    explicit ScopedRawKeyReader(bool enable) noexcept {
        if (enable && ::isatty(STDIN_FILENO) != 0 && ::tcgetattr(STDIN_FILENO, &orig) == 0) {
            termios raw = orig;
            raw.c_lflag &= ~static_cast<tcflag_t>(ICANON | ECHO);
            raw.c_cc[VMIN] = 0;
            raw.c_cc[VTIME] = 0;
            g_tty_state.orig = orig;
            g_tty_state.raw = raw;
            if (::tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0) {
                g_tty_state.active.store(true, std::memory_order_release);
                active = true;
            }
        }
    }

    void restore() noexcept {
        if (active) {
            g_tty_state.active.store(false, std::memory_order_release);
            ::tcsetattr(STDIN_FILENO, TCSANOW, &orig);
            active = false;
        }
    }

    ~ScopedRawKeyReader() {
        restore();
    }

    char poll_key() const noexcept {
        if (!active) return '\0';
        pollfd pfd{STDIN_FILENO, POLLIN, 0};
        if (::poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN) != 0) {
            char ch = '\0';
            if (::read(STDIN_FILENO, &ch, 1) == 1) return ch;
        }
        return '\0';
    }
};

}  // namespace

void restore_terminal_async_safe() noexcept {
    if (g_tty_state.active.load(std::memory_order_acquire)) {
        ::tcsetattr(STDIN_FILENO, TCSANOW, &g_tty_state.orig);
    }
}

void reenable_terminal_async_safe() noexcept {
    if (g_tty_state.active.load(std::memory_order_acquire)) {
        ::tcsetattr(STDIN_FILENO, TCSANOW, &g_tty_state.raw);
    }
}

std::expected<void, std::string> run_kms_pipeline(const Config &in_cfg, PipelineSignals &signals) {
    Config cfg = in_cfg;
    auto &stop_flag = signals.stop;

    auto kms_res = KmsCapture::open(cfg);
    if (!kms_res) return std::unexpected(kms_res.error());
    auto kms = std::move(*kms_res);

    const auto &disp = kms->display();
    const ResolvedGamut gamut = resolve_input_gamut(cfg, disp.edid_primaries);

    // Probe the first KMS frame BEFORE initializing Vulkan so missing CAP_SYS_ADMIN fails
    // instantaneously and exact scanout dimensions are known upfront.
    // Release its DMA-BUF FDs immediately after reading dimensions so frame 0 is grabbed fresh at base_ns.
    uint32_t src_w = 0;
    uint32_t src_h = 0;
    uint32_t initial_crtc_gamma_size = 0;
    bool initial_crtc_ctm = false;
    {
        auto probe_res = kms->grab_frame();
        if (!probe_res) return std::unexpected(probe_res.error());
        src_w = probe_res->plane_src.valid()
            ? static_cast<uint32_t>(probe_res->plane_src.width)
            : probe_res->primary.width;
        src_h = probe_res->plane_src.valid()
            ? static_cast<uint32_t>(probe_res->plane_src.height)
            : probe_res->primary.height;
        if (probe_res->crtc_color && probe_res->crtc_color->has_gamma) {
            initial_crtc_gamma_size = probe_res->crtc_color->gamma_lut.size;
            initial_crtc_ctm = probe_res->crtc_color->has_ctm;
        }
    }

    CropRect eff_crop{};
    if (cfg.crop.valid()) {
        if (static_cast<uint32_t>(cfg.crop.x) >= src_w || static_cast<uint32_t>(cfg.crop.y) >= src_h) {
            return std::unexpected(std::format(
                "Crop origin ({},{}) is outside display scanout ({}x{})",
                cfg.crop.x, cfg.crop.y, src_w, src_h));
        }
        eff_crop.x = cfg.crop.x;
        eff_crop.y = cfg.crop.y;
        eff_crop.width = std::min<int32_t>(cfg.crop.width, static_cast<int32_t>(src_w) - eff_crop.x);
        eff_crop.height = std::min<int32_t>(cfg.crop.height, static_cast<int32_t>(src_h) - eff_crop.y);
        if (eff_crop.width < 2 || eff_crop.height < 2) {
            return std::unexpected("Clamped crop region must be at least 2x2 pixels");
        }
    }

    const uint32_t active_w = eff_crop.valid() ? static_cast<uint32_t>(eff_crop.width) : src_w;
    const uint32_t active_h = eff_crop.valid() ? static_cast<uint32_t>(eff_crop.height) : src_h;
    uint32_t enc_w = cfg.out_width ? cfg.out_width : (active_w & ~1u);
    uint32_t enc_h = cfg.out_height ? cfg.out_height : (active_h & ~1u);

    // Probe target GPU Vulkan Video encode capabilities; fail early if the GPU has no encode extensions.
    ProfileTarget target{};
    target.width = enc_w;
    target.height = enc_h;
    target.refresh_hz = disp.refresh_hz;
    const auto gpu = probe_gpu_encode_support(cfg.device_index, cfg.device_explicit, disp.card_path);
    if (gpu.probed) {
        if (!gpu.has_any_codec()) {
            return std::unexpected(no_encode_support_error(gpu.device_name));
        }
        gpu.apply_to(target);
    }

    // Clamp or reject resolutions exceeding the selected codec's hardware maxCodedExtent.
    const bool codec_locked = cfg.codec_explicit || cfg.from_saved_defaults;
    const Codec planned_codec = codec_locked ? cfg.codec
        : best_codec_for(target).value_or(cfg.codec);
    const auto &planned_caps = target.caps_for(planned_codec);
    if (gpu.probed &&
        ((planned_caps.max_coded_width > 0 && enc_w > planned_caps.max_coded_width) ||
         (planned_caps.max_coded_height > 0 && enc_h > planned_caps.max_coded_height))) {
        auto [clamped_w, clamped_h] = clamp_resolution_to_encoder(
            enc_w, enc_h, planned_caps.max_coded_width, planned_caps.max_coded_height);
        if (cfg.out_width > 0 || cfg.out_height > 0) {
            return std::unexpected(std::format(
                "Requested output resolution {}x{} exceeds GPU encoder max coded extent {}x{} "
                "(try -s {}x{}).",
                enc_w, enc_h, planned_caps.max_coded_width, planned_caps.max_coded_height,
                clamped_w, clamped_h));
        }
        std::cerr << std::format(
            "[vkcap] Note: display {}x{} exceeds GPU encoder limit ({}x{}); scaling output to {}x{}.\n",
            enc_w, enc_h, planned_caps.max_coded_width, planned_caps.max_coded_height,
            clamped_w, clamped_h);
        enc_w = clamped_w;
        enc_h = clamped_h;
        target.width = enc_w;
        target.height = enc_h;
    }

    // Resolve effective HDR10 (ST.2084 PQ) mode from --hdr <off|auto|pq> and DRM HDR_OUTPUT_METADATA.
    bool hdr_pq = (cfg.hdr == HdrMode::Pq) || (cfg.hdr == HdrMode::Auto && disp.hdr_metadata.active);
    if (hdr_pq) {
        Codec eff_c = planned_codec;
        if (gpu.probed && !target.caps_for(eff_c).supports_10bit) {
            if (!codec_locked) {
                if (target.av1.supported && target.av1.supports_10bit) {
                    cfg.codec = Codec::Av1;
                    cfg.codec_explicit = true;
                    eff_c = Codec::Av1;
                } else if (target.hevc.supported && target.hevc.supports_10bit) {
                    cfg.codec = Codec::Hevc;
                    cfg.codec_explicit = true;
                    eff_c = Codec::Hevc;
                }
            }
            if (!target.caps_for(eff_c).supports_10bit) {
                if (cfg.hdr == HdrMode::Pq) {
                    return std::unexpected(
                        "HDR10 (--hdr pq) requires a 10-bit capable encoder (AV1 or HEVC with P010 support on this GPU).");
                }
                std::cerr << "[vkcap] Warning: HDR10 output detected on display, but selected GPU codec lacks 10-bit P010 support; falling back to SDR.\n";
                hdr_pq = false;
            }
        }
        if (hdr_pq) {
            cfg.pixfmt = PixelFormat::P010;
            cfg.pixfmt_explicit = true;
        }
    }

    // Tailor non-explicit profile parameters (codec, bitrate, FPS, QP, bit depth) to the
    // actual output resolution, display refresh rate, and GPU Vulkan Video capabilities.
    if (!cfg.from_saved_defaults) {
        auto adapt_res = adapt_config_to_target(cfg, target);
        if (!adapt_res) return std::unexpected(adapt_res.error());
    }
    if (hdr_pq) {
        cfg.pixfmt = PixelFormat::P010;
        cfg.color_space = ColorSpace::Bt2020;
        cfg.color_range = ColorRange::Limited;
        cfg.dither = false;
    }

    const bool want_audio = cfg.audio && (cfg.capture_system_audio || cfg.capture_mic);
    if (auto compat = check_container_compatibility(cfg.output_path, cfg.codec, want_audio, cfg.audio_codec)) {
        std::string lo_out = cfg.output_path;
        std::transform(lo_out.begin(), lo_out.end(), lo_out.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if ((lo_out.ends_with(".webm") || lo_out.ends_with(".ivf")) && cfg.codec != Codec::Av1) {
            return std::unexpected(*compat);
        }
        std::cerr << "[vkcap] Note: " << *compat << '\n';
    }

    auto vk_res = VulkanCompute::create(cfg, gamut.enabled && !hdr_pq, gamut.matrix, disp.card_path, hdr_pq);
    if (!vk_res) return std::unexpected(vk_res.error());
    auto vk = std::move(*vk_res);

    auto cfg_res = vk->configure_output(enc_w, enc_h);
    if (!cfg_res) return std::unexpected(cfg_res.error());

    // Start PipeWire low-latency audio capture if requested
    std::unique_ptr<AudioCapture> audio;
    if (want_audio) {
        AudioCaptureConfig acfg{};
        acfg.capture_system = cfg.capture_system_audio;
        acfg.capture_mic = cfg.capture_mic;
        acfg.mic_target = cfg.mic_device;
        acfg.system_gain = static_cast<float>(cfg.system_volume_pct / 100.0);
        acfg.mic_gain = static_cast<float>(cfg.mic_volume_pct / 100.0);
        acfg.verbose = cfg.verbose;
        auto ares = AudioCapture::start(acfg);
        if (!ares) {
            std::string lo_mic = cfg.mic_device;
            std::transform(lo_mic.begin(), lo_mic.end(), lo_mic.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (cfg.capture_mic && !lo_mic.empty() && lo_mic != "default") {
                return std::unexpected(ares.error());
            }
            std::cerr << "[vkcap] Warning: audio disabled (" << ares.error() << ")\n";
        } else {
            audio = std::move(*ares);
        }
    }

    auto enc_res = VideoEncoder::open(cfg, enc_w, enc_h, vk->hw_device_ref(), vk->hw_frames_ref(),
                                      audio != nullptr, hdr_pq, hdr_pq ? &disp.hdr_metadata : nullptr);
    if (!enc_res) return std::unexpected(enc_res.error());
    auto encoder = std::move(*enc_res);
    if (!encoder->audio_enabled()) {
        audio.reset();
    }

    auto acodec_label = [&]() -> std::string {
        switch (cfg.audio_codec) {
            case AudioCodec::Opus: return std::format("Opus {}k", cfg.audio_bitrate / 1000);
            case AudioCodec::Aac:  return std::format("AAC {}k", cfg.audio_bitrate / 1000);
            case AudioCodec::Flac: return "FLAC lossless";
        }
        return "Opus";
    };

    std::string audio_desc = "off";
    if (audio) {
        if (cfg.capture_system_audio && cfg.capture_mic) {
            audio_desc = std::format("{} (system {:.0f}% + mic:{} {:.0f}%)",
                                     acodec_label(), cfg.system_volume_pct,
                                     cfg.mic_device.empty() ? "default" : cfg.mic_device,
                                     cfg.mic_volume_pct);
        } else if (cfg.capture_system_audio) {
            audio_desc = std::format("{} (system {:.0f}%)", acodec_label(), cfg.system_volume_pct);
        } else {
            audio_desc = std::format("{} (mic:{} {:.0f}%)",
                                     acodec_label(),
                                     cfg.mic_device.empty() ? "default" : cfg.mic_device,
                                     cfg.mic_volume_pct);
        }
    }

    const char *vcodec_str = (encoder->active_codec() == Codec::Av1) ? "AV1"
                           : (encoder->active_codec() == Codec::Hevc) ? "HEVC" : "H.264";
    const std::string crop_str = eff_crop.valid()
        ? std::format(", crop {}x{}+{}+{}", eff_crop.width, eff_crop.height, eff_crop.x, eff_crop.y)
        : "";
    std::string extra_feats;
    if (hdr_pq) extra_feats += ", HDR10 PQ";
    if (cfg.sharp_chroma) extra_feats += ", sharp-chroma";
    if (cfg.sharpen > 0.001f && (enc_w != active_w || enc_h != active_h)) {
        extra_feats += std::format(", CAS {:.2f}", cfg.sharpen);
    }
    if (vk->scene_detect_enabled()) extra_feats += ", scene-cut";
    const std::string color_desc = hdr_pq
        ? (initial_crtc_gamma_size > 0
               ? std::format("HDR10 ST.2084 PQ BT.2020 (peak {:.0f} nits, CRTC GAMMA_LUT {}{})",
                             disp.hdr_metadata.max_display_nits, initial_crtc_gamma_size,
                             initial_crtc_ctm ? "+CTM" : "")
               : std::format("HDR10 ST.2084 PQ BT.2020 (peak {:.0f} nits, cursor {:.0f} nits, scRGB 1.0={:.0f} nits)",
                             disp.hdr_metadata.max_display_nits, cfg.hdr_sdr_nits, cfg.hdr_scrgb_nits))
        : gamut.description;
    if (encoder->replay_mode()) {
        std::cerr << std::format(
            "[vkcap] Instant Replay ({}s rolling buffer, {} {}x{}@{:.1f}Hz -> {}x{}, {} {}, CFR {}fps{}{}{})\n"
            "[vkcap] Color: {} | Audio: {}\n",
            cfg.replay_seconds, disp.connector_name, src_w, src_h, disp.refresh_hz, enc_w, enc_h,
            vcodec_str, cfg.pixfmt == PixelFormat::P010 ? "10-bit P010" : "8-bit NV12",
            cfg.fps, crop_str, cfg.capture_cursor ? ", hw-cursor" : "", extra_feats,
            color_desc, audio_desc);
        if (hdr_pq) {
            std::cerr << "[vkcap] HDR tip: for 1:1 playback brightness, set display HDR reference brightness to 203 nits (mpv: --vo=gpu-next --target-colorspace-hint).\n";
        }
        std::cerr << "[vkcap] Press 's'/Enter (or send SIGUSR2) to save replay, Ctrl+C to stop.\n";
    } else {
        std::cerr << std::format(
            "[vkcap] Recording {} ({} {}x{}@{:.1f}Hz -> {}x{}, {} {}, CFR {}fps{}{}{})\n"
            "[vkcap] Color: {} | Audio: {}\n",
            cfg.output_path, disp.connector_name, src_w, src_h, disp.refresh_hz, enc_w, enc_h,
            vcodec_str, cfg.pixfmt == PixelFormat::P010 ? "10-bit P010" : "8-bit NV12",
            cfg.fps, crop_str, cfg.capture_cursor ? ", hw-cursor" : "", extra_feats,
            color_desc, audio_desc);
        if (hdr_pq) {
            std::cerr << "[vkcap] HDR tip: for 1:1 playback brightness, set display HDR reference brightness to 203 nits (mpv: --vo=gpu-next --target-colorspace-hint).\n";
        }
        if (::isatty(STDIN_FILENO) != 0) {
            std::cerr << "[vkcap] Press 'p' to pause/resume, 'q' or Ctrl+C to stop.\n";
        }
    }

    EncodeFrameQueue encode_queue(cfg.queue_size, vk.get());
    std::mutex err_mtx;
    std::string async_err;

    auto record_err = [&](const std::string &e) {
        std::lock_guard lk(err_mtx);
        if (async_err.empty()) async_err = e;
        stop_flag.store(true, std::memory_order_release);
    };

    const auto start_wall = std::chrono::steady_clock::now();
    auto last_report = start_wall;
    uint64_t last_enc_frames = 0;
    std::atomic<int64_t> pause_offset_ns{0};

    // Stage 2: Dedicated Vulkan Video Encode thread (av1_vulkan on VCN)
    std::jthread encode_thread([&](std::stop_token) {
        pthread_setname_np(pthread_self(), "vkcap-enc");
        const bool use_scene_cut = vk->scene_detect_enabled();
        SceneCutDetector scene_det(cfg.fps, encoder->effective_idr_interval());
        EncodedInput item{};
        while (encode_queue.pop(item)) {
            SceneStats scene_stats{};
            if (item.compute_slot != kNoComputeSlot) {
                vk->wait_slot(item.compute_slot, use_scene_cut ? &scene_stats : nullptr);
            }
            const bool force_kf = use_scene_cut && scene_det.update(scene_stats);
            auto enc_err = encoder->encode_frame(item.frame, item.pts_ticks, force_kf);
            av_frame_free(&item.frame);
            if (!enc_err) {
                record_err(enc_err.error());
                break;
            }

            auto now = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double>(now - last_report).count();
            if (dt >= 1.0) {
                auto est = encoder->stats();
                auto cst = vk->stats();
                double inst_fps = static_cast<double>(est.frames_submitted - last_enc_frames) / dt;
                double pause_sec = static_cast<double>(pause_offset_ns.load(std::memory_order_relaxed)) / 1e9;
                double elapsed_total = std::max(
                    0.0, std::chrono::duration<double>(now - start_wall).count() - pause_sec);
                double mbps = elapsed_total > 0.0
                    ? (static_cast<double>(est.bytes_written) * 8.0 / 1'000'000.0) / elapsed_total
                    : 0.0;
                double avg_comp_ms = cst.frames_processed > 0
                    ? (static_cast<double>(cst.total_compute_ns) / static_cast<double>(cst.frames_processed)) / 1e6
                    : 0.0;
                if (encoder->replay_mode()) {
                    auto rst = encoder->replay_stats();
                    std::lock_guard log_lk(stderr_mutex());
                    std::cerr << std::format(
                        "\r[vkcap] REPLAY | {:.1f} fps | buf {:.1f}s ({:.1f} MiB) | saved {} | compute {:.2f} ms/f   ",
                        inst_fps, rst.buffered_sec,
                        static_cast<double>(rst.buffered_bytes) / (1024.0 * 1024.0),
                        rst.clips_saved, avg_comp_ms)
                              << std::flush;
                } else {
                    const int total_sec = static_cast<int>(elapsed_total);
                    const int hrs = total_sec / 3600;
                    const int mins = (total_sec % 3600) / 60;
                    const int secs = total_sec % 60;
                    const std::string time_str = (hrs > 0)
                        ? std::format("{}:{:02d}:{:02d}", hrs, mins, secs)
                        : std::format("{:02d}:{:02d}", mins, secs);
                    const double mib = static_cast<double>(est.bytes_written) / (1024.0 * 1024.0);
                    std::lock_guard log_lk(stderr_mutex());
                    std::cerr << std::format(
                        "\r[vkcap] {} | {:.1f} fps | {} frames | {} dropped | {:.2f} Mbps ({:.1f} MiB) | compute {:.2f} ms/f   ",
                        time_str, inst_fps, est.frames_submitted, encode_queue.dropped(), mbps, mib, avg_comp_ms)
                              << std::flush;
                }
                last_enc_frames = est.frames_submitted;
                last_report = now;
            }
        }
    });

    // Stage 1: Precision clock-paced KMS grab (with optional non-blocking vblank phase-lock)
    pthread_setname_np(pthread_self(), "vkcap");
    ::prctl(PR_SET_TIMERSLACK, 1, 0, 0, 0);
    // Modest priority boost for capture timer thread so heavy 100%-CPU games don't jitter wakeups
    (void)::setpriority(PRIO_PROCESS, static_cast<id_t>(::gettid()), -5);

    const int64_t base_ns = monotonic_now_ns();
    FramePacer pacer(base_ns, cfg.fps, disp.refresh_hz);
    std::atomic<bool> pause_updating{false};
    int64_t frame_idx = 0;

    if (pacer.vblank_lock_eligible()) {
        if (auto vb = kms->query_vblank_ns()) {
            pacer.observe_vblank(*vb, 1, base_ns, 0);
        }
    }

    // Stage 1b: Wall-clock mastered audio encoder thread (locked to immutable base_ns)
    // Reads with a ~42.7 ms wall-clock cushion matching AdaptiveAudioBuffer::kDefaultTargetCushion
    // so 256/512/960/1024/2048-frame PipeWire quanta are always ready at pts=0 (exact 0 ms A/V sync).
    std::atomic<bool> audio_stop{false};
    std::jthread audio_thread;
    if (audio) {
        audio->reset_sync();
        const int a_frame_sz = encoder->audio_frame_size();
        const uint32_t a_rate = audio->sample_rate();
        const int64_t audio_cushion_ns =
            (static_cast<int64_t>(AdaptiveAudioBuffer::kDefaultTargetCushion) * 1'000'000'000LL) /
            static_cast<int64_t>(a_rate);
        audio_thread = std::jthread([&, base_ns, a_frame_sz, a_rate, audio_cushion_ns](std::stop_token) {
            pthread_setname_np(pthread_self(), "vkcap-aenc");
            ::prctl(PR_SET_TIMERSLACK, 1, 0, 0, 0);
            (void)::setpriority(PRIO_PROCESS, static_cast<id_t>(::gettid()), -5);
            std::vector<float> pcm(static_cast<size_t>(a_frame_sz) * 2);
            int64_t a_idx = 0;
            bool was_paused = false;
            while (!audio_stop.load(std::memory_order_acquire) &&
                   !stop_flag.load(std::memory_order_acquire)) {
                if (signals.paused.load(std::memory_order_acquire) ||
                    pause_updating.load(std::memory_order_acquire)) {
                    // Keep ring tracking live audio with enough headroom for large encoder frames (FLAC 4608)
                    was_paused = true;
                    audio->drain_while_paused(static_cast<size_t>(a_frame_sz));
                    sleep_until_monotonic_ns(monotonic_now_ns() + 10'000'000LL, stop_flag);
                    continue;
                }
                const int64_t total_samples = (a_idx + 1) * static_cast<int64_t>(a_frame_sz);
                const int64_t rate64 = static_cast<int64_t>(a_rate);
                const int64_t sample_end_ns = (total_samples / rate64) * 1'000'000'000LL +
                                              ((total_samples % rate64) * 1'000'000'000LL) / rate64;
                const int64_t target_ns = base_ns + pause_offset_ns.load(std::memory_order_acquire) +
                    sample_end_ns + audio_cushion_ns;
                if (was_paused) {
                    const int64_t rem_ns = std::max<int64_t>(0, target_ns - monotonic_now_ns());
                    const int64_t rem_frames = (rem_ns * rate64) / 1'000'000'000LL;
                    const size_t extra = (rem_frames < a_frame_sz)
                        ? static_cast<size_t>(a_frame_sz - rem_frames) : 0u;
                    audio->resume_sync(extra);
                    was_paused = false;
                }
                if (monotonic_now_ns() < target_ns) {
                    sleep_until_monotonic_ns(target_ns, stop_flag);
                }
                if (audio_stop.load(std::memory_order_acquire) ||
                    stop_flag.load(std::memory_order_acquire)) {
                    break;
                }
                if (signals.paused.load(std::memory_order_acquire) ||
                    pause_updating.load(std::memory_order_acquire)) {
                    continue;
                }
                audio->read_mixed_frames(pcm.data(), static_cast<size_t>(a_frame_sz));
                auto aerr = encoder->encode_audio_samples(
                    pcm.data(), a_frame_sz, a_idx * static_cast<int64_t>(a_frame_sz));
                if (!aerr) {
                    record_err(aerr.error());
                    break;
                }
                ++a_idx;
            }
        });
    }

    // Grab and submit a fresh frame 0 right at base_ns (never a stale pre-Vulkan probe frame)
    AVFrame *last_submitted_frame = nullptr;
    auto update_last_frame = [&](AVFrame *src_frame) {
        if (last_submitted_frame) av_frame_free(&last_submitted_frame);
        last_submitted_frame = av_frame_clone(src_frame);
    };
    auto apply_clamped_crop = [&](KmsFrame &kf) {
        if (!eff_crop.valid()) return;
        const int32_t base_x = kf.plane_src.valid() ? kf.plane_src.x : 0;
        const int32_t base_y = kf.plane_src.valid() ? kf.plane_src.y : 0;
        const int32_t base_w = kf.plane_src.valid() ? kf.plane_src.width : static_cast<int32_t>(kf.primary.width);
        const int32_t base_h = kf.plane_src.valid() ? kf.plane_src.height : static_cast<int32_t>(kf.primary.height);
        if (eff_crop.x < base_w && eff_crop.y < base_h) {
            CropRect c{};
            c.x = base_x + eff_crop.x;
            c.y = base_y + eff_crop.y;
            c.width = std::min(eff_crop.width, base_w - eff_crop.x);
            c.height = std::min(eff_crop.height, base_h - eff_crop.y);
            if (c.width >= 2 && c.height >= 2) kf.crop = c;
        }
    };

    uint32_t last_src_w = src_w;
    uint32_t last_src_h = src_h;
    bool last_hdr_active = disp.hdr_metadata.active;
    auto check_hdr_modeset = [&]() {
        if (auto cur_hdr = kms->query_hdr_active(); cur_hdr && *cur_hdr != last_hdr_active) {
            last_hdr_active = *cur_hdr;
            if (*cur_hdr && !hdr_pq) {
                std::lock_guard log_lk(stderr_mutex());
                std::cerr << "\n[vkcap] Warning: display switched to HDR10 mid-recording (stream is SDR); "
                             "restart vkcap to record in HDR10.\n"
                          << std::flush;
            } else if (!*cur_hdr && hdr_pq) {
                std::lock_guard log_lk(stderr_mutex());
                std::cerr << "\n[vkcap] Warning: display switched to SDR mid-recording (stream is HDR10); "
                             "restart vkcap to record in SDR.\n"
                          << std::flush;
            }
        }
    };

    if (!stop_flag.load(std::memory_order_acquire)) {
        bool unused_dup = false;
        const uint64_t vb0_seq = kms->query_vblank().transform([](auto v) { return v.sequence; }).value_or(0);
        auto frame0_res = kms->grab_frame_dedup(vb0_seq, unused_dup);
        if (frame0_res) {
            apply_clamped_crop(*frame0_res);
            auto gpu_res = vk->submit_frame(*frame0_res);
            if (!gpu_res) {
                record_err(gpu_res.error());
            } else {
                update_last_frame(gpu_res->frame);
                encode_queue.push(gpu_res->frame, frame_idx++, gpu_res->slot_idx);
            }
        }
    }

    ScopedRawKeyReader key_reader(true);
    const int64_t end_ns = (cfg.duration_sec > 0.0)
        ? (base_ns + static_cast<int64_t>(cfg.duration_sec * 1e9))
        : 0;

    uint64_t stall_skips = 0;
    uint64_t kms_misses = 0;
    uint64_t consecutive_kms_misses = 0;
    uint64_t dup_reused = 0;
    int64_t max_wake_jitter_ns = 0;
    int64_t sum_wake_jitter_ns = 0;
    uint64_t wake_samples = 0;

    while (!stop_flag.load(std::memory_order_acquire)) {
        // Check non-blocking terminal keypresses (~6 Hz, zero overhead; active on any TTY)
        if (key_reader.active && (frame_idx % 10) == 0) {
            const char ch = key_reader.poll_key();
            if (encoder->replay_mode() && (ch == 's' || ch == 'S' || ch == '\n' || ch == ' ')) {
                signals.save_replay.store(true, std::memory_order_release);
            } else if (ch == 'p' || ch == 'P') {
                bool cur = signals.paused.load(std::memory_order_relaxed);
                while (!signals.paused.compare_exchange_weak(
                    cur, !cur, std::memory_order_acq_rel, std::memory_order_relaxed)) {}
            } else if (ch == 'q' || ch == 'Q') {
                stop_flag.store(true, std::memory_order_release);
                break;
            }
        }

        // Trigger zero-copy async replay save on SIGUSR2 or keypress
        if (encoder->replay_mode() && signals.save_replay.exchange(false, std::memory_order_acq_rel)) {
            auto sres = encoder->save_replay_async();
            std::lock_guard log_lk(stderr_mutex());
            if (!sres) {
                std::cerr << "\n[vkcap] Replay save skipped: " << sres.error() << '\n' << std::flush;
            } else {
                std::cerr << "\n[vkcap] Saving replay -> '" << *sres << "'...\n" << std::flush;
            }
        }

        // Handle SIGUSR1 / 'p' pause/resume cleanly while preserving continuous A/V timestamps
        if (signals.paused.load(std::memory_order_acquire)) {
            pause_updating.store(true, std::memory_order_release);
            const int64_t p_start = monotonic_now_ns();
            {
                std::lock_guard log_lk(stderr_mutex());
                std::cerr << (key_reader.active
                    ? "\n[vkcap] Paused (press 'p' or send SIGUSR1 to resume, 'q'/Ctrl+C to stop)...\n"
                    : "\n[vkcap] Paused (send SIGUSR1 to resume)...\n")
                          << std::flush;
            }
            while (signals.paused.load(std::memory_order_acquire) &&
                   !stop_flag.load(std::memory_order_acquire)) {
                if (key_reader.active) {
                    const char ch = key_reader.poll_key();
                    if (ch == 'p' || ch == 'P') {
                        signals.paused.store(false, std::memory_order_release);
                        break;
                    } else if (ch == 'q' || ch == 'Q') {
                        stop_flag.store(true, std::memory_order_release);
                        break;
                    }
                }
                sleep_until_monotonic_ns(monotonic_now_ns() + 15'000'000LL, stop_flag);
            }
            if (stop_flag.load(std::memory_order_acquire)) {
                pause_updating.store(false, std::memory_order_release);
                break;
            }
            const int64_t p_dur = monotonic_now_ns() - p_start;
            pause_offset_ns.fetch_add(p_dur, std::memory_order_release);
            if (last_submitted_frame) av_frame_free(&last_submitted_frame);
            pacer.on_resume();
            // Release audio thread only after pause_offset_ns is committed (vkcap-aenc runs resume_sync() itself)
            pause_updating.store(false, std::memory_order_release);
            {
                std::lock_guard log_lk(stderr_mutex());
                std::cerr << "[vkcap] Resumed.\n" << std::flush;
            }
            continue;
        }

        const int64_t p_off = pause_offset_ns.load(std::memory_order_relaxed);
        int64_t now_ns = monotonic_now_ns();
        if (end_ns > 0 && now_ns >= (end_ns + p_off)) {
            break;
        }
        const int64_t target_ns = pacer.next_target_ns(frame_idx, p_off);
        if (now_ns < target_ns) {
            sleep_until_monotonic_ns(target_ns, stop_flag);
            const int64_t wake_ns = monotonic_now_ns();
            const int64_t late_ns = std::max<int64_t>(0, wake_ns - target_ns);
            max_wake_jitter_ns = std::max(max_wake_jitter_ns, late_ns);
            sum_wake_jitter_ns += late_ns;
            ++wake_samples;
            now_ns = wake_ns;
        } else {
            // Stall recovery: advance frame_idx to wall-clock tick without shifting base_ns
            const int64_t prev_idx = frame_idx;
            if (pacer.recover_if_stalled(frame_idx, now_ns, p_off)) {
                stall_skips += static_cast<uint64_t>(frame_idx - prev_idx);
            }
        }

        if (stop_flag.load(std::memory_order_acquire)) break;

        uint64_t cur_vb_seq = 0;
        if (auto vb = kms->query_vblank()) {
            cur_vb_seq = vb->sequence;
            if (pacer.vblank_lock_eligible()) {
                pacer.observe_vblank(vb->ns, frame_idx, now_ns, p_off);
            }
        }

        bool unchanged = false;
        // Disable dedup whenever last_submitted_frame is null (e.g. first frame after resume)
        // so grab_frame_dedup never returns an empty KmsFrame{}.
        auto frame_res = kms->grab_frame_dedup(last_submitted_frame ? cur_vb_seq : 0u, unchanged);
        if (!frame_res) {
            // Brief transient miss during mode-set / fullscreen transition: refresh mode Hz
            // and clone the last frame to preserve strict CFR continuity (zero PTS gaps).
            if (cfg.verbose) {
                std::lock_guard log_lk(stderr_mutex());
                std::cerr << "\n[kms] transient grab miss: " << frame_res.error() << '\n';
            }
            if (auto hz = kms->query_refresh_hz()) {
                pacer.update_refresh_hz(*hz);
            }
            check_hdr_modeset();
            ++kms_misses;
            ++consecutive_kms_misses;
            if (consecutive_kms_misses == static_cast<uint64_t>(std::max<uint32_t>(1u, cfg.fps)) * 5u) {
                std::lock_guard log_lk(stderr_mutex());
                std::cerr << "\n[vkcap] Warning: display scanout unavailable for 5s (DPMS off or disconnected?); holding last frame.\n"
                          << std::flush;
            }
            if (last_submitted_frame) {
                if (AVFrame *dup = av_frame_clone(last_submitted_frame)) {
                    ++dup_reused;
                    encode_queue.push(dup, frame_idx++, kNoComputeSlot);
                    continue;
                }
            }
            frame_idx++;
            continue;
        }
        consecutive_kms_misses = 0;

        if (unchanged) {
            // Zero-compute duplicate-frame reuse: display did not flip & cursor did not move
            if (last_submitted_frame) {
                if (AVFrame *dup = av_frame_clone(last_submitted_frame)) {
                    ++dup_reused;
                    encode_queue.push(dup, frame_idx++, kNoComputeSlot);
                    continue;
                }
            }
            // Fallback if av_frame_clone failed: re-grab full frame so empty KmsFrame{} never reaches Vulkan
            frame_res = kms->grab_frame();
            if (!frame_res) {
                ++kms_misses;
                frame_idx++;
                continue;
            }
        }

        // Detect mid-recording fullscreen modeset / resolution change and adapt pacer refresh rate
        const uint32_t cur_src_w = frame_res->plane_src.valid()
            ? static_cast<uint32_t>(frame_res->plane_src.width)
            : frame_res->primary.width;
        const uint32_t cur_src_h = frame_res->plane_src.valid()
            ? static_cast<uint32_t>(frame_res->plane_src.height)
            : frame_res->primary.height;
        if (cur_src_w != last_src_w || cur_src_h != last_src_h) {
            last_src_w = cur_src_w;
            last_src_h = cur_src_h;
            if (auto hz = kms->query_refresh_hz()) {
                pacer.update_refresh_hz(*hz);
            }
            check_hdr_modeset();
        } else if (cfg.fps > 0 && (frame_idx % static_cast<int64_t>(cfg.fps)) == 0) {
            check_hdr_modeset();
        }
        apply_clamped_crop(*frame_res);

        auto gpu_res = vk->submit_frame(*frame_res);
        if (!gpu_res) {
            record_err(gpu_res.error());
            break;
        }
        update_last_frame(gpu_res->frame);
        encode_queue.push(gpu_res->frame, frame_idx++, gpu_res->slot_idx);
    }

    // Restore terminal cooked/echo mode immediately so a second Ctrl+C during finalization cannot leave it raw
    key_reader.restore();

    if (last_submitted_frame) av_frame_free(&last_submitted_frame);

    audio_stop.store(true, std::memory_order_release);
    if (audio_thread.joinable()) audio_thread.join();
    encode_queue.close();
    encode_thread.join();

    std::cerr << "\n";
    auto fin = encoder->finish();
    if (!fin) return std::unexpected(fin.error());

    auto est = encoder->stats();
    auto cst = vk->stats();
    const double pause_sec = static_cast<double>(pause_offset_ns.load(std::memory_order_relaxed)) / 1e9;
    const double elapsed = std::max(
        0.0,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start_wall).count() - pause_sec);
    const double avg_fps = elapsed > 0.0 ? static_cast<double>(est.frames_submitted) / elapsed : 0.0;
    const double avg_comp_ms = cst.frames_processed > 0
        ? (static_cast<double>(cst.total_compute_ns) / static_cast<double>(cst.frames_processed)) / 1e6
        : 0.0;
    const uint64_t total_dropped = encode_queue.dropped() + stall_skips + kms_misses;
    if (encoder->replay_mode()) {
        auto rst = encoder->replay_stats();
        std::cerr << std::format(
            "[vkcap] Instant Replay stopped ({} frames buffered, {:.1f}s, {} clip(s) saved, compute {:.2f} ms/f)\n",
            est.frames_submitted, elapsed, rst.clips_saved, avg_comp_ms);
    } else {
        std::cerr << std::format(
            "[vkcap] Saved '{}' ({} frames, {:.1f}s, {:.1f} avg fps, {} dropped, {:.2f} MiB, compute {:.2f} ms/f)\n",
            cfg.output_path, est.frames_submitted, elapsed, avg_fps, total_dropped,
            static_cast<double>(est.bytes_written) / (1024.0 * 1024.0), avg_comp_ms);
    }
    if (cfg.verbose) {
        const double avg_jitter_us = wake_samples > 0
            ? (static_cast<double>(sum_wake_jitter_ns) / static_cast<double>(wake_samples)) / 1000.0
            : 0.0;
        const double max_jitter_us = static_cast<double>(max_wake_jitter_ns) / 1000.0;
        std::cerr << std::format(
            "[pacing] wake jitter avg {:.1f} us / max {:.1f} us | dup_reused={} stall_skips={} kms_misses={} q_drops={} vb_wraps={} (1/{})\n",
            avg_jitter_us, max_jitter_us, dup_reused, stall_skips, kms_misses,
            encode_queue.dropped(), pacer.vblank_wraps(), pacer.vblank_denominator());
        if (audio) {
            const auto ast = audio->stats();
            std::cerr << std::format(
                "[audio] sync skew={:+} ppm | underruns={} overrun_trims={}\n",
                ast.ratio_ppm, ast.underruns, ast.overrun_trims);
        }
    }

    std::lock_guard lk(err_mtx);
    if (!async_err.empty()) return std::unexpected(async_err);
    return {};
}

}  // namespace vkcap
