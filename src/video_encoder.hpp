#pragma once

#include "cli.hpp"
#include "types.hpp"

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>

extern "C" {
#include <libavutil/buffer.h>
#include <libavutil/frame.h>
}

namespace vkcap {

struct EncoderStats {
    uint64_t frames_submitted = 0;
    uint64_t packets_written = 0;
    uint64_t bytes_written = 0;
};

struct ReplayStats {
    uint64_t buffered_bytes = 0;
    double buffered_sec = 0.0;
    uint64_t clips_saved = 0;
};

/// Lightweight CPU evaluator for GPU-computed 16x9 spatial luma grid + Y/Cb/Cr histogram stats.
/// Runs on the encode thread after wait_slot() with zero extra GPU sync or VRAM stalls.
class SceneCutDetector {
public:
    explicit SceneCutDetector(uint32_t fps = 60, uint32_t max_gop = 0) noexcept;

    /// Evaluates GPU scene statistics for the current frame.
    /// Returns true if a scene cut was detected and an immediate IDR keyframe should be forced.
    bool update(const SceneStats &stats) noexcept;

    uint32_t min_gop() const noexcept { return min_gop_; }
    uint32_t max_gop() const noexcept { return max_gop_; }
    uint64_t cuts_detected() const noexcept { return cuts_detected_; }
    float last_score() const noexcept { return last_score_; }

private:
    uint32_t min_gop_ = 30;
    uint32_t max_gop_ = 0;
    uint32_t frames_since_kf_ = 0;
    bool has_prev_ = false;
    std::array<float, SceneStats::kGridCells> prev_grid_{};
    std::array<float, SceneStats::kHistBins> prev_hist_{};
    std::array<float, SceneStats::kChromaBins> prev_cb_{};
    std::array<float, SceneStats::kChromaBins> prev_cr_{};
    float ema_score_ = 0.04f;
    float last_score_ = 0.0f;
    uint64_t cuts_detected_ = 0;
};

class VideoEncoder {
public:
    VideoEncoder() = default;
    ~VideoEncoder();

    VideoEncoder(const VideoEncoder &) = delete;
    VideoEncoder &operator=(const VideoEncoder &) = delete;

    static std::expected<std::unique_ptr<VideoEncoder>, std::string> open(
        const Config &cfg,
        uint32_t width,
        uint32_t height,
        AVBufferRef *hw_device_ref,
        AVBufferRef *hw_frames_ref,
        bool enable_audio = false,
        bool hdr_pq = false,
        const HdrMetadata *hdr_meta = nullptr);

    std::expected<void, std::string> encode_frame(AVFrame *frame, int64_t pts_ticks, bool force_keyframe = false);
    std::expected<void, std::string> encode_audio_samples(const float *interleaved_stereo,
                                                          int nb_samples,
                                                          int64_t pts_samples);
    std::expected<void, std::string> finish();

    bool audio_enabled() const noexcept;
    int audio_frame_size() const noexcept;
    Codec active_codec() const noexcept;
    uint32_t effective_idr_interval() const noexcept;
    bool replay_mode() const noexcept;
    ReplayStats replay_stats() const noexcept;
    /// Takes an O(1) zero-copy refcounted snapshot of the rolling replay buffer and muxes it
    /// to disk on a low-priority background thread without interrupting live capture/encoding.
    std::expected<std::string, std::string> save_replay_async(std::string_view out_path_override = {});
    EncoderStats stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vkcap
