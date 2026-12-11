#include "audio_capture.hpp"
#include "cli.hpp"
#include "color_math.hpp"
#include "interactive.hpp"
#include "kms_capture.hpp"
#include "pipeline.hpp"
#include "privileges.hpp"
#include "types.hpp"
#include "user_config.hpp"
#include "video_encoder.hpp"
#include "vulkan_compute.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <libdrm/drm_fourcc.h>
#include <sstream>
#include <unistd.h>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/mastering_display_metadata.h>
}

using namespace vkcap;

namespace {

void check(bool cond, const char *msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        std::exit(1);
    }
}

void test_cli_and_privileges() {
    (void)init_least_privilege();

    const char *argv[] = {
        "vkcap", "-D", "DP-1", "-o", "out.mp4", "-f", "120", "-s", "2560x1440",
        "--pixfmt", "p010", "--rc", "vbr", "-b", "35M", "--no-cursor"
    };
    auto cfg = parse_args(static_cast<int>(std::size(argv)), const_cast<char **>(argv));
    check(cfg.has_value(), "parse_args valid flags");
    check(cfg->display == "DP-1", "display DP-1");
    check(cfg->output_path == "out.mp4", "output_path");
    check(cfg->fps == 120, "fps 120");
    check(cfg->out_width == 2560 && cfg->out_height == 1440, "scale");
    check(cfg->pixfmt == PixelFormat::P010, "pixfmt p010");
    check(!cfg->capture_cursor, "no-cursor");

    // Verify resolution shorthand presets and tilde path expansion
    {
        auto r1 = parse_resolution("1080p");
        check(r1.has_value() && r1->first == 1920 && r1->second == 1080, "parse_resolution 1080p");
        auto r2 = parse_resolution("4K");
        check(r2.has_value() && r2->first == 3840 && r2->second == 2160, "parse_resolution 4K");
        if (const char *home = std::getenv("HOME"); home && home[0] != '\0') {
            check(expand_user_path("~/Videos/test.mkv") == std::string(home) + "/Videos/test.mkv",
                  "expand_user_path ~/");
        }
        check(expand_user_path("relative.mkv") == "relative.mkv", "expand_user_path relative unchanged");

        auto cr = parse_crop("1920x1080+320+180");
        check(cr.has_value() && cr->width == 1920 && cr->height == 1080 && cr->x == 320 && cr->y == 180,
              "parse_crop valid");
        check(!parse_crop("1920x1080").has_value(), "reject crop without +X+Y");
        check(!parse_crop("0x1080+0+0").has_value(), "reject zero-width crop");

        const char *argv_ir[] = {"vkcap", "--instant-replay", "--crop", "1280x720+100+50", "-o", "rep.mkv"};
        auto cir = parse_args(static_cast<int>(std::size(argv_ir)), const_cast<char **>(argv_ir));
        check(cir.has_value() && cir->replay_seconds == 30, "--instant-replay defaults to 30s");
        check(cir->crop.valid() && cir->crop.width == 1280 && cir->crop.x == 100, "--crop parsed");

        const char *argv_ir2[] = {"vkcap", "--instant-replay", "60", "-o", "rep.mkv"};
        auto cir2 = parse_args(static_cast<int>(std::size(argv_ir2)), const_cast<char **>(argv_ir2));
        check(cir2.has_value() && cir2->replay_seconds == 60, "--instant-replay 60");

        // Verify base_defaults seeding + explicit CLI override
        Config base_def;
        base_def.fps = 120;
        base_def.display = "DP-2";
        base_def.capture_mic = true;
        base_def.mic_volume_pct = 180.0;
        base_def.duration_sec = 45.0;  // Should be cleared when seeding replay defaults
        const char *argv_ir3[] = {"vkcap", "--instant-replay", "--fps", "90"};
        auto cir3 = parse_args(static_cast<int>(std::size(argv_ir3)), const_cast<char **>(argv_ir3), &base_def);
        check(cir3.has_value() && cir3->replay_seconds == 30, "base_defaults + --instant-replay");
        check(cir3->display == "DP-2" && cir3->capture_mic && std::abs(cir3->mic_volume_pct - 180.0) < 1e-6,
              "base_defaults preserved");
        check(cir3->fps == 90 && cir3->duration_sec == 0.0, "explicit --fps overrides base_defaults and duration cleared");

        // Verify hardware- and display-aware adaptive profile scaling
        {
            // Fractional & low refresh-rate handling (59.998Hz -> 60, 29.97Hz -> 30, 74.97Hz -> 75, 119.88Hz -> 120)
            check(recommended_standard_fps(59.998) == 60, "59.998 Hz -> 60 fps");
            check(recommended_standard_fps(59.94) == 60, "59.94 Hz -> 60 fps");
            check(recommended_standard_fps(29.97) == 30, "29.97 Hz -> 30 fps");
            check(recommended_standard_fps(30.0) == 30, "30 Hz -> 30 fps");
            check(recommended_standard_fps(50.0) == 50, "50 Hz -> 50 fps");
            check(recommended_gameplay_fps(59.998) == 60, "gameplay 59.998 Hz -> 60 fps");
            check(recommended_gameplay_fps(74.97) == 75, "gameplay 74.97 Hz -> 75 fps");
            check(recommended_gameplay_fps(89.9) == 90, "gameplay 89.9 Hz -> 90 fps");
            check(recommended_gameplay_fps(119.88) == 120, "gameplay 119.88 Hz -> 120 fps");

            // 720p @ 59.998Hz on a GPU without AV1 (HEVC + 10-bit supported)
            ProfileTarget hevc_720p{};
            hevc_720p.width = 1280; hevc_720p.height = 720; hevc_720p.refresh_hz = 59.998;
            hevc_720p.av1.supported = false;
            hevc_720p.hevc.supported = true; hevc_720p.hevc.supports_10bit = true;
            hevc_720p.h264.supported = true;
            Config c_def{}, c_gp{}, c_m{}, c_d{};
            check(apply_profile(c_def, "default", hevc_720p).has_value(), "apply default hevc 720p");
            check(c_def.codec == Codec::Hevc && c_def.fps == 60 &&
                  c_def.bitrate <= 10'000'000 && c_def.bitrate >= 6'000'000,
                  "720p non-AV1 selects HEVC @ 60fps with ~8M VBR");
            check(apply_profile(c_gp, "gameplay", hevc_720p).has_value(), "apply gameplay hevc 720p");
            check(c_gp.fps == 60 && c_gp.codec == Codec::Hevc, "59.998Hz display caps gameplay profile to 60 fps");
            check(apply_profile(c_m, "master", hevc_720p).has_value(), "apply master hevc 720p");
            check(c_m.codec == Codec::Hevc && c_m.pixfmt == PixelFormat::P010 && c_m.qp == 18,
                  "HEVC master uses valid HEVC QP 18 + P010");
            check(apply_profile(c_d, "desktop", hevc_720p).has_value(), "apply desktop hevc 720p");
            check(c_d.codec == Codec::Hevc && c_d.qp == 26 && c_d.idr_interval == 240,
                  "HEVC desktop uses valid HEVC QP 26 + 4s GOP");

            // 1080p @ 30Hz TV panel: standard & gameplay both step down to 30 fps, 4s GOP = 120
            ProfileTarget tv_30hz{};
            tv_30hz.width = 1920; tv_30hz.height = 1080; tv_30hz.refresh_hz = 29.97;
            Config c30_def{}, c30_comp{};
            check(apply_profile(c30_def, "default", tv_30hz).has_value(), "apply default 30Hz");
            check(c30_def.fps == 30 && c30_def.bitrate < 10'000'000, "30Hz monitor steps down to 30 fps & lower bitrate");
            check(apply_profile(c30_comp, "compact", tv_30hz).has_value(), "apply compact 30Hz");
            check(c30_comp.fps == 30 && c30_comp.idr_interval == 120, "30Hz 4s GOP scales to 120 frames");

            // 4K @ 144Hz on AV1 GPU with max_hw_bitrate cap
            ProfileTarget av1_4k{};
            av1_4k.width = 3840; av1_4k.height = 2160; av1_4k.refresh_hz = 144.0;
            av1_4k.av1.max_hw_bitrate = 80'000'000;
            Config c4k_def{}, c4k_gp{};
            check(apply_profile(c4k_def, "default", av1_4k).has_value(), "apply default 4k");
            check(c4k_def.codec == Codec::Av1 && c4k_def.bitrate >= 32'000'000 && c4k_def.bitrate <= 42'000'000,
                  "4K AV1 default scales bitrate up (~37M)");
            check(apply_profile(c4k_gp, "gameplay", av1_4k).has_value(), "apply gameplay 4k");
            check(c4k_gp.fps == 120 && c4k_gp.max_bitrate == 80'000'000, "4K120 ceiling clamped to max_hw_bitrate");

            // Driver that lacks VBR (CQP-only) and lacks 10-bit P010
            ProfileTarget cqp_only{};
            cqp_only.width = 1920; cqp_only.height = 1080; cqp_only.refresh_hz = 60.0;
            cqp_only.av1.supported = false;
            cqp_only.hevc.supported = true;
            cqp_only.hevc.supports_10bit = false;
            cqp_only.hevc.supports_vbr = false;
            cqp_only.hevc.supports_cqp = true;
            cqp_only.hevc.max_quality_levels = 1;
            cqp_only.h264.supported = true;
            Config cc_def{}, cc_10{};
            check(apply_profile(cc_def, "default", cqp_only).has_value(), "apply default cqp-only");
            check(cc_def.rc == RateControl::Cqp && cc_def.qp == 22, "VBR-unsupported GPU falls back to CQP");
            check(apply_profile(cc_10, "gameplay-10bit", cqp_only).has_value(), "apply 10bit on 8bit-only HEVC");
            check(cc_10.pixfmt == PixelFormat::Nv12 && cc_10.dither && cc_10.quality == 0,
                  "8-bit-only HEVC falls back to NV12+dither and clamps quality to 0");

            // Zero encode extensions: must fail cleanly with informative error
            ProfileTarget no_enc{};
            no_enc.av1.supported = false;
            no_enc.hevc.supported = false;
            no_enc.h264.supported = false;
            no_enc.gpu_name = "Test Software GPU";
            check(!best_codec_for(no_enc).has_value(), "no_enc -> best_codec_for is nullopt");
            check(describe_profiles(no_enc).empty(), "no_enc -> describe_profiles is empty");
            Config c_no_enc{};
            auto no_enc_res = apply_profile(c_no_enc, "default", no_enc);
            check(!no_enc_res.has_value() && no_enc_res.error().find("Test Software GPU") != std::string::npos,
                  "no_enc -> apply_profile fails with GPU name");
            auto adapt_no_enc = adapt_config_to_target(c_no_enc, no_enc);
            check(!adapt_no_enc.has_value(), "no_enc -> adapt_config_to_target fails");

            // Explicit CLI overrides must be respected when computing bitrate/QP/per-codec caps
            {
                ProfileTarget mixed_gpu{};
                mixed_gpu.width = 2560; mixed_gpu.height = 1440; mixed_gpu.refresh_hz = 144.0;
                mixed_gpu.av1 = {true, true, true, true, true, 3, 4096, 4096, 0};
                mixed_gpu.hevc = {true, false, false, true, false, 1, 4096, 4096, 0};
                mixed_gpu.h264 = {true, false, true, true, true, 2, 4096, 4096, 0};

                // -p master --codec h264 on AV1 GPU must get H.264 QP 18 + NV12 (not AV1 QP 36 + P010)
                const char *a1[] = {"vkcap", "-p", "master", "--codec", "h264", "-o", "t.mkv"};
                auto cfg1 = parse_args(static_cast<int>(std::size(a1)), const_cast<char **>(a1));
                check(cfg1.has_value(), "parse -p master --codec h264");
                check(adapt_config_to_target(*cfg1, mixed_gpu).has_value(), "adapt -p master --codec h264");
                check(cfg1->codec == Codec::H264 && cfg1->rc == RateControl::Cqp && cfg1->qp == 18 &&
                      cfg1->pixfmt == PixelFormat::Nv12,
                      "-p master --codec h264 gets H.264 QP 18 and NV12");

                // --codec h264 (default profile) must scale bitrate for H.264 (~31M, not AV1 20M)
                const char *a2[] = {"vkcap", "--codec", "h264", "-o", "t.mkv"};
                auto cfg2 = parse_args(static_cast<int>(std::size(a2)), const_cast<char **>(a2));
                check(cfg2.has_value() && adapt_config_to_target(*cfg2, mixed_gpu).has_value(), "adapt --codec h264");
                check(cfg2->codec == Codec::H264 && cfg2->bitrate >= 29'000'000 && cfg2->bitrate <= 33'000'000,
                      "--codec h264 scales bitrate to ~31M");

                // -f 120 (default profile) must scale bitrate for 120 fps (~34M, not 60 fps 20M)
                const char *a3[] = {"vkcap", "-f", "120", "-o", "t.mkv"};
                auto cfg3 = parse_args(static_cast<int>(std::size(a3)), const_cast<char **>(a3));
                check(cfg3.has_value() && adapt_config_to_target(*cfg3, mixed_gpu).has_value(), "adapt -f 120");
                check(cfg3->fps == 120 && cfg3->bitrate >= 32'000'000 && cfg3->bitrate <= 36'000'000,
                      "-f 120 scales default bitrate to ~34M");

                // --codec hevc uses HEVC's per-codec caps (CQP-only, 8-bit, quality 0), not AV1's
                const char *a4[] = {"vkcap", "-p", "gameplay-10bit", "--codec", "hevc", "-o", "t.mkv"};
                auto cfg4 = parse_args(static_cast<int>(std::size(a4)), const_cast<char **>(a4));
                check(cfg4.has_value() && adapt_config_to_target(*cfg4, mixed_gpu).has_value(), "adapt --codec hevc");
                check(cfg4->codec == Codec::Hevc && cfg4->rc == RateControl::Cqp && cfg4->qp == 22 &&
                      cfg4->pixfmt == PixelFormat::Nv12 && cfg4->quality == 0,
                      "--codec hevc uses HEVC per-codec caps instead of AV1 caps");
            }

            // 10-bit does not incur a spurious bitrate penalty
            check(recommended_bitrate(2560, 1440, 60, Codec::Av1, PixelFormat::Nv12, 20.0) ==
                  recommended_bitrate(2560, 1440, 60, Codec::Av1, PixelFormat::P010, 20.0),
                  "recommended_bitrate does not penalize P010");

            // Resolution clamping to encoder maxCodedExtent
            {
                auto [cw, ch] = clamp_resolution_to_encoder(5120, 1440, 4096, 4096);
                check(cw == 4096 && ch == 1152, "clamp 5120x1440 to 4096x4096 -> 4096x1152");
                auto [nw, nh] = clamp_resolution_to_encoder(2560, 1440, 4096, 4096);
                check(nw == 2560 && nh == 1440, "within limits unchanged");
                auto [uw, uh] = clamp_resolution_to_encoder(3840, 2160, 0, 0);
                check(uw == 3840 && uh == 2160, "0 max extent means unlimited");
            }

            // Container / codec compatibility checks
            check(check_container_compatibility("out.webm", Codec::H264, true, AudioCodec::Opus).has_value(),
                  "H.264 in .webm flagged");
            check(check_container_compatibility("out.ivf", Codec::Hevc, false, AudioCodec::Opus).has_value(),
                  "HEVC in .ivf flagged");
            check(check_container_compatibility("out.ivf", Codec::Av1, true, AudioCodec::Opus).has_value(),
                  "Audio in .ivf flagged");
            check(!check_container_compatibility("out.mkv", Codec::Hevc, true, AudioCodec::Flac).has_value(),
                  "HEVC + FLAC in .mkv is valid");

            // FramePacer: drift-free deadlines, stall recovery without shifting base_ns, rational vblank locking
            {
                const int64_t t0 = 10'000'000'000LL;
                // 144 Hz -> 60 fps (12/5) and 165 Hz -> 60 fps (11/4) use rational beat-centering lock
                FramePacer p144(t0, 60, 144.0);
                check(p144.vblank_lock_eligible() && p144.vblank_denominator() == 5,
                      "144Hz@60fps uses 12/5 rational beat-centering lock");
                check(p144.next_target_ns(60000, 0) == t0 + 1'000'000'000'000LL, "zero drift over 60000 frames");

                FramePacer p165(t0, 60, 165.0);
                check(p165.vblank_lock_eligible() && p165.vblank_denominator() == 4,
                      "165Hz@60fps uses 11/4 rational beat-centering lock");

                // Sub-ms comb refresh rate (e.g. 175 Hz @ 60 fps = 35/12, comb < 1 ms) keeps lock off
                FramePacer p175(t0, 60, 175.0);
                check(!p175.vblank_lock_eligible(), "175Hz@60fps keeps vblank lock off");

                // Mid-recording modeset update preserves immutable base_ns
                p175.update_refresh_hz(240.0);
                check(p175.vblank_lock_eligible() && p175.vblank_denominator() == 1 && p175.base_ns() == t0,
                      "update_refresh_hz adapts to modeset without shifting base_ns");

                // Verify 143.98 Hz @ 60 fps stays centered away from every vblank commit across 2000 frames
                {
                    FramePacer p144s(t0, 60, 143.98);
                    const int64_t vb_period = static_cast<int64_t>(std::llround(1e9 / 143.98));
                    const int64_t vb_origin = t0 + 100'000LL;  // worst-case initial alignment right on vblank
                    int safe_frames = 0;
                    for (int64_t fi = 1; fi <= 2000; ++fi) {
                        const int64_t target = p144s.next_target_ns(fi, 0);
                        const int64_t k = (target - vb_origin) / vb_period;
                        const int64_t cur_vb = vb_origin + k * vb_period;
                        p144s.observe_vblank(cur_vb, fi, target, 0);
                        if (fi > 15) {
                            const int64_t since_vb = target - cur_vb;
                            const int64_t until_vb = (cur_vb + vb_period) - target;
                            if (std::min(since_vb, until_vb) >= 400'000LL) {
                                ++safe_frames;
                            }
                        }
                    }
                    check(safe_frames >= 1970, "143.98Hz@60fps stays >=0.4ms away from vblank commits");
                }

                // Stall recovery advances frame_idx to wall-clock tick and preserves base_ns
                int64_t fidx = 10;
                const int64_t stalled_now = t0 + 500'000'000LL;  // 0.5s elapsed -> tick 30
                check(p144.recover_if_stalled(fidx, stalled_now, 0), "stall recovery triggers");
                check(fidx == 30 && p144.base_ns() == t0, "stall advances frame_idx to 30 without mutating base_ns");

                // 59.94 Hz -> 60 fps and 119.88 Hz -> 60 fps are eligible for vblank phase-locking
                FramePacer p60(t0, 60, 59.94);
                check(p60.vblank_lock_eligible(), "59.94Hz@60fps eligible for vblank lock");
                // Suppose vblank happens 6 ms after t0: pacer snaps phase so wake-up lands ~1.5 ms after vblank
                const int64_t vb1 = t0 + 6'000'000LL;
                p60.observe_vblank(vb1, 1, vb1 + 200'000LL, 0);
                const int64_t target1 = p60.next_target_ns(1, 0);
                const int64_t ideal1 = vb1 + 16'683'350LL + 1'500'000LL;  // next vblank + 1.5 ms lead
                check(std::abs(target1 - ideal1) < 250'000LL, "vblank phase-lock snaps to post-vblank lead");

                // VRR / unstable vblank interval (>5% off) must be ignored (no wild phase jitter)
                const int64_t phase_before = p60.phase_offset_ns();
                const int64_t vrr_vb = vb1 + 25'000'000LL;  // 40 Hz VRR dip
                p60.observe_vblank(vrr_vb, 2, vrr_vb + 200'000LL, 0);
                check(p60.phase_offset_ns() == phase_before, "VRR interval spike ignored");

                // Stale vblank (PSR idle) must be ignored
                p60.observe_vblank(vb1, 3, vb1 + 100'000'000LL, 0);
                check(p60.phase_offset_ns() == phase_before, "stale PSR vblank ignored");

                // Long-run 59.94 Hz @ 60 fps simulation: must wrap cleanly without clamping or slewing across vblank
                {
                    FramePacer p5994(t0, 60, 59.94);
                    const int64_t vb_period = 16'683'350LL;  // 1e9 / 59.94
                    const int64_t vb_origin = t0 + 3'000'000LL;
                    int locked_frames = 0;
                    for (int64_t fi = 1; fi <= 2000; ++fi) {
                        const int64_t target = p5994.next_target_ns(fi, 0);
                        // Latest vblank at or before target
                        const int64_t k = (target - vb_origin) / vb_period;
                        const int64_t cur_vb = vb_origin + k * vb_period;
                        p5994.observe_vblank(cur_vb, fi, target, 0);
                        const int64_t delta = target - (cur_vb + 1'500'000LL);
                        if (fi > 10 && std::abs(delta) < 500'000LL) {
                            ++locked_frames;
                        }
                    }
                    check(p5994.vblank_wraps() >= 1, "59.94Hz@60fps performs atomic phase wrap");
                    check(std::abs(p5994.phase_offset_ns()) <= vb_period / 2, "phase_offset remains bounded");
                    check(locked_frames >= 1980, "59.94Hz@60fps stays locked to post-vblank lead across wraps");
                }
            }

            // AdaptiveAudioBuffer: PI clock-skew tracking (+100 ppm & -100 ppm) + 1024-quantum glitch check
            {
                auto test_skew = [](double skew_ppm, size_t pw_quantum, const char *label) {
                    AdaptiveAudioBuffer abuf(AdaptiveAudioBuffer::kDefaultTargetCushion);
                    abuf.reset();
                    constexpr size_t kBlock = 960;
                    std::vector<float> in_buf(pw_quantum * 4, 0.0f);
                    std::vector<float> out_buf(kBlock * 2, 0.0f);

                    double pw_acc = static_cast<double>(AdaptiveAudioBuffer::kDefaultTargetCushion);
                    const double push_rate = static_cast<double>(kBlock) * (1.0 + skew_ppm * 1e-6);
                    uint64_t phase = 0;
                    float prev_l = 0.0f;
                    bool had_signal = false;
                    float max_delta = 0.0f;

                    // Simulate 100 seconds (5000 x 20 ms ticks) with discrete PipeWire quantum bursts
                    for (int tick = 0; tick < 5000; ++tick) {
                        pw_acc += push_rate;
                        while (pw_acc >= static_cast<double>(pw_quantum)) {
                            pw_acc -= static_cast<double>(pw_quantum);
                            for (size_t i = 0; i < pw_quantum; ++i) {
                                float v = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(phase + i) / 48000.0f);
                                in_buf[i * 2] = v;
                                in_buf[i * 2 + 1] = v;
                            }
                            phase += pw_quantum;
                            abuf.push_frames(in_buf.data(), pw_quantum);
                        }
                        abuf.pop_resampled(out_buf.data(), kBlock);
                        // After initial fade-in (tick >= 5), verify continuous click-free sine waveform
                        if (tick >= 5) {
                            for (size_t i = 0; i < kBlock; ++i) {
                                const float cur_l = out_buf[i * 2];
                                if (had_signal) {
                                    max_delta = std::max(max_delta, std::abs(cur_l - prev_l));
                                }
                                prev_l = cur_l;
                                had_signal = true;
                            }
                        }
                    }
                    const auto st = abuf.stats();
                    check(st.underruns == 0, label);
                    check(st.overrun_trims == 0, label);
                    // True max delta for 440 Hz @ 48 kHz amp 0.25 is ~0.0144; clicks/dropouts would be >> 0.05
                    check(max_delta < 0.025f, "audio output has zero clicks or discontinuities");
                    // Over 5000 ticks at +-500 ppm, +-2400 extra/missing frames arrive.
                    // Staying near 2048 with 0 underruns, 0 trims, and smooth waveform proves zero-drift lock.
                    const size_t rem = abuf.available_frames();
                    check(rem >= 800 && rem <= 3600, "audio cushion stays locked near 2048 frames");
                    check(std::abs(st.ratio_ppm) < 2500, "PI controller stays smoothly bounded");
                };
                test_skew(+500.0, 960, "AdaptiveAudioBuffer +500ppm (960q) zero underruns/trims");
                test_skew(-500.0, 960, "AdaptiveAudioBuffer -500ppm (960q) zero underruns/trims");
                test_skew(+500.0, 1024, "AdaptiveAudioBuffer +500ppm (1024q) zero underruns/trims");
                test_skew(-500.0, 2048, "AdaptiveAudioBuffer -500ppm (2048q) zero underruns/trims");

                // Pause->resume trim_to_cushion(): immediate live output with 0 ms silence dropout
                {
                    AdaptiveAudioBuffer abuf(AdaptiveAudioBuffer::kDefaultTargetCushion);
                    abuf.reset();
                    std::vector<float> sig(6000 * 2, 0.4f);
                    abuf.push_frames(sig.data(), 6000);
                    abuf.trim_to_cushion();
                    check(abuf.available_frames() == AdaptiveAudioBuffer::kDefaultTargetCushion,
                          "trim_to_cushion retains exactly target_cushion frames");
                    std::vector<float> out_buf(960 * 2, 0.0f);
                    abuf.pop_resampled(out_buf.data(), 960);
                    // First sample fades in cleanly, steady-state reaches 0.4f immediately (no 52 ms silence!)
                    check(out_buf[0] > 0.0f && std::abs(out_buf[200 * 2] - 0.4f) < 0.01f,
                          "trim_to_cushion resumes immediately with click-free fade-in");
                }

                // Long pause (>2s = >100k frames > 65536 ring capacity): drain_excess_to_cushion() keeps
                // live audio flowing so resuming replays current audio (0.6f), not stale pre-pause audio (0.1f)
                {
                    AdaptiveAudioBuffer abuf(AdaptiveAudioBuffer::kDefaultTargetCushion);
                    abuf.reset();
                    std::vector<float> early_sig(960 * 2, 0.1f);
                    std::vector<float> late_sig(960 * 2, 0.6f);
                    for (int t = 0; t < 120; ++t) {  // 2.4 seconds of paused PipeWire ticks
                        abuf.push_frames(t < 100 ? early_sig.data() : late_sig.data(), 960);
                        abuf.drain_excess_to_cushion();
                    }
                    abuf.trim_to_cushion();
                    std::vector<float> out_buf(960 * 2, 0.0f);
                    abuf.pop_resampled(out_buf.data(), 960);
                    check(std::abs(out_buf[200 * 2] - 0.6f) < 0.01f,
                          "long pause (>2s) resumes with live audio (0.6f), not stale pre-pause buffer");
                }
            }

            // Adaptive B-frame & quality level scaling + user_config persistence (crop, replay, device_explicit)
            {
                ProfileTarget q4_b{};
                q4_b.av1 = {true, true, true, true, true, 4, 4096, 4096, 0, true};
                Config cd{}, cg{}, cm{}, cl{};
                check(apply_profile(cd, "default", q4_b).has_value(), "apply default q4+B");
                check(cd.b_depth == 2, "default enables b_depth=2 when GPU supports B-frames");
                check(apply_profile(cg, "gameplay", q4_b).has_value(), "apply gameplay q4+B");
                check(cg.b_depth == 2 && cg.quality == 1, "gameplay uses b_depth=2 (B-frames supported) & fast_hq=1");
                check(apply_profile(cm, "master", q4_b).has_value(), "apply master q4+B");
                check(cm.b_depth == 2 && cm.quality == 3, "master uses max_q=3 & b_depth=2");
                check(apply_profile(cl, "low-latency", q4_b).has_value(), "apply low-latency q4+B");
                check(cl.b_depth == 1 && cl.quality == 0, "low-latency keeps b_depth=1 & quality=0");

                const std::filesystem::path tmp_u = "/tmp/vkcap_test_user_persist.conf";
                std::filesystem::remove(tmp_u);
                Config save_c{};
                save_c.device_index = 2;
                save_c.crop = {100, 50, 1280, 720};
                save_c.replay_seconds = 45;
                save_c.b_depth = 3;
                save_c.output_path = "persisted.mp4";
                check(save_user_defaults(save_c, tmp_u).has_value(), "save_user_defaults with crop/replay/dev");
                auto loaded = load_user_defaults(tmp_u);
                std::filesystem::remove(tmp_u);
                check(loaded.has_value() && loaded->has_value(), "load_user_defaults succeeds");
                check((*loaded)->from_saved_defaults, "load_user_defaults sets from_saved_defaults");
                check((*loaded)->device_index == 2 && (*loaded)->device_explicit, "non-zero device_index sets device_explicit");
                check((*loaded)->crop.valid() && (*loaded)->crop.width == 1280 && (*loaded)->crop.x == 100, "crop persisted");
                check((*loaded)->replay_seconds == 45, "replay_seconds persisted");
                check((*loaded)->b_depth == 3 && (*loaded)->b_depth_explicit, "b_depth persisted");

                // Explicit -p on CLI alongside saved defaults re-enables hardware-aware adaptation
                const char *argv_ir_prof[] = {"vkcap", "--instant-replay", "-p", "compact"};
                auto cir_p = parse_args(static_cast<int>(std::size(argv_ir_prof)), const_cast<char **>(argv_ir_prof), &**loaded);
                check(cir_p.has_value() && !cir_p->from_saved_defaults && cir_p->profile == "compact",
                      "explicit -p clears from_saved_defaults so profile adapts cleanly");

                // format_config_summary must not mislabel default HdrMode::Auto as forced HDR10
                Config sdr_auto{};
                sdr_auto.hdr = HdrMode::Auto;
                const std::string sum_auto = format_config_summary(sdr_auto);
                check(sum_auto.find("Auto (SDR/HDR10)") != std::string::npos, "HdrMode::Auto summary says Auto (SDR/HDR10)");
                Config hdr_pq_cfg{};
                hdr_pq_cfg.hdr = HdrMode::Pq;
                check(format_config_summary(hdr_pq_cfg).find("HDR10 (forced PQ") != std::string::npos,
                      "HdrMode::Pq summary says HDR10 (forced PQ)");

                // --version / -V flag
                const char *argv_ver[] = {"vkcap", "--version"};
                auto cver = parse_args(static_cast<int>(std::size(argv_ver)), const_cast<char **>(argv_ver));
                check(cver.has_value() && cver->show_version, "--version sets show_version");
            }
        }
    }

    auto disps = KmsCapture::enumerate_displays();
    check(disps.has_value(), "enumerate_displays succeeds without CAP_SYS_ADMIN");

    // Verify all builtin profiles apply cleanly and keep gamut correction opt-in (sRGB passthrough)
    for (const auto &p : builtin_profiles()) {
        Config pc;
        check(apply_profile(pc, p.name).has_value(), "apply builtin profile");
        check(pc.profile == p.name, "profile name recorded");
        check(pc.input_gamut == InputGamut::Srgb, "builtin profile defaults to sRGB passthrough (opt-in gamut)");
    }
    {
        Config bad;
        check(!apply_profile(bad, "nonexistent-profile").has_value(), "reject unknown profile");
    }

    // Verify explicit flags override profile settings regardless of flag order
    {
        const char *argv_p[] = {"vkcap", "-f", "240", "-p", "gameplay-10bit", "-o", "over.mkv"};
        auto c = parse_args(static_cast<int>(std::size(argv_p)), const_cast<char **>(argv_p));
        check(c.has_value(), "profile + override parses");
        check(c->profile == "gameplay-10bit", "profile gameplay-10bit");
        check(c->pixfmt == PixelFormat::P010, "profile sets P010");
        check(c->rc == RateControl::Vbr && c->bitrate == 40'000'000 && c->max_bitrate == 60'000'000, "profile sets 40M/60M VBR");
        check(c->fps == 240, "explicit -f 240 overrides profile 120 fps");
        check(c->output_path == "over.mkv", "explicit -o overrides default");
    }

    // Verify audio CLI defaults and overrides
    {
        const char *argv_def[] = {"vkcap", "-o", "def.mkv"};
        auto c = parse_args(static_cast<int>(std::size(argv_def)), const_cast<char **>(argv_def));
        check(c.has_value(), "default audio flags");
        check(c->audio && c->capture_system_audio && !c->capture_mic, "system audio ON, mic OFF by default");

        const char *argv_ns[] = {"vkcap", "--no-sound", "-o", "ns.mkv"};
        auto c2 = parse_args(static_cast<int>(std::size(argv_ns)), const_cast<char **>(argv_ns));
        check(c2.has_value() && !c2->audio && !c2->capture_system_audio && !c2->capture_mic, "--no-sound disables audio");

        const char *argv_mic[] = {
            "vkcap", "--mic", "alsa_input.usb-test",
            "--system-volume", "85%", "--mic-volume", "200",
            "--audio-codec", "flac", "--audio-bitrate", "256k", "-o", "m.mkv"
        };
        auto c3 = parse_args(static_cast<int>(std::size(argv_mic)), const_cast<char **>(argv_mic));
        check(c3.has_value() && c3->audio && c3->capture_system_audio && c3->capture_mic, "--mic enables mic + system");
        check(c3->mic_device == "alsa_input.usb-test", "--mic target captured");
        check(std::abs(c3->system_volume_pct - 85.0) < 1e-6, "--system-volume 85%");
        check(std::abs(c3->mic_volume_pct - 200.0) < 1e-6, "--mic-volume 200%");
        check(c3->audio_codec == AudioCodec::Flac, "--audio-codec flac");
        check(c3->audio_bitrate == 256'000, "--audio-bitrate 256k");
    }

    // Verify overhauled interactive wizard: Quick Setup + Save Defaults -> Instant Saved Start -> Decline -> Advanced Setup (don't overwrite)
    if (!disps->empty()) {
        const std::filesystem::path tmp_conf = "/tmp/vkcap_test_defaults.conf";
        std::filesystem::remove(tmp_conf);
        const std::string disp_sel = (disps->size() > 1) ? "1\n" : "";

        // 1) Quick setup (SDR) with custom volumes (80% sys, 200% mic) + save as personal defaults
        {
            auto mics_res = AudioCapture::enumerate_microphones();
            const bool has_mics = mics_res && !mics_res->empty();
            Config ic;
            // mode=1(quick), [disp=1 if >1 display], hdr=n, profile=2(gameplay 120fps), sys_audio=y, sys_vol=80%,
            // mic=y, [mic_choice=1 if mics listed], mic_vol=200%, cursor=n, res=1920x1080, out=wiz out.mp4, save=y
            std::string script = std::string("1\n") + disp_sel + "n\n2\ny\n80%\ny\n" +
                                 (has_mics ? "1\n" : "") +
                                 "200%\nn\n1920x1080\nwiz out.mp4\ny\n";
            std::istringstream in(script);
            std::ostringstream out;
            auto w = run_interactive_setup(ic, "vkcap", in, out, tmp_conf);
            check(w.has_value() && *w, "quick wizard confirmed");
            check(ic.display == (*disps)[0].connector_name, "quick display 1");
            check(ic.hdr == ((*disps)[0].hdr_metadata.active ? HdrMode::Off : HdrMode::Auto), "quick SDR choice recorded cleanly");
            check(ic.profile == "gameplay" && ic.fps == 120, "quick profile gameplay 120fps");
            check(ic.audio && ic.capture_system_audio && ic.capture_mic, "quick sys + mic");
            check(std::abs(ic.system_volume_pct - 80.0) < 1e-6, "quick sys volume 80%");
            check(std::abs(ic.mic_volume_pct - 200.0) < 1e-6, "quick mic volume 200%");
            check(!ic.capture_cursor, "quick no cursor");
            check(ic.out_width == 1920 && ic.out_height == 1080, "quick scale");
            check(ic.input_gamut == InputGamut::Srgb, "quick setup defaults to sRGB passthrough");
            check(out.str().find("--input-gamut") == std::string::npos, "quick setup CLI omits default sRGB gamut");
            check(out.str().find("-o 'wiz out.mp4'") != std::string::npos, "equivalent CLI quotes output paths with spaces");
            check(ic.output_path == "wiz out.mp4", "quick output");
            check(std::filesystem::exists(tmp_conf), "defaults file saved");
        }

        // 2) Next run with saved defaults: single 'y' starts immediately without asking basic/advanced
        {
            Config ic2;
            std::istringstream in("y\n");
            std::ostringstream out;
            auto w2 = run_interactive_setup(ic2, "vkcap", in, out, tmp_conf);
            check(w2.has_value() && *w2, "saved defaults accepted immediately");
            check(ic2.from_saved_defaults, "accepted saved defaults keep from_saved_defaults=true");
            check(ic2.fps == 120 && std::abs(ic2.mic_volume_pct - 200.0) < 1e-6, "saved defaults loaded accurately");
            check(ic2.input_gamut == InputGamut::Srgb, "saved defaults preserve sRGB passthrough");
            check(ic2.output_path.ends_with(".mp4") && ic2.output_path != "wiz out.mp4", "fresh timestamped .mp4 filename");
            check(out.str().find("Setup mode:") == std::string::npos, "does not ask basic/advanced when using saved defaults");
        }

        // 3) Decline saved defaults -> Advanced setup (SDR) -> decline saving (must preserve previous saved defaults!)
        {
            Config ic3;
            // use_saved=n, mode=2(advanced), [disp=1], dev=0, hdr=2(SDR), codec=2(hevc), pixfmt=2(p010), res=native, fps=90, cursor=y, dur=10,
            // rc=1(vbr), bitrate=30M, max_br=45M, quality=2, tune=1(hq), usage=1(record), content=2(desktop),
            // idr=180, async=4, b_depth=1, qsz=6, scene_cut=y, gamut=2(edid opt-in), cs=1(bt709), range=2(full), sharp_chroma=y,
            // sys_audio=y, sys_vol=125, mic=n, acodec=3(flac), out=adv.mkv, save=n
            std::istringstream in(
                std::string("n\n2\n") + disp_sel + "0\n2\n2\n2\nnative\n90\ny\n10\n"
                "1\n30M\n45M\n2\n1\n1\n2\n"
                "180\n4\n1\n6\ny\n2\n1\n2\ny\n"
                "y\n125\nn\n3\nadv.mkv\nn\n");
            std::ostringstream out;
            auto w3 = run_interactive_setup(ic3, "vkcap", in, out, tmp_conf);
            check(w3.has_value() && *w3, "advanced wizard confirmed");
            check(ic3.codec == Codec::Hevc && ic3.pixfmt == PixelFormat::P010, "advanced codec/pixfmt");
            check(ic3.fps == 90 && ic3.duration_sec == 10.0, "advanced fps/duration");
            check(ic3.rc == RateControl::Vbr && ic3.bitrate == 30'000'000 && ic3.max_bitrate == 45'000'000, "advanced vbr");
            check(ic3.quality == 2 && ic3.content == Content::Desktop && ic3.idr_interval == 180, "advanced tuning");
            check(ic3.scene_cut && ic3.hdr == HdrMode::Off && ic3.sharp_chroma, "advanced scene-cut/hdr/sharp-chroma");
            check(ic3.input_gamut == InputGamut::Edid && ic3.color_range == ColorRange::Full, "advanced color");
            check(out.str().find("--input-gamut edid") != std::string::npos, "advanced CLI includes opt-in --input-gamut edid");
            check(out.str().find("--sharp-chroma") != std::string::npos, "advanced CLI includes --sharp-chroma");
            check(std::abs(ic3.system_volume_pct - 125.0) < 1e-6 && !ic3.capture_mic, "advanced audio vol");
            check(ic3.audio_codec == AudioCodec::Flac, "advanced audio codec flac");
            check(ic3.output_path == "adv.mkv", "advanced output");

            // Previous saved defaults must still be intact (fps=120, mic_vol=200%)
            auto reloaded = load_user_defaults(tmp_conf);
            check(reloaded.has_value() && reloaded->has_value(), "previous defaults preserved");
            check((*reloaded)->fps == 120 && (*reloaded)->codec == Codec::Av1, "previous defaults not overwritten");
        }

        // 3b) Quick setup (HDR10) & Advanced setup (HDR10): verify auto-P010, BT.2020, limited, no SDR prompts
        {
            const bool disp0_has_lut = (*disps)[0].hdr_metadata.crtc_gamma_lut_active;
            // Quick HDR10: use_saved=n, mode=1(quick), [disp=1], hdr=y, profile=1(default), sys=n, mic=n, cur=y, res=native, out=qhdr.mkv, save=n
            Config iq_hdr;
            std::istringstream in_qh(std::string("n\n1\n") + disp_sel + "y\n1\nn\nn\ny\n\nqhdr.mkv\nn\n");
            std::ostringstream out_qh;
            auto wqh = run_interactive_setup(iq_hdr, "vkcap", in_qh, out_qh, tmp_conf);
            check(wqh.has_value() && *wqh, "quick HDR10 wizard confirmed");
            check(iq_hdr.hdr != HdrMode::Off, "quick HDR10 enabled");
            check(iq_hdr.pixfmt == PixelFormat::P010 && iq_hdr.color_space == ColorSpace::Bt2020 &&
                  iq_hdr.color_range == ColorRange::Limited && !iq_hdr.dither, "quick HDR10 enforces P010 BT.2020 limited");

            // Advanced HDR10: use_saved=n, mode=2(adv), [disp=1], dev=0, hdr=3(pq), codec=1(av1) [pixfmt auto-p010],
            // res=native, fps=60, cursor=y, dur=0, rc=1(vbr), br=default, max_br=default, quality=default,
            // tune=1, usage=1, content=1, idr=0, async=4, b_depth=default, qsz=4, scene_cut=y,
            // [if !disp0_has_lut: cursor_nits=250, scrgb_nits=100], sharp_chroma=n, sys=n, mic=n, out=ahdr.mkv, save=n
            Config ia_hdr;
            std::string ah_script =
                std::string("n\n2\n") + disp_sel + "0\n3\n1\n\n60\ny\n0\n"
                "1\n\n\n\n1\n1\n1\n0\n4\n\n4\ny\n" +
                (disp0_has_lut ? "" : "250\n100\n") +
                "n\nn\nn\nahdr.mkv\nn\n";
            std::istringstream in_ah(ah_script);
            std::ostringstream out_ah;
            auto wah = run_interactive_setup(ia_hdr, "vkcap", in_ah, out_ah, tmp_conf);
            check(wah.has_value() && *wah, "advanced HDR10 wizard confirmed");
            check(ia_hdr.hdr == HdrMode::Pq && ia_hdr.pixfmt == PixelFormat::P010 &&
                  ia_hdr.color_space == ColorSpace::Bt2020 && ia_hdr.color_range == ColorRange::Limited && !ia_hdr.dither,
                  "advanced HDR10 sets P010 BT.2020 limited without SDR prompts");
            if (!disp0_has_lut) {
                check(std::abs(ia_hdr.hdr_sdr_nits - 250.0f) < 1e-3f && std::abs(ia_hdr.hdr_scrgb_nits - 100.0f) < 1e-3f,
                      "advanced HDR10 captures cursor & scRGB nit settings when CRTC LUT is inactive");
                check(out_ah.str().find("--hdr pq --hdr-sdr-nits 250 --hdr-scrgb-nits 100") != std::string::npos,
                      "advanced HDR10 CLI emits nit flags");
            } else {
                check(out_ah.str().find("active CRTC GAMMA_LUT") != std::string::npos,
                      "advanced HDR10 skips redundant nit prompts when CRTC GAMMA_LUT is active");
            }
            check(out_ah.str().find("Input framebuffer gamut:") == std::string::npos,
                  "advanced HDR10 skips irrelevant SDR gamut prompt");
        }

        // 4) Cancel via 'q'
        {
            Config ic_cancel;
            std::istringstream in_q("q\n");
            std::ostringstream out_q;
            auto wq = run_interactive_setup(ic_cancel, "vkcap", in_q, out_q, tmp_conf);
            check(wq.has_value() && !*wq, "interactive wizard cancel via 'q'");
        }

        std::filesystem::remove(tmp_conf);
    }

    // Verify codec-specific QP range validation (0..255 for AV1, 0..51 for HEVC/H264)
    {
        const char *bad_hevc[] = {"vkcap", "--codec", "hevc", "--qp", "80", "-o", "x.mkv"};
        check(!parse_args(static_cast<int>(std::size(bad_hevc)), const_cast<char **>(bad_hevc)).has_value(),
              "reject --qp 80 for hevc");
        const char *bad_h264[] = {"vkcap", "--qp", "52", "--codec", "h264", "-o", "x.mkv"};
        check(!parse_args(static_cast<int>(std::size(bad_h264)), const_cast<char **>(bad_h264)).has_value(),
              "reject --qp 52 for h264 regardless of arg order");
        const char *ok_hevc[] = {"vkcap", "--codec", "hevc", "--qp", "51", "-o", "x.mkv"};
        check(parse_args(static_cast<int>(std::size(ok_hevc)), const_cast<char **>(ok_hevc)).has_value(),
              "accept --qp 51 for hevc");
        const char *ok_av1[] = {"vkcap", "--codec", "av1", "--qp", "120", "-o", "x.mkv"};
        check(parse_args(static_cast<int>(std::size(ok_av1)), const_cast<char **>(ok_av1)).has_value(),
              "accept --qp 120 for av1");
    }

    // Verify color gamut matrix math (identity, round-trip inverse, white preservation)
    {
        auto id = compute_gamut_matrix(kPrimariesBt709, kPrimariesBt709);
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                float expected = (r == c) ? 1.0f : 0.0f;
                check(std::abs(id[static_cast<size_t>(r * 3 + c)] - expected) < 1e-4f, "BT.709->BT.709 identity");
            }
        }
        // Test wide-gamut QD-OLED primaries (like DP-1) -> BT.709 and inverse round-trip
        ColorPrimaries qdoled{0.6973, 0.2969, 0.2363, 0.7197, 0.1436, 0.0557, 0.3125, 0.3291, true};
        check(is_wide_gamut(qdoled), "QD-OLED detected as wide gamut");
        check(!is_wide_gamut(kPrimariesBt709), "BT.709 not wide gamut");
        auto fwd = compute_gamut_matrix(kPrimariesBt709, qdoled);
        auto inv = compute_gamut_matrix(qdoled, kPrimariesBt709);
        // White point (1,1,1) must map to (1,1,1)
        for (int r = 0; r < 3; ++r) {
            float row_sum = inv[static_cast<size_t>(r * 3)] + inv[static_cast<size_t>(r * 3 + 1)] + inv[static_cast<size_t>(r * 3 + 2)];
            check(std::abs(row_sum - 1.0f) < 1e-3f, "gamut matrix preserves white point");
        }
        // inv * fwd == Identity
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                float s = 0.0f;
                for (int k = 0; k < 3; ++k) s += inv[static_cast<size_t>(r * 3 + k)] * fwd[static_cast<size_t>(k * 3 + c)];
                float expected = (r == c) ? 1.0f : 0.0f;
                check(std::abs(s - expected) < 1e-4f, "gamut matrix round-trip inverse");
            }
        }

        // Verify gamut correction is opt-in (default sRGB passthrough even on wide-gamut Wayland)
        const char *orig_wl = std::getenv("WAYLAND_DISPLAY");
        std::optional<std::string> saved_wl = orig_wl ? std::optional<std::string>(orig_wl) : std::nullopt;
        ::setenv("WAYLAND_DISPLAY", "wayland-0", 1);

        const char *argv_default[] = {"vkcap", "-o", "g.mkv"};
        auto c_def = parse_args(static_cast<int>(std::size(argv_default)), const_cast<char **>(argv_default));
        check(c_def.has_value() && c_def->input_gamut == InputGamut::Srgb, "CLI default input_gamut is srgb");
        auto g_def = resolve_input_gamut(*c_def, qdoled);
        check(!g_def.enabled, "default config does not apply gamut correction on wide-gamut Wayland display");

        const char *argv_edid[] = {"vkcap", "--input-gamut", "edid", "-o", "g.mkv"};
        auto c_edid = parse_args(static_cast<int>(std::size(argv_edid)), const_cast<char **>(argv_edid));
        check(c_edid.has_value() && c_edid->input_gamut == InputGamut::Edid, "CLI --input-gamut edid");
        auto g_edid = resolve_input_gamut(*c_edid, qdoled);
        check(g_edid.enabled, "opt-in --input-gamut edid enables gamut conversion");

        const char *argv_auto[] = {"vkcap", "--input-gamut", "auto", "-o", "g.mkv"};
        auto c_auto = parse_args(static_cast<int>(std::size(argv_auto)), const_cast<char **>(argv_auto));
        check(c_auto.has_value() && c_auto->input_gamut == InputGamut::Auto, "CLI --input-gamut auto");
        auto g_auto_wl = resolve_input_gamut(*c_auto, qdoled);
        check(g_auto_wl.enabled, "opt-in --input-gamut auto enables conversion on wide-gamut Wayland");

        ::unsetenv("WAYLAND_DISPLAY");
        auto g_auto_x11 = resolve_input_gamut(*c_auto, qdoled);
        check(!g_auto_x11.enabled, "opt-in --input-gamut auto stays passthrough without WAYLAND_DISPLAY");

        if (saved_wl) ::setenv("WAYLAND_DISPLAY", saved_wl->c_str(), 1);
        else ::unsetenv("WAYLAND_DISPLAY");
    }

    std::cout << std::format("[PASS] test_cli_and_privileges (found {} KMS displays, {} profiles)\n",
                             disps->size(), builtin_profiles().size());
}

void verify_video_container(const std::string &path, int expected_w, int expected_h, int min_frames,
                            bool expect_audio = false, AVCodecID expected_codec = AV_CODEC_ID_AV1) {
    AVFormatContext *fmt = nullptr;
    check(avformat_open_input(&fmt, path.c_str(), nullptr, nullptr) == 0, "avformat_open_input");
    check(avformat_find_stream_info(fmt, nullptr) >= 0, "avformat_find_stream_info");

    int vidx = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    check(vidx >= 0, "find video stream");
    if (expect_audio) {
        int aidx = av_find_best_stream(fmt, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
        check(aidx >= 0, "find audio stream");
        check(fmt->streams[aidx]->codecpar->codec_id == AV_CODEC_ID_OPUS ||
              fmt->streams[aidx]->codecpar->codec_id == AV_CODEC_ID_AAC, "audio codec is Opus/AAC");
    }
    AVStream *st = fmt->streams[vidx];
    check(st->codecpar->codec_id == expected_codec, "stream codec matches expected");
    check(st->codecpar->width == expected_w && st->codecpar->height == expected_h, "stream dims");

    const AVCodec *dec = avcodec_find_decoder(expected_codec);
    check(dec != nullptr, "video decoder available");
    AVCodecContext *dctx = avcodec_alloc_context3(dec);
    check(avcodec_parameters_to_context(dctx, st->codecpar) >= 0, "params to decoder");
    check(avcodec_open2(dctx, dec, nullptr) == 0, "open video decoder");

    AVPacket *pkt = av_packet_alloc();
    AVFrame *frm = av_frame_alloc();
    int decoded = 0;

    while (av_read_frame(fmt, pkt) >= 0) {
        if (pkt->stream_index == vidx) {
            check(avcodec_send_packet(dctx, pkt) == 0, "send packet");
            while (avcodec_receive_frame(dctx, frm) == 0) {
                check(frm->width == expected_w && frm->height == expected_h, "decoded dims");
                decoded++;
            }
        }
        av_packet_unref(pkt);
    }
    avcodec_send_packet(dctx, nullptr);
    while (avcodec_receive_frame(dctx, frm) == 0) decoded++;

    av_frame_free(&frm);
    av_packet_free(&pkt);
    avcodec_free_context(&dctx);
    avformat_close_input(&fmt);
    check(decoded >= min_frames, "decoded expected frame count");
}

void verify_av1_container(const std::string &path, int expected_w, int expected_h, int min_frames, bool expect_audio = false) {
    verify_video_container(path, expected_w, expected_h, min_frames, expect_audio, AV_CODEC_ID_AV1);
}

void test_kms_gpu_pipeline(PixelFormat pixfmt,
                           uint32_t src_w, uint32_t src_h,
                           uint32_t dst_w, uint32_t dst_h,
                           uint32_t num_frames,
                           const std::string &ext,
                           bool with_cursor,
                           bool with_wide_gamut = false,
                           bool with_audio = false) {
    const std::string out_path = std::format(
        "/tmp/vkcap_test_{}_{}x{}_{}{}{}.{}",
        pixfmt == PixelFormat::P010 ? "p010" : "nv12",
        dst_w, dst_h, with_cursor ? "cur" : "nocur",
        with_wide_gamut ? "_wg" : "", with_audio ? "_av" : "", ext);
    std::filesystem::remove(out_path);

    Config cfg;
    cfg.output_path = out_path;
    cfg.fps = 60;
    cfg.pixfmt = pixfmt;
    cfg.capture_cursor = with_cursor;

    const ColorPrimaries qdoled{0.6973, 0.2969, 0.2363, 0.7197, 0.1436, 0.0557, 0.3125, 0.3291, true};
    auto gm = compute_gamut_matrix(qdoled, kPrimariesBt709);
    auto vk = *VulkanCompute::create(cfg, with_wide_gamut, gm);
    check(vk->configure_output(dst_w, dst_h).has_value(), "configure_output");
    auto enc = *VideoEncoder::open(cfg, dst_w, dst_h, vk->hw_device_ref(), vk->hw_frames_ref(), with_audio);
    if (with_audio) {
        check(enc->audio_enabled(), "audio stream enabled in encoder");
    }

    constexpr uint32_t kPool = 4;
    std::vector<VulkanCompute::TestDmaBuf> bufs;
    for (uint32_t i = 0; i < kPool; ++i) {
        bufs.push_back(*vk->create_test_dmabuf(src_w, src_h, i, false));
    }
    VulkanCompute::TestDmaBuf cur_buf{};
    if (with_cursor) {
        cur_buf = *vk->create_test_dmabuf(64, 64, 0, true);
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < num_frames; ++i) {
        KmsFrame kf{};
        auto &db = bufs[i % kPool];
        kf.primary.inode_key = db.inode_key;
        kf.primary.drm_fourcc = DRM_FORMAT_ARGB8888;
        kf.primary.width = src_w;
        kf.primary.height = src_h;
        kf.primary.drm_modifier = db.modifier;
        kf.primary.has_modifier = true;
        kf.primary.num_planes = 1;
        kf.primary.planes[0].fd = ::dup(db.fd);
        kf.primary.planes[0].stride = db.stride;
        kf.primary.planes[0].size = db.stride * src_h;

        if (with_cursor) {
            kf.cursor.visible = true;
            kf.cursor.x = static_cast<int32_t>(100 + i * 4);
            kf.cursor.y = static_cast<int32_t>(100 + i * 2);
            kf.cursor.width = 64;
            kf.cursor.height = 64;
            kf.cursor.surface.inode_key = cur_buf.inode_key;
            kf.cursor.surface.drm_fourcc = DRM_FORMAT_ARGB8888;
            kf.cursor.surface.width = 64;
            kf.cursor.surface.height = 64;
            kf.cursor.surface.drm_modifier = cur_buf.modifier;
            kf.cursor.surface.has_modifier = true;
            kf.cursor.surface.num_planes = 1;
            kf.cursor.surface.planes[0].fd = ::dup(cur_buf.fd);
            kf.cursor.surface.planes[0].stride = cur_buf.stride;
            kf.cursor.surface.planes[0].size = cur_buf.stride * 64;
        }

        auto fres = vk->process_frame(kf);
        check(fres.has_value(), "VulkanCompute::process_frame");
        AVFrame *avf = *fres;
        check(enc->encode_frame(avf, static_cast<int64_t>(i)).has_value(), "VideoEncoder::encode_frame");
        av_frame_free(&avf);
    }
    if (with_audio) {
        const int afsz = enc->audio_frame_size();
        std::vector<float> tone(static_cast<size_t>(afsz) * 2, 0.0f);
        for (int f = 0; f < 50; ++f) {
            for (int s = 0; s < afsz; ++s) {
                float v = 0.2f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(f * afsz + s) / 48000.0f);
                tone[static_cast<size_t>(s) * 2] = v;
                tone[static_cast<size_t>(s) * 2 + 1] = v;
            }
            check(enc->encode_audio_samples(tone.data(), afsz, static_cast<int64_t>(f) * afsz).has_value(),
                  "VideoEncoder::encode_audio_samples");
        }
    }
    check(enc->finish().has_value(), "VideoEncoder::finish");
    const auto t1 = std::chrono::steady_clock::now();

    for (auto &db : bufs) vk->destroy_test_dmabuf(db);
    if (with_cursor) vk->destroy_test_dmabuf(cur_buf);

    double sec = std::chrono::duration<double>(t1 - t0).count();
    double fps = static_cast<double>(num_frames) / sec;
    auto cst = vk->stats();
    double comp_ms = (static_cast<double>(cst.total_compute_ns) / static_cast<double>(cst.frames_processed)) / 1e6;

    verify_av1_container(out_path, static_cast<int>(dst_w), static_cast<int>(dst_h), static_cast<int>(num_frames), with_audio);
    std::filesystem::remove(out_path);

    std::cout << std::format(
        "[PASS] kms_{}_{}x{}->{}x{}_{} ({}): {} frames in {:.3f}s ({:.1f} fps, compute {:.3f} ms/f)\n",
        pixfmt == PixelFormat::P010 ? "p010" : "nv12",
        src_w, src_h, dst_w, dst_h, with_cursor ? "hwcur" : "nocur", ext,
        num_frames, sec, fps, comp_ms);
}

void test_instant_replay_and_crop() {
    const std::string out_path = "/tmp/vkcap_test_replay_crop.mkv";
    std::filesystem::remove(out_path);

    Config cfg;
    cfg.output_path = out_path;
    cfg.fps = 60;
    cfg.idr_interval = 30;  // 0.5s GOP for crisp 2s replay test
    cfg.replay_seconds = 2;
    cfg.pixfmt = PixelFormat::Nv12;
    cfg.capture_cursor = false;

    auto vk = *VulkanCompute::create(cfg);
    check(vk->configure_output(1280, 720).has_value(), "replay configure_output 1280x720");
    auto enc = *VideoEncoder::open(cfg, 1280, 720, vk->hw_device_ref(), vk->hw_frames_ref(), true);
    check(enc->replay_mode(), "encoder in replay mode");
    check(!std::filesystem::exists(out_path), "replay mode creates no file before save trigger");

    constexpr uint32_t kPool = 3;
    std::vector<VulkanCompute::TestDmaBuf> bufs;
    for (uint32_t i = 0; i < kPool; ++i) {
        bufs.push_back(*vk->create_test_dmabuf(1920, 1080, i, false));
    }

    // Feed 210 frames (3.5s) + matching Opus audio into a 2s rolling buffer
    const int afsz = enc->audio_frame_size();
    std::vector<float> tone(static_cast<size_t>(afsz) * 2, 0.05f);
    int a_idx = 0;
    for (uint32_t i = 0; i < 210; ++i) {
        KmsFrame kf{};
        auto &db = bufs[i % kPool];
        kf.primary.inode_key = db.inode_key;
        kf.primary.drm_fourcc = DRM_FORMAT_ARGB8888;
        kf.primary.width = 1920;
        kf.primary.height = 1080;
        kf.primary.drm_modifier = db.modifier;
        kf.primary.has_modifier = true;
        kf.primary.num_planes = 1;
        kf.primary.planes[0].fd = ::dup(db.fd);
        kf.primary.planes[0].stride = db.stride;
        kf.primary.planes[0].size = db.stride * 1080;
        kf.crop = {320, 180, 1280, 720};

        auto fres = vk->process_frame(kf);
        check(fres.has_value(), "replay crop process_frame");
        AVFrame *avf = *fres;
        check(enc->encode_frame(avf, static_cast<int64_t>(i)).has_value(), "replay encode_frame");
        av_frame_free(&avf);

        // Emit ~50 audio frames/sec (every 1.2 video frames)
        if ((i % 6) != 5) {
            check(enc->encode_audio_samples(tone.data(), afsz, static_cast<int64_t>(a_idx) * afsz).has_value(),
                  "replay encode_audio_samples");
            ++a_idx;
        }
    }

    auto rstats = enc->replay_stats();
    check(rstats.buffered_bytes > 0 && rstats.buffered_sec >= 1.8, "replay buffer populated & bounded");

    const auto snap_t0 = std::chrono::steady_clock::now();
    auto saved = enc->save_replay_async(out_path);
    const double snap_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - snap_t0).count();
    check(saved.has_value() && *saved == out_path, "save_replay_async queued");

    check(enc->finish().has_value(), "replay encoder finish (waits for background save)");
    for (auto &db : bufs) vk->destroy_test_dmabuf(db);

    check(std::filesystem::exists(out_path), "replay file written to disk");
    verify_av1_container(out_path, 1280, 720, 115, true);
    std::filesystem::remove(out_path);

    std::cout << std::format(
        "[PASS] instant_replay_crop (1920x1080 -> crop 1280x720, 2s ring): snapshot {:.3f} ms, buffered {:.1f}s ({:.2f} MiB)\n",
        snap_ms, rstats.buffered_sec, static_cast<double>(rstats.buffered_bytes) / (1024.0 * 1024.0));
}

void test_fp16_bt2020_and_bframes() {
    const std::string out_path = "/tmp/vkcap_test_fp16_bt2020_b2.mkv";
    std::filesystem::remove(out_path);

    Config cfg;
    cfg.output_path = out_path;
    cfg.fps = 60;
    cfg.pixfmt = PixelFormat::P010;
    cfg.color_space = ColorSpace::Bt2020;
    cfg.b_depth = 2;
    cfg.capture_cursor = true;

    auto vk = *VulkanCompute::create(cfg, false);
    check(vk->configure_output(1280, 720).has_value(), "fp16 configure_output");
    auto enc = *VideoEncoder::open(cfg, 1280, 720, vk->hw_device_ref(), vk->hw_frames_ref(), false);

    auto db = *vk->create_test_dmabuf(1280, 720, 0, false, true);
    auto cur = *vk->create_test_dmabuf(64, 64, 0, true, false);
    for (uint32_t i = 0; i < 30; ++i) {
        KmsFrame kf{};
        kf.primary.inode_key = db.inode_key;
        kf.primary.drm_fourcc = DRM_FORMAT_ABGR16161616F;
        kf.primary.width = 1280;
        kf.primary.height = 720;
        kf.primary.drm_modifier = db.modifier;
        kf.primary.has_modifier = true;
        kf.primary.num_planes = 1;
        kf.primary.planes[0].fd = ::dup(db.fd);
        kf.primary.planes[0].stride = db.stride;
        kf.primary.planes[0].size = db.stride * 720;

        kf.cursor.visible = true;
        kf.cursor.x = static_cast<int32_t>(50 + i * 2);
        kf.cursor.y = 50;
        kf.cursor.width = 64;
        kf.cursor.height = 64;
        kf.cursor.surface.inode_key = cur.inode_key;
        kf.cursor.surface.drm_fourcc = DRM_FORMAT_ARGB8888;
        kf.cursor.surface.width = 64;
        kf.cursor.surface.height = 64;
        kf.cursor.surface.drm_modifier = cur.modifier;
        kf.cursor.surface.has_modifier = true;
        kf.cursor.surface.owns_fds = false;  // Exercise borrowed cursor FD path
        kf.cursor.surface.num_planes = 1;
        kf.cursor.surface.planes[0].fd = cur.fd;
        kf.cursor.surface.planes[0].stride = cur.stride;
        kf.cursor.surface.planes[0].size = cur.stride * 64;

        auto fres = vk->process_frame(kf);
        check(fres.has_value(), "fp16 process_frame");
        AVFrame *avf = *fres;
        check(enc->encode_frame(avf, static_cast<int64_t>(i)).has_value(), "fp16 b2 encode_frame");
        av_frame_free(&avf);
    }
    check(enc->finish().has_value(), "fp16 b2 finish");
    vk->destroy_test_dmabuf(db);
    vk->destroy_test_dmabuf(cur);

    verify_av1_container(out_path, 1280, 720, 30, false);
    std::filesystem::remove(out_path);
    auto cst = vk->stats();
    double comp_ms = (static_cast<double>(cst.total_compute_ns) / static_cast<double>(cst.frames_processed)) / 1e6;
    std::cout << std::format(
        "[PASS] fp16_scrgb_bt2020_bdepth2 (1280x720 P010 + borrowed hwcur): 30 frames, compute {:.3f} ms/f\n",
        comp_ms);
}

void test_experimental_features_unit() {
    // 1) Profile defaults: gameplay/gameplay-10bit b_depth=2 when B-frames supported;
    //    desktop/master enable sharp_chroma; low-latency disables scene_cut.
    {
        ProfileTarget target_b{};
        target_b.av1.supports_b_frames = true;
        Config cg{}, cg10{}, cd{}, cm{}, cll{};
        check(apply_profile(cg, "gameplay", target_b).has_value(), "apply gameplay");
        check(apply_profile(cg10, "gameplay-10bit", target_b).has_value(), "apply gameplay-10bit");
        check(apply_profile(cd, "desktop", target_b).has_value(), "apply desktop");
        check(apply_profile(cm, "master", target_b).has_value(), "apply master");
        check(apply_profile(cll, "low-latency", target_b).has_value(), "apply low-latency");
        check(cg.b_depth == 2 && cg10.b_depth == 2, "gameplay profiles default to b_depth=2 when GPU supports B-frames");
        check(!cg.sharp_chroma && cd.sharp_chroma && cm.sharp_chroma, "desktop & master enable sharp_chroma by default");
        check(cg.scene_cut && cd.scene_cut && cm.scene_cut && !cll.scene_cut, "scene_cut enabled except low-latency");

        ProfileTarget target_nob{};
        target_nob.av1.supports_b_frames = false;
        Config cg_nob{};
        check(apply_profile(cg_nob, "gameplay", target_nob).has_value(), "apply gameplay without B-frames");
        check(cg_nob.b_depth == 1, "gameplay falls back to b_depth=1 when GPU lacks B-frame support");
    }

    // 2) CLI parsing & overrides for --hdr, --sharp-chroma, --sharpen, --scene-cut
    {
        const char *argv_hdr[] = {
            "vkcap", "--hdr", "auto", "--hdr-sdr-nits", "250", "--hdr-scrgb-nits", "100",
            "--sharp-chroma", "--sharpen", "0.35", "--no-scene-cut", "-o", "hdr.mkv"
        };
        auto c = parse_args(static_cast<int>(std::size(argv_hdr)), const_cast<char **>(argv_hdr));
        check(c.has_value(), "parse new quality & HDR flags");
        check(c->hdr == HdrMode::Auto, "--hdr auto");
        check(std::abs(c->hdr_sdr_nits - 250.0f) < 1e-3f, "--hdr-sdr-nits 250");
        check(std::abs(c->hdr_scrgb_nits - 100.0f) < 1e-3f, "--hdr-scrgb-nits 100");
        check(c->sharp_chroma && c->sharp_chroma_explicit, "--sharp-chroma");
        check(std::abs(c->sharpen - 0.35f) < 1e-3f, "--sharpen 0.35");
        check(!c->scene_cut && c->scene_cut_explicit, "--no-scene-cut");

        // Verify default --hdr is auto and --hdr off forces SDR
        const char *argv_hdr_def[] = {"vkcap", "-o", "def.mkv"};
        auto c_hdef = parse_args(static_cast<int>(std::size(argv_hdr_def)), const_cast<char **>(argv_hdr_def));
        check(c_hdef.has_value() && c_hdef->hdr == HdrMode::Auto, "default --hdr is auto");
        const char *argv_hdr_off[] = {"vkcap", "--hdr", "off", "-o", "off.mkv"};
        auto c_hoff = parse_args(static_cast<int>(std::size(argv_hdr_off)), const_cast<char **>(argv_hdr_off));
        check(c_hoff.has_value() && c_hoff->hdr == HdrMode::Off, "--hdr off forces SDR");

        const char *argv_over[] = {"vkcap", "-p", "desktop", "--no-sharp-chroma", "-o", "d.mkv"};
        auto c2 = parse_args(static_cast<int>(std::size(argv_over)), const_cast<char **>(argv_over));
        check(c2.has_value() && !c2->sharp_chroma, "--no-sharp-chroma overrides desktop profile");

        const char *argv_ll[] = {"vkcap", "-p", "low-latency", "--scene-cut", "-o", "ll.mkv"};
        auto c3 = parse_args(static_cast<int>(std::size(argv_ll)), const_cast<char **>(argv_ll));
        check(c3.has_value() && c3->scene_cut, "--scene-cut overrides low-latency profile");

        const char *bad_hdr[] = {"vkcap", "--hdr", "dolby", "-o", "x.mkv"};
        check(!parse_args(static_cast<int>(std::size(bad_hdr)), const_cast<char **>(bad_hdr)).has_value(),
              "reject unknown --hdr mode");
        const char *bad_sharp[] = {"vkcap", "--sharpen", "1.5", "-o", "x.mkv"};
        check(!parse_args(static_cast<int>(std::size(bad_sharp)), const_cast<char **>(bad_sharp)).has_value(),
              "reject --sharpen > 1.0");
        const char *low_nits[] = {"vkcap", "--hdr-sdr-nits", "10", "--hdr-scrgb-nits", "15", "-o", "x.mkv"};
        auto cln = parse_args(static_cast<int>(std::size(low_nits)), const_cast<char **>(low_nits));
        check(cln.has_value() && std::abs(cln->hdr_sdr_nits - 10.0f) < 1e-3f &&
              std::abs(cln->hdr_scrgb_nits - 15.0f) < 1e-3f,
              "accept --hdr-sdr-nits / --hdr-scrgb-nits down to 10 nits");
    }

    // 3) user_config round-trip for new fields
    {
        const std::filesystem::path tmp_u = "/tmp/vkcap_test_exp_defaults.conf";
        std::filesystem::remove(tmp_u);
        Config sc{};
        sc.hdr = HdrMode::Auto;
        sc.hdr_sdr_nits = 240.0f;
        sc.hdr_scrgb_nits = 80.0f;
        sc.sharp_chroma = true;
        sc.sharpen = 0.4f;
        sc.scene_cut = false;
        sc.output_path = "exp.mkv";
        check(save_user_defaults(sc, tmp_u).has_value(), "save experimental user defaults");
        auto ld = load_user_defaults(tmp_u);
        std::filesystem::remove(tmp_u);
        check(ld.has_value() && ld->has_value(), "load experimental user defaults");
        check((*ld)->hdr == HdrMode::Auto, "hdr round-trip");
        check(std::abs((*ld)->hdr_sdr_nits - 240.0f) < 1e-3f, "hdr_sdr_nits round-trip");
        check((*ld)->sharp_chroma && (*ld)->sharp_chroma_explicit, "sharp_chroma round-trip");
        check(std::abs((*ld)->sharpen - 0.4f) < 1e-3f, "sharpen round-trip");
        check(!(*ld)->scene_cut && (*ld)->scene_cut_explicit, "scene_cut round-trip");
    }

    // 4) SceneCutDetector unit tests: steady motion, hard cut, cooldown, pure chroma cut, and max_gop sync
    {
        auto make_stats = [](uint32_t base_luma, uint32_t bin, uint32_t cb_bin, uint32_t cr_bin, uint32_t blocks_per_cell) {
            SceneStats s{};
            s.valid = true;
            s.total_blocks = blocks_per_cell * static_cast<uint32_t>(SceneStats::kGridCells);
            for (size_t i = 0; i < SceneStats::kGridCells; ++i) {
                s.grid[i] = blocks_per_cell * base_luma;
            }
            s.hist[bin % SceneStats::kHistBins] = s.total_blocks;
            s.hist_cb[cb_bin % SceneStats::kChromaBins] = s.total_blocks;
            s.hist_cr[cr_bin % SceneStats::kChromaBins] = s.total_blocks;
            return s;
        };

        SceneCutDetector det(60, 120);  // min_gop = 30, max_gop = 120
        check(det.min_gop() == 30 && det.max_gop() == 120, "SceneCutDetector 60fps min_gop=30 max_gop=120");
        // 35 frames of gentle brightness drift: no cuts
        for (uint32_t f = 0; f < 35; ++f) {
            uint32_t lum = 60 + (f % 4);
            check(!det.update(make_stats(lum, 15, 8, 8, 100)), "steady motion does not trigger scene cut");
        }
        check(det.cuts_detected() == 0, "zero cuts on steady motion");
        // Sudden cut to bright scene: must trigger!
        check(det.update(make_stats(220, 55, 8, 8, 100)), "hard cut triggers forced keyframe");
        check(det.cuts_detected() == 1, "1 cut recorded");
        // Immediate flash back 1 frame later (within cooldown): must be suppressed!
        check(!det.update(make_stats(40, 10, 8, 8, 100)), "strobe flash during cooldown suppressed");
        check(det.cuts_detected() == 1, "cooldown kept cut count at 1");
        // Wait out cooldown with steady frames, then trigger pure chroma cut (same luma, red -> blue!)
        for (uint32_t f = 0; f < 30; ++f) {
            check(!det.update(make_stats(120, 30, 3, 13, 100)), "steady red frames");
        }
        check(det.update(make_stats(120, 30, 13, 3, 100)), "pure chroma cut at identical luma triggers");
        check(det.cuts_detected() == 2, "2 cuts recorded (including pure chroma cut)");

        // Sync with periodic max_gop=120: after 120 steady frames, natural IDR resets counter -> immediate cut suppressed
        for (uint32_t f = 0; f < 120; ++f) {
            check(!det.update(make_stats(120, 30, 13, 3, 100)), "120 steady frames until periodic IDR");
        }
        check(!det.update(make_stats(230, 58, 8, 8, 100)), "cut right after natural periodic IDR suppressed by cooldown");
        check(det.cuts_detected() == 2, "no double-IDR after periodic max_gop");
    }

    // 5) DRM S31.32 sign-magnitude CTM decoding
    {
        check(std::abs(decode_drm_ctm_s31_32(uint64_t{1} << 32) - 1.0) < 1e-9, "S31.32 +1.0");
        check(std::abs(decode_drm_ctm_s31_32((uint64_t{1} << 63) | (uint64_t{1} << 31)) - (-0.5)) < 1e-9, "S31.32 -0.5");
        check(std::abs(decode_drm_ctm_s31_32((uint64_t{2} << 32) | (uint64_t{1} << 30)) - 2.25) < 1e-9, "S31.32 +2.25");
        check(std::abs(decode_drm_ctm_s31_32(0u)) < 1e-9, "S31.32 0.0");
        check(std::abs(decode_drm_ctm_s31_32(uint64_t{1} << 63)) < 1e-9, "S31.32 -0.0");
    }

    std::cout << "[PASS] test_experimental_features_unit\n";
}

void test_sharp_chroma_and_cas() {
    // 1) SharpYUV 1080p NV12 & P010
    for (PixelFormat pf : {PixelFormat::Nv12, PixelFormat::P010}) {
        const std::string out_path = std::format("/tmp/vkcap_test_sharpyuv_{}.mkv",
                                                 pf == PixelFormat::P010 ? "p010" : "nv12");
        std::filesystem::remove(out_path);
        Config cfg;
        cfg.output_path = out_path;
        cfg.fps = 60;
        cfg.pixfmt = pf;
        cfg.sharp_chroma = true;
        cfg.capture_cursor = true;

        auto vk = *VulkanCompute::create(cfg);
        check(vk->configure_output(1920, 1080).has_value(), "sharpyuv configure_output");
        auto enc = *VideoEncoder::open(cfg, 1920, 1080, vk->hw_device_ref(), vk->hw_frames_ref(), false);
        auto db = *vk->create_test_dmabuf(1920, 1080, 0, false);
        auto cur = *vk->create_test_dmabuf(64, 64, 0, true);
        for (uint32_t i = 0; i < 30; ++i) {
            KmsFrame kf{};
            kf.primary.inode_key = db.inode_key;
            kf.primary.drm_fourcc = DRM_FORMAT_ARGB8888;
            kf.primary.width = 1920;
            kf.primary.height = 1080;
            kf.primary.drm_modifier = db.modifier;
            kf.primary.has_modifier = true;
            kf.primary.owns_fds = false;
            kf.primary.num_planes = 1;
            kf.primary.planes[0].fd = db.fd;
            kf.primary.planes[0].stride = db.stride;
            kf.primary.planes[0].size = db.stride * 1080;

            kf.cursor.visible = true;
            kf.cursor.x = 120 + static_cast<int32_t>(i * 3);
            kf.cursor.y = 80;
            kf.cursor.width = 64;
            kf.cursor.height = 64;
            kf.cursor.surface.inode_key = cur.inode_key;
            kf.cursor.surface.drm_fourcc = DRM_FORMAT_ARGB8888;
            kf.cursor.surface.width = 64;
            kf.cursor.surface.height = 64;
            kf.cursor.surface.drm_modifier = cur.modifier;
            kf.cursor.surface.has_modifier = true;
            kf.cursor.surface.owns_fds = false;
            kf.cursor.surface.num_planes = 1;
            kf.cursor.surface.planes[0].fd = cur.fd;
            kf.cursor.surface.planes[0].stride = cur.stride;
            kf.cursor.surface.planes[0].size = cur.stride * 64;

            auto fres = vk->process_frame(kf);
            check(fres.has_value(), "sharpyuv process_frame");
            AVFrame *avf = *fres;
            check(enc->encode_frame(avf, static_cast<int64_t>(i)).has_value(), "sharpyuv encode_frame");
            av_frame_free(&avf);
        }
        check(enc->finish().has_value(), "sharpyuv finish");
        vk->destroy_test_dmabuf(db);
        vk->destroy_test_dmabuf(cur);
        verify_av1_container(out_path, 1920, 1080, 30, false);
        std::filesystem::remove(out_path);
        auto cst = vk->stats();
        double comp_ms = (static_cast<double>(cst.total_compute_ns) / static_cast<double>(cst.frames_processed)) / 1e6;
        std::cout << std::format("[PASS] sharpyuv_{} (1920x1080): 30 frames, compute {:.3f} ms/f\n",
                                 pf == PixelFormat::P010 ? "p010" : "nv12", comp_ms);
    }

    // 2) FidelityFX CAS sharpening on 4K -> 1080p downscale
    {
        const std::string out_path = "/tmp/vkcap_test_cas_4k_1080p.mkv";
        std::filesystem::remove(out_path);
        Config cfg;
        cfg.output_path = out_path;
        cfg.fps = 60;
        cfg.pixfmt = PixelFormat::Nv12;
        cfg.sharpen = 0.4f;
        cfg.sharp_chroma = true;
        cfg.capture_cursor = true;

        auto vk = *VulkanCompute::create(cfg);
        check(vk->configure_output(1920, 1080).has_value(), "cas configure_output");
        auto enc = *VideoEncoder::open(cfg, 1920, 1080, vk->hw_device_ref(), vk->hw_frames_ref(), false);
        auto db = *vk->create_test_dmabuf(3840, 2160, 0, false);
        auto cur = *vk->create_test_dmabuf(64, 64, 0, true);
        for (uint32_t i = 0; i < 30; ++i) {
            KmsFrame kf{};
            kf.primary.inode_key = db.inode_key;
            kf.primary.drm_fourcc = DRM_FORMAT_ARGB8888;
            kf.primary.width = 3840;
            kf.primary.height = 2160;
            kf.primary.drm_modifier = db.modifier;
            kf.primary.has_modifier = true;
            kf.primary.owns_fds = false;
            kf.primary.num_planes = 1;
            kf.primary.planes[0].fd = db.fd;
            kf.primary.planes[0].stride = db.stride;
            kf.primary.planes[0].size = db.stride * 2160;

            kf.cursor.visible = true;
            kf.cursor.x = 200;
            kf.cursor.y = 200;
            kf.cursor.width = 64;
            kf.cursor.height = 64;
            kf.cursor.surface.inode_key = cur.inode_key;
            kf.cursor.surface.drm_fourcc = DRM_FORMAT_ARGB8888;
            kf.cursor.surface.width = 64;
            kf.cursor.surface.height = 64;
            kf.cursor.surface.drm_modifier = cur.modifier;
            kf.cursor.surface.has_modifier = true;
            kf.cursor.surface.owns_fds = false;
            kf.cursor.surface.num_planes = 1;
            kf.cursor.surface.planes[0].fd = cur.fd;
            kf.cursor.surface.planes[0].stride = cur.stride;
            kf.cursor.surface.planes[0].size = cur.stride * 64;

            auto fres = vk->process_frame(kf);
            check(fres.has_value(), "cas process_frame");
            AVFrame *avf = *fres;
            check(enc->encode_frame(avf, static_cast<int64_t>(i)).has_value(), "cas encode_frame");
            av_frame_free(&avf);
        }
        check(enc->finish().has_value(), "cas finish");
        vk->destroy_test_dmabuf(db);
        vk->destroy_test_dmabuf(cur);
        verify_av1_container(out_path, 1920, 1080, 30, false);
        std::filesystem::remove(out_path);
        auto cst = vk->stats();
        double comp_ms = (static_cast<double>(cst.total_compute_ns) / static_cast<double>(cst.frames_processed)) / 1e6;
        std::cout << std::format("[PASS] cas_sharpen_4k_to_1080p (sharpen=0.40 + sharpyuv): 30 frames, compute {:.3f} ms/f\n",
                                 comp_ms);
    }
}

void test_scene_cut_forced_idr() {
    const std::string out_path = "/tmp/vkcap_test_scenecut_idr.mkv";
    std::filesystem::remove(out_path);

    Config cfg;
    cfg.output_path = out_path;
    cfg.fps = 60;
    cfg.idr_interval = 240;  // Large fixed GOP so only scene-cut can trigger a mid-stream IDR
    cfg.b_depth = 2;
    cfg.scene_cut = true;
    cfg.capture_cursor = false;

    auto vk = *VulkanCompute::create(cfg);
    check(vk->scene_detect_enabled(), "GPU scene-cut detection enabled");
    check(vk->configure_output(1280, 720).has_value(), "scenecut configure_output");
    auto enc = *VideoEncoder::open(cfg, 1280, 720, vk->hw_device_ref(), vk->hw_frames_ref(), false);

    auto scene_a = *vk->create_test_dmabuf(1280, 720, 0, false, false, false, 0);
    auto scene_b = *vk->create_test_dmabuf(1280, 720, 0, false, false, false, 1);

    SceneCutDetector det(cfg.fps);
    uint32_t detected_at = UINT32_MAX;
    for (uint32_t i = 0; i < 70; ++i) {
        const auto &db = (i < 35) ? scene_a : scene_b;
        KmsFrame kf{};
        kf.primary.inode_key = db.inode_key;
        kf.primary.drm_fourcc = DRM_FORMAT_ARGB8888;
        kf.primary.width = 1280;
        kf.primary.height = 720;
        kf.primary.drm_modifier = db.modifier;
        kf.primary.has_modifier = true;
        kf.primary.owns_fds = false;
        kf.primary.num_planes = 1;
        kf.primary.planes[0].fd = db.fd;
        kf.primary.planes[0].stride = db.stride;
        kf.primary.planes[0].size = db.stride * 720;

        SceneStats stats{};
        auto fres = vk->process_frame(kf, &stats);
        check(fres.has_value(), "scenecut process_frame");
        check(stats.valid && stats.total_blocks > 0, "GPU emitted valid scene stats");
        bool force_kf = det.update(stats);
        if (force_kf) detected_at = i;

        AVFrame *avf = *fres;
        check(enc->encode_frame(avf, static_cast<int64_t>(i), force_kf).has_value(), "scenecut encode_frame");
        av_frame_free(&avf);
    }
    check(enc->finish().has_value(), "scenecut finish");
    vk->destroy_test_dmabuf(scene_a);
    vk->destroy_test_dmabuf(scene_b);

    check(det.cuts_detected() == 1 && detected_at == 35, "GPU scene-cut detected exactly at frame 35");

    // Verify the output MKV bitstream has keyframes at frame 0 AND frame 35 (in 1/1000 MKV ms units)
    AVFormatContext *fmt = nullptr;
    check(avformat_open_input(&fmt, out_path.c_str(), nullptr, nullptr) == 0, "scenecut open mkv");
    check(avformat_find_stream_info(fmt, nullptr) >= 0, "scenecut find_stream_info");
    int vidx = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    check(vidx >= 0, "scenecut find video stream");
    AVStream *st = fmt->streams[vidx];
    AVPacket *pkt = av_packet_alloc();
    std::vector<int64_t> kf_frames;
    while (av_read_frame(fmt, pkt) >= 0) {
        if (pkt->stream_index == vidx && (pkt->flags & AV_PKT_FLAG_KEY) != 0) {
            const int64_t fnum = std::llround(static_cast<double>(pkt->pts) * av_q2d(st->time_base) * 60.0);
            kf_frames.push_back(fnum);
        }
        av_packet_unref(pkt);
    }
    av_packet_free(&pkt);
    avformat_close_input(&fmt);

    check(kf_frames.size() == 2 && kf_frames[0] == 0 && std::abs(kf_frames[1] - 35) <= 1,
          "forced IDR keyframe present at frame 0 and scene-cut frame 35");
    verify_av1_container(out_path, 1280, 720, 70, false);
    std::filesystem::remove(out_path);
    std::cout << std::format("[PASS] scene_cut_forced_idr (70 frames, b_depth=2, cut@{}, keyframes=[{},{}])\n",
                             detected_at, kf_frames[0], kf_frames[1]);
}

void test_hdr10_pq_pipeline() {
    const std::string out_path = "/tmp/vkcap_test_hdr10_pq.mkv";
    std::filesystem::remove(out_path);

    Config cfg;
    cfg.output_path = out_path;
    cfg.fps = 60;
    cfg.pixfmt = PixelFormat::P010;
    cfg.color_space = ColorSpace::Bt2020;
    cfg.color_range = ColorRange::Limited;
    cfg.dither = false;
    cfg.hdr = HdrMode::Pq;
    cfg.hdr_sdr_nits = 203.0f;
    cfg.hdr_scrgb_nits = 80.0f;
    cfg.b_depth = 4;  // Also exercise AV1 maxActiveReferencePictures<=2 safety clamp!
    cfg.b_depth_explicit = true;
    cfg.capture_cursor = true;

    HdrMetadata meta{};
    meta.active = true;
    meta.eotf = 2;
    meta.has_primaries = true;
    meta.max_display_nits = 1000.0;
    meta.min_display_nits = 0.0005;
    meta.max_cll = 800;
    meta.max_fall = 300;

    auto vk = *VulkanCompute::create(cfg, false, {1, 0, 0, 0, 1, 0, 0, 0, 1}, {}, true);
    check(vk->hdr_pq_enabled(), "VulkanCompute HDR10 PQ mode enabled");
    check(vk->configure_output(1280, 720).has_value(), "hdr10 configure_output");
    auto enc = *VideoEncoder::open(cfg, 1280, 720, vk->hw_device_ref(), vk->hw_frames_ref(), false, true, &meta);

    // Exercise BOTH compositor scanout paths seamlessly in one stream:
    //   Frames 0..14  : FP16 linear scRGB (KWin / Wayland composited HDR desktop) + SDR HW cursor
    //   Frames 15..29 : XRGB2101010 pre-encoded ST.2084 PQ (direct-scanout HDR game) + SDR HW cursor
    auto fp16_db = *vk->create_test_dmabuf(1280, 720, 0, false, true, false);
    auto pq10_db = *vk->create_test_dmabuf(1280, 720, 1, false, false, true);
    auto cur_db = *vk->create_test_dmabuf(64, 64, 0, true, false, false);

    for (uint32_t i = 0; i < 30; ++i) {
        const bool use_fp16 = (i < 15);
        const auto &db = use_fp16 ? fp16_db : pq10_db;
        KmsFrame kf{};
        kf.primary.inode_key = db.inode_key;
        kf.primary.drm_fourcc = use_fp16 ? DRM_FORMAT_ABGR16161616F : DRM_FORMAT_XRGB2101010;
        kf.primary.width = 1280;
        kf.primary.height = 720;
        kf.primary.drm_modifier = db.modifier;
        kf.primary.has_modifier = true;
        kf.primary.owns_fds = false;
        kf.primary.num_planes = 1;
        kf.primary.planes[0].fd = db.fd;
        kf.primary.planes[0].stride = db.stride;
        kf.primary.planes[0].size = db.stride * 720;

        kf.cursor.visible = true;
        kf.cursor.x = 60 + static_cast<int32_t>(i * 4);
        kf.cursor.y = 60;
        kf.cursor.width = 64;
        kf.cursor.height = 64;
        kf.cursor.surface.inode_key = cur_db.inode_key;
        kf.cursor.surface.drm_fourcc = DRM_FORMAT_ARGB8888;
        kf.cursor.surface.width = 64;
        kf.cursor.surface.height = 64;
        kf.cursor.surface.drm_modifier = cur_db.modifier;
        kf.cursor.surface.has_modifier = true;
        kf.cursor.surface.owns_fds = false;
        kf.cursor.surface.num_planes = 1;
        kf.cursor.surface.planes[0].fd = cur_db.fd;
        kf.cursor.surface.planes[0].stride = cur_db.stride;
        kf.cursor.surface.planes[0].size = cur_db.stride * 64;

        auto fres = vk->process_frame(kf);
        check(fres.has_value(), "hdr10 process_frame");
        AVFrame *avf = *fres;
        check(avf->color_trc == AVCOL_TRC_SMPTE2084, "hdr10 AVFrame color_trc is SMPTE2084");
        check(enc->encode_frame(avf, static_cast<int64_t>(i)).has_value(), "hdr10 encode_frame");
        av_frame_free(&avf);
    }
    check(enc->finish().has_value(), "hdr10 finish");
    vk->destroy_test_dmabuf(fp16_db);
    vk->destroy_test_dmabuf(pq10_db);
    vk->destroy_test_dmabuf(cur_db);

    // Inspect output MKV for HDR10 signaling, SMPTE ST 2086 + CTA-861.3 side data, and 10-bit decode
    AVFormatContext *fmt = nullptr;
    check(avformat_open_input(&fmt, out_path.c_str(), nullptr, nullptr) == 0, "hdr10 open mkv");
    check(avformat_find_stream_info(fmt, nullptr) >= 0, "hdr10 find_stream_info");
    int vidx = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    check(vidx >= 0, "hdr10 find video stream");
    AVStream *st = fmt->streams[vidx];
    check(st->codecpar->color_trc == AVCOL_TRC_SMPTE2084, "hdr10 stream color_trc == SMPTE2084");
    check(st->codecpar->color_primaries == AVCOL_PRI_BT2020, "hdr10 stream color_primaries == BT2020");
    check(st->codecpar->color_space == AVCOL_SPC_BT2020_NCL, "hdr10 stream color_space == BT2020_NCL");
    check(st->codecpar->color_range == AVCOL_RANGE_MPEG, "hdr10 stream color_range == MPEG/limited");

    const AVPacketSideData *sd_mdm = av_packet_side_data_get(
        st->codecpar->coded_side_data, st->codecpar->nb_coded_side_data,
        AV_PKT_DATA_MASTERING_DISPLAY_METADATA);
    check(sd_mdm != nullptr, "hdr10 MKV carries AVMasteringDisplayMetadata");
    if (sd_mdm) {
        const auto *mdm = reinterpret_cast<const AVMasteringDisplayMetadata *>(sd_mdm->data);
        check(mdm->has_primaries && mdm->has_luminance, "hdr10 MDM has primaries & luminance");
        check(std::abs(av_q2d(mdm->max_luminance) - 1000.0) < 1.0, "hdr10 MDM max_luminance == 1000 nits");
    }
    const AVPacketSideData *sd_cll = av_packet_side_data_get(
        st->codecpar->coded_side_data, st->codecpar->nb_coded_side_data,
        AV_PKT_DATA_CONTENT_LIGHT_LEVEL);
    check(sd_cll != nullptr, "hdr10 MKV carries AVContentLightMetadata");
    if (sd_cll) {
        const auto *cll = reinterpret_cast<const AVContentLightMetadata *>(sd_cll->data);
        check(cll->MaxCLL == 800 && cll->MaxFALL == 300, "hdr10 MaxCLL=800 MaxFALL=300");
    }
    avformat_close_input(&fmt);

    verify_av1_container(out_path, 1280, 720, 30, false);
    std::filesystem::remove(out_path);
    auto cst = vk->stats();
    double comp_ms = (static_cast<double>(cst.total_compute_ns) / static_cast<double>(cst.frames_processed)) / 1e6;
    std::cout << std::format(
        "[PASS] hdr10_pq_pipeline (FP16 scRGB + XRGB2101010 PQ + nit-mapped hwcur + ST.2086/CLL + b_depth clamp): 30 frames, compute {:.3f} ms/f\n",
        comp_ms);
}

void test_hdr10_crtc_gamma_lut() {
    const std::string out_path = "/tmp/vkcap_test_hdr10_crtc_lut.mkv";
    std::filesystem::remove(out_path);

    Config cfg;
    cfg.output_path = out_path;
    cfg.fps = 60;
    cfg.pixfmt = PixelFormat::P010;
    cfg.color_space = ColorSpace::Bt2020;
    cfg.color_range = ColorRange::Limited;
    cfg.dither = false;
    cfg.hdr = HdrMode::Pq;
    cfg.capture_cursor = true;

    HdrMetadata meta{};
    meta.active = true;
    meta.eotf = 2;
    meta.max_display_nits = 1000.0;
    meta.min_display_nits = 0.0005;

    auto vk = *VulkanCompute::create(cfg, false, {1, 0, 0, 0, 1, 0, 0, 0, 1}, {}, true);
    check(vk->configure_output(1280, 720).has_value(), "crtc_lut configure_output");
    auto enc = *VideoEncoder::open(cfg, 1280, 720, vk->hw_device_ref(), vk->hw_frames_ref(), false, true, &meta);

    // Build a real 4096-entry KWin-style gamma 2.2 (1000 nits) -> ST.2084 PQ GAMMA_LUT!
    auto st_lut = std::make_shared<CrtcColorState>();
    st_lut->generation = 1;
    st_lut->has_gamma = true;
    st_lut->gamma_lut.size = 4096;
    st_lut->gamma_lut.rgba.resize(4096 * 4);
    auto pq_oetf = [](double nits) -> double {
        double l = std::clamp(nits / 10000.0, 0.0, 1.0);
        double lp = std::pow(l, 0.1593017578125);
        return std::pow((0.8359375 + 18.8515625 * lp) / (1.0 + 18.6875 * lp), 78.84375);
    };
    for (uint32_t i = 0; i < 4096; ++i) {
        double x = static_cast<double>(i) / 4095.0;
        double nits = std::pow(x, 2.2) * 1000.0;
        uint16_t pq16 = static_cast<uint16_t>(std::llround(std::clamp(pq_oetf(nits), 0.0, 1.0) * 65535.0));
        st_lut->gamma_lut.rgba[i * 4 + 0] = pq16;
        st_lut->gamma_lut.rgba[i * 4 + 1] = pq16;
        st_lut->gamma_lut.rgba[i * 4 + 2] = pq16;
        st_lut->gamma_lut.rgba[i * 4 + 3] = 0xFFFFu;
    }

    auto db = *vk->create_test_dmabuf(1280, 720, 0, false, false, true);  // XRGB2101010
    auto cur = *vk->create_test_dmabuf(64, 64, 0, true, false, false);

    // Frames 0..14: CRTC GAMMA_LUT active (KWin desktop); Frames 15..29: CRTC LUT cleared (direct-scanout Alt-Tab)
    for (uint32_t i = 0; i < 30; ++i) {
        KmsFrame kf{};
        kf.primary.inode_key = db.inode_key;
        kf.primary.drm_fourcc = DRM_FORMAT_XRGB2101010;
        kf.primary.width = 1280;
        kf.primary.height = 720;
        kf.primary.drm_modifier = db.modifier;
        kf.primary.has_modifier = true;
        kf.primary.owns_fds = false;
        kf.primary.num_planes = 1;
        kf.primary.planes[0].fd = db.fd;
        kf.primary.planes[0].stride = db.stride;
        kf.primary.planes[0].size = db.stride * 720;
        kf.cursor.visible = true;
        kf.cursor.x = 100;
        kf.cursor.y = 100;
        kf.cursor.width = 64;
        kf.cursor.height = 64;
        kf.cursor.surface.inode_key = cur.inode_key;
        kf.cursor.surface.drm_fourcc = DRM_FORMAT_ARGB8888;
        kf.cursor.surface.width = 64;
        kf.cursor.surface.height = 64;
        kf.cursor.surface.drm_modifier = cur.modifier;
        kf.cursor.surface.has_modifier = true;
        kf.cursor.surface.owns_fds = false;
        kf.cursor.surface.num_planes = 1;
        kf.cursor.surface.planes[0].fd = cur.fd;
        kf.cursor.surface.planes[0].stride = cur.stride;
        kf.cursor.surface.planes[0].size = cur.stride * 64;
        if (i < 15) {
            kf.crtc_color = st_lut;
        }

        auto fres = vk->process_frame(kf);
        check(fres.has_value(), "crtc_lut process_frame");
        AVFrame *avf = *fres;
        check(enc->encode_frame(avf, static_cast<int64_t>(i)).has_value(), "crtc_lut encode_frame");
        av_frame_free(&avf);
    }
    check(enc->finish().has_value(), "crtc_lut finish");
    vk->destroy_test_dmabuf(db);
    vk->destroy_test_dmabuf(cur);

    // Decode frame 5 (with CRTC GAMMA_LUT) vs frame 20 (without CRTC LUT) and verify LUT lifted midtones!
    AVFormatContext *fmt = nullptr;
    check(avformat_open_input(&fmt, out_path.c_str(), nullptr, nullptr) == 0, "crtc_lut open mkv");
    check(avformat_find_stream_info(fmt, nullptr) >= 0, "crtc_lut find_stream_info");
    int vidx = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    check(vidx >= 0, "crtc_lut video stream");
    const AVCodec *dec = avcodec_find_decoder(AV_CODEC_ID_AV1);
    AVCodecContext *dctx = avcodec_alloc_context3(dec);
    check(avcodec_parameters_to_context(dctx, fmt->streams[vidx]->codecpar) >= 0, "crtc_lut dec params");
    check(avcodec_open2(dctx, dec, nullptr) == 0, "crtc_lut open dec");

    AVPacket *pkt = av_packet_alloc();
    AVFrame *frm = av_frame_alloc();
    int decoded = 0;
    double mean_y_lut = 0.0;
    double mean_y_nolut = 0.0;
    auto frame_mean_y10 = [](const AVFrame *f) -> double {
        double sum = 0.0;
        const int w = f->width, h = f->height;
        for (int y = 0; y < h; y += 8) {
            const auto *row = reinterpret_cast<const uint16_t *>(f->data[0] + y * f->linesize[0]);
            for (int x = 0; x < w; x += 8) sum += static_cast<double>(row[x]);
        }
        return sum / static_cast<double>(((h + 7) / 8) * ((w + 7) / 8));
    };
    while (av_read_frame(fmt, pkt) >= 0) {
        if (pkt->stream_index == vidx) {
            check(avcodec_send_packet(dctx, pkt) == 0, "crtc_lut send pkt");
            while (avcodec_receive_frame(dctx, frm) == 0) {
                if (decoded == 5) mean_y_lut = frame_mean_y10(frm);
                if (decoded == 20) mean_y_nolut = frame_mean_y10(frm);
                ++decoded;
            }
        }
        av_packet_unref(pkt);
    }
    avcodec_send_packet(dctx, nullptr);
    while (avcodec_receive_frame(dctx, frm) == 0) {
        if (decoded == 5) mean_y_lut = frame_mean_y10(frm);
        if (decoded == 20) mean_y_nolut = frame_mean_y10(frm);
        ++decoded;
    }
    av_frame_free(&frm);
    av_packet_free(&pkt);
    avcodec_free_context(&dctx);
    avformat_close_input(&fmt);
    std::filesystem::remove(out_path);

    check(decoded == 30, "crtc_lut decoded all 30 frames");
    // gamma 2.2 (1000 nits) -> PQ significantly lifts midtones vs interpreting raw gamma 2.2 as PQ!
    check(mean_y_lut > mean_y_nolut + 40.0, "CRTC GAMMA_LUT lifted midtones accurately into ST.2084 PQ");

    auto cst = vk->stats();
    double comp_ms = (static_cast<double>(cst.total_compute_ns) / static_cast<double>(cst.frames_processed)) / 1e6;
    std::cout << std::format(
        "[PASS] hdr10_crtc_gamma_lut (4096-entry gamma2.2->PQ LUT + mid-stream direct-scanout switch): "
        "Y10_lut={:.1f} vs Y10_raw={:.1f}, compute {:.3f} ms/f\n",
        mean_y_lut, mean_y_nolut, comp_ms);
}

void test_hdr10_crtc_fast_lut_equivalence() {
    auto pq_oetf = [](double nits) -> double {
        double l = std::clamp(nits / 10000.0, 0.0, 1.0);
        double lp = std::pow(l, 0.1593017578125);
        return std::pow((0.8359375 + 18.8515625 * lp) / (1.0 + 18.6875 * lp), 78.84375);
    };

    // Helper: download GPU Vulkan P010 AVFrame to CPU and measure max 10-bit Y/UV diff vs reference
    auto download_p010 = [](AVFrame *hw) -> AVFrame * {
        AVFrame *sw = av_frame_alloc();
        check(sw != nullptr, "fast_lut alloc sw frame");
        sw->format = AV_PIX_FMT_P010LE;
        check(av_hwframe_transfer_data(sw, hw, 0) == 0, "fast_lut hwframe_transfer_data");
        return sw;
    };
    auto max_p010_diff = [](const AVFrame *a, const AVFrame *b) -> std::pair<int, int> {
        int max_y = 0, max_uv = 0;
        for (int y = 0; y < a->height; ++y) {
            const auto *ra = reinterpret_cast<const uint16_t *>(a->data[0] + y * a->linesize[0]);
            const auto *rb = reinterpret_cast<const uint16_t *>(b->data[0] + y * b->linesize[0]);
            for (int x = 0; x < a->width; ++x) {
                int d = std::abs(static_cast<int>(ra[x] >> 6) - static_cast<int>(rb[x] >> 6));
                if (d > max_y) max_y = d;
            }
        }
        for (int y = 0; y < a->height / 2; ++y) {
            const auto *ra = reinterpret_cast<const uint16_t *>(a->data[1] + y * a->linesize[1]);
            const auto *rb = reinterpret_cast<const uint16_t *>(b->data[1] + y * b->linesize[1]);
            for (int x = 0; x < a->width; ++x) {
                int d = std::abs(static_cast<int>(ra[x] >> 6) - static_cast<int>(rb[x] >> 6));
                if (d > max_uv) max_uv = d;
            }
        }
        return {max_y, max_uv};
    };

    // Build realistic 4096-entry KWin mono GAMMA_LUT (gamma 2.2, 254 nits, 0.005 nit black floor)
    auto make_mono_lut = [&](uint64_t gen, bool identity_ctm_fallback) {
        auto st = std::make_shared<CrtcColorState>();
        st->generation = gen;
        st->has_gamma = true;
        st->has_ctm = identity_ctm_fallback;  // has_ctm=true forces exact texture pipeline (src_mode=3)
        st->gamma_lut.size = 4096;
        st->gamma_lut.rgba.resize(4096 * 4);
        for (uint32_t i = 0; i < 4096; ++i) {
            double x = static_cast<double>(i) / 4095.0;
            double nits = std::max(253.987 * std::pow(x, 2.2) - 0.005, 0.0);
            uint16_t pq16 = static_cast<uint16_t>(std::llround(std::clamp(pq_oetf(nits), 0.0, 1.0) * 65535.0));
            st->gamma_lut.rgba[i * 4 + 0] = pq16;
            st->gamma_lut.rgba[i * 4 + 1] = pq16;
            st->gamma_lut.rgba[i * 4 + 2] = pq16;
            st->gamma_lut.rgba[i * 4 + 3] = 0xFFFFu;
        }
        return st;
    };

    // Build Night Light / ICC per-channel RGB DEGAMMA_LUT + GAMMA_LUT (R != G != B)
    auto make_rgb_lut = [&](uint64_t gen, bool identity_ctm_fallback) {
        auto st = std::make_shared<CrtcColorState>();
        st->generation = gen;
        st->has_degamma = true;
        st->has_gamma = true;
        st->has_ctm = identity_ctm_fallback;
        st->degamma_lut.size = 1024;
        st->degamma_lut.rgba.resize(1024 * 4);
        st->gamma_lut.size = 4096;
        st->gamma_lut.rgba.resize(4096 * 4);
        for (uint32_t i = 0; i < 1024; ++i) {
            double x = static_cast<double>(i) / 1023.0;
            uint16_t r16 = static_cast<uint16_t>(std::llround(std::clamp(std::pow(x, 1.05), 0.0, 1.0) * 65535.0));
            uint16_t g16 = static_cast<uint16_t>(std::llround(std::clamp(std::pow(x, 1.00), 0.0, 1.0) * 65535.0));
            uint16_t b16 = static_cast<uint16_t>(std::llround(std::clamp(std::pow(x, 0.95), 0.0, 1.0) * 65535.0));
            st->degamma_lut.rgba[i * 4 + 0] = r16;
            st->degamma_lut.rgba[i * 4 + 1] = g16;
            st->degamma_lut.rgba[i * 4 + 2] = b16;
            st->degamma_lut.rgba[i * 4 + 3] = 0xFFFFu;
        }
        for (uint32_t i = 0; i < 4096; ++i) {
            double x = static_cast<double>(i) / 4095.0;
            double lin = std::pow(x, 2.2);
            uint16_t r16 = static_cast<uint16_t>(std::llround(pq_oetf(lin * 380.0) * 65535.0));
            uint16_t g16 = static_cast<uint16_t>(std::llround(pq_oetf(lin * 310.0) * 65535.0));
            uint16_t b16 = static_cast<uint16_t>(std::llround(pq_oetf(lin * 220.0) * 65535.0));
            st->gamma_lut.rgba[i * 4 + 0] = r16;
            st->gamma_lut.rgba[i * 4 + 1] = g16;
            st->gamma_lut.rgba[i * 4 + 2] = b16;
            st->gamma_lut.rgba[i * 4 + 3] = 0xFFFFu;
        }
        return st;
    };

    Config cfg;
    cfg.pixfmt = PixelFormat::P010;
    cfg.color_space = ColorSpace::Bt2020;
    cfg.color_range = ColorRange::Limited;
    cfg.dither = false;
    cfg.hdr = HdrMode::Pq;
    cfg.capture_cursor = false;

    auto vk = *VulkanCompute::create(cfg, false, {1, 0, 0, 0, 1, 0, 0, 0, 1}, {}, true);
    check(vk->configure_output(1280, 720).has_value(), "fast_lut configure_output 720p");

    auto db10 = *vk->create_test_dmabuf(1280, 720, 0, false, false, true);   // XRGB2101010
    auto db8  = *vk->create_test_dmabuf(1280, 720, 1, false, false, false);  // ARGB8888

    auto run_one = [&](const VulkanCompute::TestDmaBuf &db, uint32_t fourcc,
                       const std::shared_ptr<CrtcColorState> &st) -> AVFrame * {
        KmsFrame kf{};
        kf.primary.inode_key = db.inode_key;
        kf.primary.drm_fourcc = fourcc;
        kf.primary.width = db.width;
        kf.primary.height = db.height;
        kf.primary.drm_modifier = db.modifier;
        kf.primary.has_modifier = true;
        kf.primary.owns_fds = false;
        kf.primary.num_planes = 1;
        kf.primary.planes[0].fd = db.fd;
        kf.primary.planes[0].stride = db.stride;
        kf.primary.planes[0].size = db.stride * db.height;
        kf.crtc_color = st;
        auto res = vk->process_frame(kf);
        check(res.has_value(), "fast_lut process_frame");
        AVFrame *sw = download_p010(*res);
        av_frame_free(&(*res));
        return sw;
    };

    // 1) 10-bit 1:1 Mono LDS Direct (src_mode=4) vs Exact Texture Fallback (src_mode=3)
    AVFrame *mono_fast = run_one(db10, DRM_FORMAT_XRGB2101010, make_mono_lut(10, false));
    AVFrame *mono_ref  = run_one(db10, DRM_FORMAT_XRGB2101010, make_mono_lut(11, true));
    auto [d_mono_y, d_mono_uv] = max_p010_diff(mono_fast, mono_ref);
    av_frame_free(&mono_fast);
    av_frame_free(&mono_ref);
    check(d_mono_y <= 1 && d_mono_uv <= 1, "CRTC fast LDS mono direct matches exact texture LUT <= 1 LSB");

    // 2) 10-bit 1:1 RGB LDS Direct (src_mode=5, Night Light + DEGAMMA+GAMMA) vs Exact Texture Fallback
    AVFrame *rgb_fast = run_one(db10, DRM_FORMAT_XRGB2101010, make_rgb_lut(12, false));
    AVFrame *rgb_ref  = run_one(db10, DRM_FORMAT_XRGB2101010, make_rgb_lut(13, true));
    auto [d_rgb_y, d_rgb_uv] = max_p010_diff(rgb_fast, rgb_ref);
    av_frame_free(&rgb_fast);
    av_frame_free(&rgb_ref);
    check(d_rgb_y <= 1 && d_rgb_uv <= 1, "CRTC fast LDS RGB direct matches exact texture LUT <= 1 LSB");

    // 3) 8-bit 1:1 Mono LDS Lerp (src_mode=6) vs Exact Texture Fallback (src_mode=3)
    AVFrame *u8_fast = run_one(db8, DRM_FORMAT_ARGB8888, make_mono_lut(14, false));
    AVFrame *u8_ref  = run_one(db8, DRM_FORMAT_ARGB8888, make_mono_lut(15, true));
    auto [d_u8_y, d_u8_uv] = max_p010_diff(u8_fast, u8_ref);
    av_frame_free(&u8_fast);
    av_frame_free(&u8_ref);
    check(d_u8_y <= 1 && d_u8_uv <= 1, "CRTC fast LDS mono lerp (8-bit) matches exact texture LUT <= 1 LSB");

    // 4) 10-bit Downscaled Mono LDS Lerp (src_mode=6, 1280x720 -> 640x360) vs Exact Texture Fallback
    check(vk->configure_output(640, 360).has_value(), "fast_lut configure_output 360p");
    AVFrame *sc_fast = run_one(db10, DRM_FORMAT_XRGB2101010, make_mono_lut(16, false));
    AVFrame *sc_ref  = run_one(db10, DRM_FORMAT_XRGB2101010, make_mono_lut(17, true));
    auto [d_sc_y, d_sc_uv] = max_p010_diff(sc_fast, sc_ref);
    av_frame_free(&sc_fast);
    av_frame_free(&sc_ref);
    check(d_sc_y <= 2 && d_sc_uv <= 2, "CRTC fast LDS mono lerp (downscale) matches exact texture LUT <= 2 LSB");

    vk->destroy_test_dmabuf(db10);
    vk->destroy_test_dmabuf(db8);

    std::cout << std::format(
        "[PASS] hdr10_crtc_fast_lut_equivalence (vs exact texture LUT): "
        "mono10=({},{}) rgb10=({},{}) mono8=({},{}) scaled=({},{}) 10-bit LSB max diff\n",
        d_mono_y, d_mono_uv, d_rgb_y, d_rgb_uv, d_u8_y, d_u8_uv, d_sc_y, d_sc_uv);
}

void test_colorimetry_and_cursor_accuracy() {
    // Directly verify ITU-R BT.709 RGB->NV12/P010 pixel math and cursor compositing on GPU
    constexpr uint32_t W = 640, H = 360;
    auto expected_bt709_limited_y8 = [](uint8_t r8, uint8_t g8, uint8_t b8) -> double {
        const double r = r8 / 255.0, g = g8 / 255.0, b = b8 / 255.0;
        const double y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        return 16.0 + 219.0 * y;
    };
    auto expected_bt709_limited_cbcr8 = [](uint8_t r8, uint8_t g8, uint8_t b8) -> std::pair<double, double> {
        const double r = r8 / 255.0, g = g8 / 255.0, b = b8 / 255.0;
        const double y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        const double cb = 128.0 + 224.0 * ((b - y) / (2.0 * (1.0 - 0.0722)));
        const double cr = 128.0 + 224.0 * ((r - y) / (2.0 * (1.0 - 0.2126)));
        return {cb, cr};
    };

    // 1) NV12 Limited Range (dither off) + HW cursor compositing
    {
        Config cfg;
        cfg.pixfmt = PixelFormat::Nv12;
        cfg.color_space = ColorSpace::Bt709;
        cfg.color_range = ColorRange::Limited;
        cfg.dither = false;
        cfg.capture_cursor = true;

        auto vk = *VulkanCompute::create(cfg, false);
        check(vk->configure_output(W, H).has_value(), "colorimetry nv12 configure_output");
        auto db = *vk->create_test_dmabuf(W, H, 0, false);
        auto cur = *vk->create_test_dmabuf(64, 64, 0, true);

        KmsFrame kf{};
        kf.primary.inode_key = db.inode_key;
        kf.primary.drm_fourcc = DRM_FORMAT_ARGB8888;
        kf.primary.width = W;
        kf.primary.height = H;
        kf.primary.drm_modifier = db.modifier;
        kf.primary.has_modifier = true;
        kf.primary.owns_fds = false;
        kf.primary.num_planes = 1;
        kf.primary.planes[0].fd = db.fd;
        kf.primary.planes[0].stride = db.stride;
        kf.primary.planes[0].size = db.stride * H;

        kf.cursor.visible = true;
        kf.cursor.x = 200;
        kf.cursor.y = 100;
        kf.cursor.width = 64;
        kf.cursor.height = 64;
        kf.cursor.surface.inode_key = cur.inode_key;
        kf.cursor.surface.drm_fourcc = DRM_FORMAT_ARGB8888;
        kf.cursor.surface.width = 64;
        kf.cursor.surface.height = 64;
        kf.cursor.surface.drm_modifier = cur.modifier;
        kf.cursor.surface.has_modifier = true;
        kf.cursor.surface.owns_fds = false;
        kf.cursor.surface.num_planes = 1;
        kf.cursor.surface.planes[0].fd = cur.fd;
        kf.cursor.surface.planes[0].stride = cur.stride;
        kf.cursor.surface.planes[0].size = cur.stride * 64;

        auto res = vk->process_frame(kf);
        check(res.has_value(), "colorimetry nv12 process_frame");
        AVFrame *sw = av_frame_alloc();
        sw->format = AV_PIX_FMT_NV12;
        check(av_hwframe_transfer_data(sw, *res, 0) == 0, "colorimetry nv12 download");
        av_frame_free(&(*res));

        // Check gradient samples outside moving bar [0..64) and outside cursor [200..264)x[100..164)
        double max_y_err = 0.0, max_c_err = 0.0;
        for (uint32_t y = 200; y < 320; y += 16) {
            for (uint32_t x = 128; x < 580; x += 32) {
                const uint8_t r8 = static_cast<uint8_t>((x * 255u) / W);
                const uint8_t g8 = static_cast<uint8_t>((y * 255u) / H);
                const uint8_t b8 = 128u;
                const uint8_t actual_y = sw->data[0][y * static_cast<uint32_t>(sw->linesize[0]) + x];
                max_y_err = std::max(max_y_err, std::abs(static_cast<double>(actual_y) - expected_bt709_limited_y8(r8, g8, b8)));
                const uint8_t actual_cb = sw->data[1][(y / 2) * static_cast<uint32_t>(sw->linesize[1]) + (x & ~1u)];
                const uint8_t actual_cr = sw->data[1][(y / 2) * static_cast<uint32_t>(sw->linesize[1]) + (x & ~1u) + 1];
                auto [ecb, ecr] = expected_bt709_limited_cbcr8(r8, g8, b8);
                max_c_err = std::max(max_c_err, std::max(std::abs(actual_cb - ecb), std::abs(actual_cr - ecr)));
            }
        }
        check(max_y_err <= 1.5, "NV12 BT.709 limited Y accuracy <= 1.5 LSB");
        check(max_c_err <= 1.5, "NV12 BT.709 limited Cb/Cr accuracy <= 1.5 LSB");

        // Verify solid white cursor arrow pixel (rel x=2, y=10 => x=202, y=110) composited to Y=235
        const uint8_t cur_y = sw->data[0][110 * static_cast<uint32_t>(sw->linesize[0]) + 202];
        check(std::abs(static_cast<int>(cur_y) - 235) <= 1, "HW cursor white arrow composites to limited Y=235");

        av_frame_free(&sw);
        vk->destroy_test_dmabuf(db);
        vk->destroy_test_dmabuf(cur);
        std::cout << std::format(
            "[PASS] colorimetry_and_cursor_accuracy (NV12 BT.709 limited): max_y_err={:.2f} LSB, max_uv_err={:.2f} LSB, cursor_Y={}\n",
            max_y_err, max_c_err, cur_y);
    }

    // 2) P010 Limited Range (10-bit exact BT.709 math)
    {
        Config cfg;
        cfg.pixfmt = PixelFormat::P010;
        cfg.color_space = ColorSpace::Bt709;
        cfg.color_range = ColorRange::Limited;
        cfg.dither = false;
        cfg.capture_cursor = false;

        auto vk = *VulkanCompute::create(cfg, false);
        check(vk->configure_output(W, H).has_value(), "colorimetry p010 configure_output");
        auto db = *vk->create_test_dmabuf(W, H, 0, false);

        KmsFrame kf{};
        kf.primary.inode_key = db.inode_key;
        kf.primary.drm_fourcc = DRM_FORMAT_ARGB8888;
        kf.primary.width = W;
        kf.primary.height = H;
        kf.primary.drm_modifier = db.modifier;
        kf.primary.has_modifier = true;
        kf.primary.owns_fds = false;
        kf.primary.num_planes = 1;
        kf.primary.planes[0].fd = db.fd;
        kf.primary.planes[0].stride = db.stride;
        kf.primary.planes[0].size = db.stride * H;

        auto res = vk->process_frame(kf);
        check(res.has_value(), "colorimetry p010 process_frame");
        AVFrame *sw = av_frame_alloc();
        sw->format = AV_PIX_FMT_P010LE;
        check(av_hwframe_transfer_data(sw, *res, 0) == 0, "colorimetry p010 download");
        av_frame_free(&(*res));

        double max_y10_err = 0.0;
        for (uint32_t y = 200; y < 320; y += 16) {
            const auto *row = reinterpret_cast<const uint16_t *>(sw->data[0] + y * static_cast<uint32_t>(sw->linesize[0]));
            for (uint32_t x = 128; x < 580; x += 32) {
                const double r = static_cast<uint8_t>((x * 255u) / W) / 255.0;
                const double g = static_cast<uint8_t>((y * 255u) / H) / 255.0;
                const double b = 128.0 / 255.0;
                const double exp_y10 = 64.0 + 876.0 * (0.2126 * r + 0.7152 * g + 0.0722 * b);
                const int actual_y10 = static_cast<int>(row[x] >> 6);
                max_y10_err = std::max(max_y10_err, std::abs(actual_y10 - exp_y10));
            }
        }
        check(max_y10_err <= 1.5, "P010 BT.709 limited 10-bit Y accuracy <= 1.5 LSB");
        av_frame_free(&sw);
        vk->destroy_test_dmabuf(db);
        std::cout << std::format(
            "[PASS] colorimetry_p010_accuracy (P010 BT.709 limited): max_y10_err={:.2f} 10-bit LSB\n",
            max_y10_err);
    }

    // 3) SharpYUV chroma scaling regression test (must match BT.709 Cb/Cr within <= 1.5 LSB on smooth colors)
    {
        Config cfg;
        cfg.pixfmt = PixelFormat::Nv12;
        cfg.color_space = ColorSpace::Bt709;
        cfg.color_range = ColorRange::Limited;
        cfg.sharp_chroma = true;
        cfg.dither = false;
        cfg.capture_cursor = false;

        auto vk = *VulkanCompute::create(cfg, false);
        check(vk->configure_output(W, H).has_value(), "sharpyuv colorimetry configure_output");
        auto db = *vk->create_test_dmabuf(W, H, 0, false);

        KmsFrame kf{};
        kf.primary.inode_key = db.inode_key;
        kf.primary.drm_fourcc = DRM_FORMAT_ARGB8888;
        kf.primary.width = W;
        kf.primary.height = H;
        kf.primary.drm_modifier = db.modifier;
        kf.primary.has_modifier = true;
        kf.primary.owns_fds = false;
        kf.primary.num_planes = 1;
        kf.primary.planes[0].fd = db.fd;
        kf.primary.planes[0].stride = db.stride;
        kf.primary.planes[0].size = db.stride * H;

        auto res = vk->process_frame(kf);
        check(res.has_value(), "sharpyuv colorimetry process_frame");
        AVFrame *sw = av_frame_alloc();
        sw->format = AV_PIX_FMT_NV12;
        check(av_hwframe_transfer_data(sw, *res, 0) == 0, "sharpyuv colorimetry download");
        av_frame_free(&(*res));

        double max_y_err = 0.0, max_c_err = 0.0;
        for (uint32_t y = 200; y < 320; y += 16) {
            for (uint32_t x = 128; x < 580; x += 32) {
                const uint8_t r8 = static_cast<uint8_t>((x * 255u) / W);
                const uint8_t g8 = static_cast<uint8_t>((y * 255u) / H);
                const uint8_t b8 = 128u;
                const uint8_t actual_y = sw->data[0][y * static_cast<uint32_t>(sw->linesize[0]) + x];
                max_y_err = std::max(max_y_err, std::abs(static_cast<double>(actual_y) - expected_bt709_limited_y8(r8, g8, b8)));
                const uint8_t actual_cb = sw->data[1][(y / 2) * static_cast<uint32_t>(sw->linesize[1]) + (x & ~1u)];
                const uint8_t actual_cr = sw->data[1][(y / 2) * static_cast<uint32_t>(sw->linesize[1]) + (x & ~1u) + 1];
                auto [ecb, ecr] = expected_bt709_limited_cbcr8(r8, g8, b8);
                max_c_err = std::max(max_c_err, std::max(std::abs(actual_cb - ecb), std::abs(actual_cr - ecr)));
            }
        }
        check(max_y_err <= 1.5, "SharpYUV NV12 BT.709 Y accuracy <= 1.5 LSB");
        check(max_c_err <= 1.5, "SharpYUV NV12 BT.709 Cb/Cr accuracy <= 1.5 LSB (no desaturation)");
        av_frame_free(&sw);
        vk->destroy_test_dmabuf(db);
        std::cout << std::format(
            "[PASS] sharpyuv_colorimetry_accuracy (NV12 BT.709 limited): max_y_err={:.2f} LSB, max_uv_err={:.2f} LSB\n",
            max_y_err, max_c_err);
    }
}

void test_hevc_and_h264_codecs(const GpuEncodeSupport &gpu) {
    auto run_codec = [](Codec codec, AVCodecID ff_id, PixelFormat pf, const char *label) {
        const std::string out_path = std::format("/tmp/vkcap_test_codec_{}.mkv", label);
        std::filesystem::remove(out_path);
        Config cfg;
        cfg.output_path = out_path;
        cfg.fps = 60;
        cfg.codec = codec;
        cfg.codec_explicit = true;
        cfg.pixfmt = pf;
        cfg.capture_cursor = false;

        auto vk = *VulkanCompute::create(cfg, false);
        check(vk->configure_output(1280, 720).has_value(), "multi-codec configure_output");
        auto enc = *VideoEncoder::open(cfg, 1280, 720, vk->hw_device_ref(), vk->hw_frames_ref(), false);
        auto db = *vk->create_test_dmabuf(1280, 720, 0, false);
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < 30; ++i) {
            KmsFrame kf{};
            kf.primary.inode_key = db.inode_key;
            kf.primary.drm_fourcc = DRM_FORMAT_ARGB8888;
            kf.primary.width = 1280;
            kf.primary.height = 720;
            kf.primary.drm_modifier = db.modifier;
            kf.primary.has_modifier = true;
            kf.primary.owns_fds = false;
            kf.primary.num_planes = 1;
            kf.primary.planes[0].fd = db.fd;
            kf.primary.planes[0].stride = db.stride;
            kf.primary.planes[0].size = db.stride * 720;
            auto fres = vk->process_frame(kf);
            check(fres.has_value(), "multi-codec process_frame");
            AVFrame *avf = *fres;
            check(enc->encode_frame(avf, static_cast<int64_t>(i)).has_value(), "multi-codec encode_frame");
            av_frame_free(&avf);
        }
        check(enc->finish().has_value(), "multi-codec finish");
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        vk->destroy_test_dmabuf(db);
        verify_video_container(out_path, 1280, 720, 30, false, ff_id);
        std::filesystem::remove(out_path);
        std::cout << std::format("[PASS] codec_{} (1280x720): 30 frames in {:.3f}s ({:.1f} fps)\n",
                                 label, sec, 30.0 / sec);
    };

    if (gpu.hevc.supported) {
        run_codec(Codec::Hevc, AV_CODEC_ID_HEVC, PixelFormat::Nv12, "hevc_nv12");
        if (gpu.hevc.supports_10bit) {
            run_codec(Codec::Hevc, AV_CODEC_ID_HEVC, PixelFormat::P010, "hevc_p010");
        }
        // Verify live fMP4 CFR frame-0 duration (no Opus pre-skip stretch) + hvc1 codec tag
        {
            const std::string mp4_path = "/tmp/vkcap_test_hevc_fmp4_cfr.mp4";
            std::filesystem::remove(mp4_path);
            Config cfg;
            cfg.output_path = mp4_path;
            cfg.fps = 60;
            cfg.codec = Codec::Hevc;
            cfg.codec_explicit = true;
            cfg.pixfmt = PixelFormat::Nv12;
            cfg.audio = true;
            cfg.audio_codec = AudioCodec::Opus;
            cfg.capture_cursor = false;

            auto vk = *VulkanCompute::create(cfg, false);
            check(vk->configure_output(640, 360).has_value(), "fmp4 hevc configure_output");
            auto enc = *VideoEncoder::open(cfg, 640, 360, vk->hw_device_ref(), vk->hw_frames_ref(), true);
            auto db = *vk->create_test_dmabuf(640, 360, 0, false);
            const int afsz = enc->audio_frame_size();
            std::vector<float> pcm(static_cast<size_t>(afsz) * 2, 0.05f);
            int a_idx = 0;
            for (int i = 0; i < 30; ++i) {
                KmsFrame kf{};
                kf.primary.inode_key = db.inode_key;
                kf.primary.drm_fourcc = DRM_FORMAT_ARGB8888;
                kf.primary.width = 640;
                kf.primary.height = 360;
                kf.primary.drm_modifier = db.modifier;
                kf.primary.has_modifier = true;
                kf.primary.owns_fds = false;
                kf.primary.num_planes = 1;
                kf.primary.planes[0].fd = db.fd;
                kf.primary.planes[0].stride = db.stride;
                kf.primary.planes[0].size = db.stride * 360;
                auto fres = vk->process_frame(kf);
                check(fres.has_value(), "fmp4 hevc process_frame");
                AVFrame *avf = *fres;
                check(enc->encode_frame(avf, i).has_value(), "fmp4 hevc encode_frame");
                av_frame_free(&avf);
                if ((i % 6) != 5) {
                    check(enc->encode_audio_samples(pcm.data(), afsz, static_cast<int64_t>(a_idx) * afsz).has_value(),
                          "fmp4 hevc audio");
                    ++a_idx;
                }
            }
            check(enc->finish().has_value(), "fmp4 hevc finish");
            vk->destroy_test_dmabuf(db);

            AVFormatContext *fmt = nullptr;
            check(avformat_open_input(&fmt, mp4_path.c_str(), nullptr, nullptr) == 0, "open fmp4 hevc");
            check(avformat_find_stream_info(fmt, nullptr) >= 0, "find_stream_info fmp4 hevc");
            int vidx = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
            check(vidx >= 0, "fmp4 hevc video stream");
            check(fmt->streams[vidx]->codecpar->codec_tag == MKTAG('h', 'v', 'c', '1'),
                  "HEVC in MP4 uses hvc1 codec tag");
            AVPacket *pkt = av_packet_alloc();
            std::vector<int64_t> durs;
            while (av_read_frame(fmt, pkt) >= 0 && durs.size() < 4) {
                if (pkt->stream_index == vidx) durs.push_back(pkt->duration);
                av_packet_unref(pkt);
            }
            av_packet_free(&pkt);
            avformat_close_input(&fmt);
            check(durs.size() >= 3 && durs[0] == durs[1] && durs[1] == durs[2],
                  "live fMP4 with Opus preserves exact CFR frame-0 duration (no pre-skip stretch)");
            std::filesystem::remove(mp4_path);
            std::cout << std::format("[PASS] fmp4_cfr_and_hvc1_tag (dur[0..2]=[{},{},{}], tag=hvc1)\n",
                                     durs[0], durs[1], durs[2]);
        }
    }
    if (gpu.h264.supported) {
        run_codec(Codec::H264, AV_CODEC_ID_H264, PixelFormat::Nv12, "h264_nv12");
    }

    // Regression test: periodic IDR keyframes for HEVC & H.264 (idr_interval=0 in FFmpeg opts so
    // every I-frame at gop_size is an AV_PKT_FLAG_KEY IDR frame, required for Instant Replay & fMP4).
    auto verify_periodic_idr = [&](Codec codec, const char *label) {
        const std::string out_path = std::format("/tmp/vkcap_test_idr_{}.mkv", label);
        std::filesystem::remove(out_path);
        Config cfg;
        cfg.output_path = out_path;
        cfg.fps = 30;
        cfg.idr_interval = 15;
        cfg.scene_cut = false;
        cfg.codec = codec;
        cfg.codec_explicit = true;
        cfg.pixfmt = PixelFormat::Nv12;
        cfg.audio = false;
        cfg.capture_cursor = false;

        auto vk = *VulkanCompute::create(cfg, false);
        check(vk->configure_output(640, 360).has_value(), "periodic idr configure_output");
        auto enc = *VideoEncoder::open(cfg, 640, 360, vk->hw_device_ref(), vk->hw_frames_ref(), false);
        auto db = *vk->create_test_dmabuf(640, 360, 0, false);
        for (int i = 0; i < 45; ++i) {
            KmsFrame kf{};
            kf.primary.inode_key = db.inode_key;
            kf.primary.drm_fourcc = DRM_FORMAT_ARGB8888;
            kf.primary.width = 640;
            kf.primary.height = 360;
            kf.primary.drm_modifier = db.modifier;
            kf.primary.has_modifier = true;
            kf.primary.owns_fds = false;
            kf.primary.num_planes = 1;
            kf.primary.planes[0].fd = db.fd;
            kf.primary.planes[0].stride = db.stride;
            kf.primary.planes[0].size = db.stride * 360;
            auto fres = vk->process_frame(kf);
            check(fres.has_value(), "periodic idr process_frame");
            AVFrame *avf = *fres;
            check(enc->encode_frame(avf, i).has_value(), "periodic idr encode_frame");
            av_frame_free(&avf);
        }
        check(enc->finish().has_value(), "periodic idr finish");
        vk->destroy_test_dmabuf(db);

        AVFormatContext *fmt = nullptr;
        check(avformat_open_input(&fmt, out_path.c_str(), nullptr, nullptr) == 0, "open periodic idr mkv");
        check(avformat_find_stream_info(fmt, nullptr) >= 0, "find_stream_info periodic idr");
        int vidx = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
        check(vidx >= 0, "periodic idr video stream");
        AVPacket *pkt = av_packet_alloc();
        int key_count = 0;
        while (av_read_frame(fmt, pkt) >= 0) {
            if (pkt->stream_index == vidx && (pkt->flags & AV_PKT_FLAG_KEY)) ++key_count;
            av_packet_unref(pkt);
        }
        av_packet_free(&pkt);
        avformat_close_input(&fmt);
        std::filesystem::remove(out_path);
        check(key_count >= 3, "periodic IDR emits keyframe every gop_size frames (>=3 in 45 frames @ gop=15)");
        std::cout << std::format("[PASS] periodic_idr_{} (keyframes={} in 45 frames @ gop=15)\n", label, key_count);
    };
    if (gpu.hevc.supported) verify_periodic_idr(Codec::Hevc, "hevc");
    if (gpu.h264.supported) verify_periodic_idr(Codec::H264, "h264");
}

void test_audit_regressions() {
    auto parse_vec = [](std::vector<std::string> args, const Config *base = nullptr) {
        std::vector<char *> argv;
        argv.reserve(args.size());
        for (auto &s : args) argv.push_back(s.data());
        return parse_args(static_cast<int>(argv.size()), argv.data(), base);
    };

    ProfileTarget target{};
    target.width = 2560;
    target.height = 1440;
    target.refresh_hz = 144.0;

    // 1. -p desktop --codec hevc/h264 & -p master --rc cqp --codec h264
    {
        auto r = parse_vec({"vkcap", "-p", "desktop", "--codec", "hevc"});
        check(r.has_value(), "-p desktop --codec hevc must not fail on AV1 QP 62");
        check(adapt_config_to_target(*r, target).has_value(), "adapt desktop hevc");
        check(r->codec == Codec::Hevc && r->qp >= 0 && r->qp <= 51, "desktop hevc adapts to valid HEVC QP");

        auto r2 = parse_vec({"vkcap", "-p", "master", "--rc", "cqp", "--codec", "h264"});
        check(r2.has_value(), "-p master --rc cqp --codec h264 succeeds");
        check(adapt_config_to_target(*r2, target).has_value(), "adapt master h264");
        check(r2->qp == 18, "master cqp h264 adapts QP to 18 (not AV1 36)");
    }

    // 2. --no-dither preserved across adapt_config_to_target()
    {
        auto r = parse_vec({"vkcap", "-p", "gameplay", "--no-dither"});
        check(r.has_value() && !r->dither && r->dither_explicit, "--no-dither sets dither_explicit");
        check(adapt_config_to_target(*r, target).has_value(), "adapt gameplay --no-dither");
        check(!r->dither, "--no-dither preserved after adapt_config_to_target");
    }

    // 3. Explicit --qp on VBR profile, explicit -b on CQP profile, --rc vbr on CQP profile
    {
        auto r1 = parse_vec({"vkcap", "-p", "default", "--qp", "40"});
        check(r1.has_value() && r1->rc == RateControl::Cqp && r1->qp == 40, "--qp switches VBR profile to CQP");
        auto r2 = parse_vec({"vkcap", "-p", "desktop", "-b", "15M"});
        check(r2.has_value() && r2->rc == RateControl::Vbr && r2->bitrate == 15'000'000, "-b switches CQP profile to VBR");
        auto r3 = parse_vec({"vkcap", "-p", "desktop", "--rc", "vbr"});
        check(r3.has_value() && adapt_config_to_target(*r3, target).has_value(), "desktop --rc vbr adapts");
        check(r3->bitrate > 0 && r3->max_bitrate >= r3->bitrate, "desktop --rc vbr computes adaptive bitrate");
    }

    // 4. Positional output filename with saved defaults, --mic/--with-mic, clustered -p, idr_interval adaptation
    {
        Config saved{};
        saved.output_path = "/tmp/vkcap_default.mkv";
        saved.audio = false;
        saved.from_saved_defaults = true;
        auto r1 = parse_vec({"vkcap", "--instant-replay", "clip.mkv"}, &saved);
        check(r1.has_value() && r1->output_path == "clip.mkv", "positional output accepted with saved defaults");

        auto r2 = parse_vec({"vkcap", "--no-audio", "--mic"});
        check(r2.has_value() && r2->audio && r2->capture_mic, "--mic enables audio even after --no-audio");

        auto r3 = parse_vec({"vkcap", "--with-mic", "OUT.MKV"});
        check(r3.has_value() && r3->audio && r3->capture_mic && r3->mic_device.empty() && r3->output_path == "OUT.MKV",
              "--with-mic does not steal positional output");

        auto r4 = parse_vec({"vkcap", "-pcompact", "-f", "120"});
        check(r4.has_value() && r4->profile == "compact", "clustered -pcompact applies profile");
        check(adapt_config_to_target(*r4, target).has_value(), "adapt compact 120fps");
        check(r4->idr_interval == 480, "compact adapts 4s GOP to 480 frames at 120fps");
    }

    // 5. Reject NaN / Inf / overflow float inputs & expand bare "~"
    {
        check(!parse_vec({"vkcap", "--sharpen", "nan"}).has_value(), "reject --sharpen nan");
        check(!parse_vec({"vkcap", "--hdr-sdr-nits", "nan"}).has_value(), "reject --hdr-sdr-nits nan");
        check(!parse_vec({"vkcap", "-d", "inf"}).has_value(), "reject -d inf");
        check(!parse_vec({"vkcap", "-b", "1e20M"}).has_value(), "reject -b 1e20M");
        check(!parse_vec({"vkcap", "--system-volume", "nan"}).has_value(), "reject --system-volume nan");
        if (const char *home = std::getenv("HOME"); home && home[0] != '\0') {
            check(expand_user_path("~") == std::string(home), "expand_user_path expands bare ~");
        }
    }

    // 6. load_user_defaults sanitization
    {
        const std::filesystem::path bad_conf = "/tmp/vkcap_test_bad_defaults.conf";
        {
            std::ofstream f(bad_conf);
            f << "fps=0\nout_width=1921\nout_height=1080\nsharpen=nan\nqueue_size=0\nasync_depth=0\ncontainer_ext=.MP4\n";
        }
        auto lres = load_user_defaults(bad_conf);
        std::filesystem::remove(bad_conf);
        check(lres.has_value() && lres->has_value(), "sanitized bad defaults.conf loads");
        const Config &c = **lres;
        check(c.fps == 60 && c.out_width == 0 && c.out_height == 0 && c.queue_size == 4 && c.async_depth == 2,
              "bad defaults.conf values clamped/reset cleanly");
        check(std::isfinite(c.sharpen) && c.sharpen == 0.0f, "NaN sharpen sanitized");
    }

    // 7. FramePacer re-lock after on_resume preserves phase offset
    {
        const int64_t base = 1'000'000'000LL;
        FramePacer pacer(base, 60, 60.0);
        const int64_t vb0 = base + 5'000'000LL;  // vblank 5 ms after base
        pacer.observe_vblank(vb0, 1, vb0 + 1'000'000LL, 0);
        const int64_t locked_phase = pacer.phase_offset_ns();
        check(locked_phase != 0, "FramePacer acquires non-zero initial phase");
        pacer.on_resume();
        // Same vblank cadence after resume -> phase should remain stable, not jump to 0
        const int64_t vb1 = vb0 + 16'666'667LL;
        pacer.observe_vblank(vb1, 2, vb1 + 1'000'000LL, 0);
        check(std::abs(pacer.phase_offset_ns() - locked_phase) < 200'000LL,
              "FramePacer re-lock after on_resume preserves phase offset");
    }

    // 8. AdaptiveAudioBuffer FLAC (4608-frame) pause/resume cushion: zero underruns
    {
        AdaptiveAudioBuffer ring;
        std::vector<float> src(4608 * 2, 0.25f);
        std::vector<float> dst(4608 * 2, 0.0f);
        // Simulate long pause (5 seconds) with FLAC extra cushion kept fresh
        for (int i = 0; i < 60; ++i) {
            ring.push_frames(src.data(), 4608);
            ring.drain_excess_to_cushion(4608);
        }
        ring.trim_to_cushion(3000);  // Resume partway through a 4608-frame FLAC block
        ring.push_frames(src.data(), 1608);  // Remaining frames arrive before target_ns
        ring.pop_resampled(dst.data(), 4608);
        check(ring.stats().underruns == 0, "FLAC pause/resume cushion produces zero underruns");
    }

    // 9. Default profile resolves concrete quality (std_q) instead of -1; summary never lies about quality=1
    {
        ProfileTarget t4 = target;
        t4.av1.max_quality_levels = 4;  // max_q = 3 -> std_q = 2
        Config cd{};
        check(apply_profile(cd, "default", t4).has_value(), "apply default profile on 4-level GPU");
        check(cd.quality == 2, "default profile resolves concrete std_q=2 (not -1)");
        check(format_config_summary(cd).find("quality=2") != std::string::npos,
              "format_config_summary shows resolved quality=2");
        Config raw_auto{};
        check(raw_auto.quality == -1 && format_config_summary(raw_auto).find("quality=auto") != std::string::npos,
              "format_config_summary shows quality=auto when unresolved (-1)");
    }

    std::cout << "[PASS] audit_regressions (CLI, config sanitization, FramePacer, FLAC pause/resume)\n";
}

}  // namespace

int main() {
    test_cli_and_privileges();
    test_audit_regressions();
    test_experimental_features_unit();
    test_colorimetry_and_cursor_accuracy();

    const auto gpu = probe_gpu_encode_support();
    if (!gpu.probed || !gpu.has_any_codec()) {
        std::cout << "[SKIP] No Vulkan Video hardware encoder detected; GPU encode tests skipped.\n";
        std::cout << "All unit and compute tests passed.\n";
        return 0;
    }

    if (gpu.av1.supported) {
        test_kms_gpu_pipeline(PixelFormat::Nv12, 1920, 1080, 1920, 1080, 60, "mp4", true, true, true);
        if (gpu.av1.supports_10bit) {
            test_kms_gpu_pipeline(PixelFormat::P010, 1920, 1080, 1920, 1080, 60, "mkv", true, false, true);
        }
        test_kms_gpu_pipeline(PixelFormat::Nv12, 3840, 2160, 2560, 1440, 60, "webm", true);
        test_kms_gpu_pipeline(PixelFormat::Nv12, 3840, 2160, 1920, 1080, 60, "mkv", true);
        test_kms_gpu_pipeline(PixelFormat::Nv12, 3840, 2160, 3840, 2160, 180, "mkv", false);
        if (gpu.av1.supports_10bit) {
            test_fp16_bt2020_and_bframes();
        }
        test_instant_replay_and_crop();
        test_sharp_chroma_and_cas();
        test_scene_cut_forced_idr();
        if (gpu.av1.supports_10bit) {
            test_hdr10_pq_pipeline();
            test_hdr10_crtc_gamma_lut();
        }
    }
    test_hdr10_crtc_fast_lut_equivalence();
    test_hevc_and_h264_codecs(gpu);
    std::cout << "All KMS unit and GPU integration tests passed.\n";
    return 0;
}
