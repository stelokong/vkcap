#include "interactive.hpp"
#include "audio_capture.hpp"
#include "kms_capture.hpp"
#include "vulkan_compute.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <format>
#include <initializer_list>
#include <string>
#include <string_view>

namespace vkcap {

namespace {

std::string trim(std::string_view sv) {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    return std::string(sv);
}

std::string lower_copy(std::string_view sv) {
    std::string s(sv);
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

bool is_quit(std::string_view s) {
    std::string lo = lower_copy(s);
    return lo == "q" || lo == "quit" || lo == "exit";
}

bool prompt_line(std::istream &in, std::ostream &out, std::string_view prompt, std::string &line_out) {
    out << prompt << std::flush;
    std::string raw;
    if (!std::getline(in, raw)) {
        out << '\n';
        return false;
    }
    line_out = trim(raw);
    if (is_quit(line_out)) {
        return false;
    }
    return true;
}

bool prompt_yes_no(std::istream &in, std::ostream &out, std::string_view prompt, bool default_yes, bool &result) {
    std::string ans;
    while (true) {
        if (!prompt_line(in, out, prompt, ans)) return false;
        if (ans.empty()) {
            result = default_yes;
            return true;
        }
        const std::string lo = lower_copy(ans);
        if (lo == "y" || lo == "yes") { result = true; return true; }
        if (lo == "n" || lo == "no") { result = false; return true; }
        out << "   Please enter 'y' or 'n'.\n";
    }
}

bool prompt_int(std::istream &in, std::ostream &out, std::string_view label,
                int def_val, int min_v, int max_v, int &out_val) {
    std::string ans;
    while (true) {
        if (!prompt_line(in, out, std::format("{} [{}]: ", label, def_val), ans)) return false;
        if (ans.empty()) { out_val = def_val; return true; }
        int v = 0;
        auto [p, ec] = std::from_chars(ans.data(), ans.data() + ans.size(), v);
        if (ec == std::errc() && p == ans.data() + ans.size() && v >= min_v && v <= max_v) {
            out_val = v;
            return true;
        }
        out << std::format("   Please enter an integer between {} and {}.\n", min_v, max_v);
    }
}

bool prompt_float(std::istream &in, std::ostream &out, std::string_view label,
                  float def_val, float min_v, float max_v, float &out_val, int precision = 0) {
    std::string ans;
    const std::string prompt = (precision > 0)
        ? std::format("{} [{:.{}f}]: ", label, def_val, precision)
        : std::format("{} [{:.0f}]: ", label, def_val);
    while (true) {
        if (!prompt_line(in, out, prompt, ans)) return false;
        if (ans.empty()) { out_val = def_val; return true; }
        float v = 0.0f;
        auto [p, ec] = std::from_chars(ans.data(), ans.data() + ans.size(), v);
        if (ec == std::errc() && p == ans.data() + ans.size() && v >= min_v && v <= max_v) {
            out_val = v;
            return true;
        }
        out << std::format("   Please enter a number between {:.1f} and {:.1f}.\n", min_v, max_v);
    }
}

template <typename T>
bool prompt_choice(std::istream &in, std::ostream &out, std::string_view heading,
                   std::initializer_list<std::pair<std::string_view, T>> options,
                   size_t default_idx, T &out_val) {
    out << heading << '\n';
    size_t idx = 0;
    for (const auto &[label, _] : options) {
        out << std::format("   [{}] {}{}\n", idx + 1, label, idx == default_idx ? "  (default)" : "");
        ++idx;
    }
    std::string ans;
    while (true) {
        if (!prompt_line(in, out, std::format("   Choice [{}]: ", default_idx + 1), ans)) return false;
        if (ans.empty()) {
            out_val = (options.begin() + static_cast<ptrdiff_t>(default_idx))->second;
            return true;
        }
        size_t n = 0;
        auto [p, ec] = std::from_chars(ans.data(), ans.data() + ans.size(), n);
        if (ec == std::errc() && p == ans.data() + ans.size() && n >= 1 && n <= options.size()) {
            out_val = (options.begin() + static_cast<ptrdiff_t>(n - 1))->second;
            return true;
        }
        const std::string lo = lower_copy(ans);
        for (const auto &[label, val] : options) {
            if (lower_copy(label).starts_with(lo)) {
                out_val = val;
                return true;
            }
        }
        out << std::format("   Please enter 1..{} or an option name.\n", options.size());
    }
}

std::string format_volume_bar(double pct) {
    constexpr int kWidth = 20;
    // Scale bar across 0..200% (10% per step), show '+' when > 200%
    int filled = static_cast<int>(std::round(std::clamp(pct, 0.0, 200.0) / 10.0));
    std::string bar;
    bar.reserve(kWidth + 4);
    bar.push_back('[');
    for (int i = 0; i < kWidth; ++i) {
        bar.push_back(i < filled ? '=' : '-');
    }
    bar.push_back(']');
    if (pct > 200.0) bar.push_back('+');
    return bar;
}

bool prompt_volume_slider(std::istream &in, std::ostream &out, std::string_view label,
                          double default_pct, double &out_pct) {
    out << std::format("   {} {} {:.0f}%\n", label, format_volume_bar(default_pct), default_pct);
    std::string ans;
    while (true) {
        if (!prompt_line(in, out,
                         std::format("   Volume % (0..1000, e.g. 80, 100, 200%) [{:.0f}%]: ", default_pct),
                         ans)) {
            return false;
        }
        if (ans.empty()) {
            out_pct = default_pct;
            return true;
        }
        auto r = parse_volume_pct(ans);
        if (r) {
            out_pct = *r;
            out << std::format("   -> {} {} {:.0f}%\n", label, format_volume_bar(out_pct), out_pct);
            return true;
        }
        out << "   " << r.error() << '\n';
    }
}

bool prompt_display(std::istream &in, std::ostream &out,
                    const std::vector<KmsDisplayInfo> &disps,
                    size_t &disp_idx, std::string &display_out) {
    auto hdr_tag = [](const KmsDisplayInfo &d) -> std::string {
        if (!d.hdr_metadata.active) return {};
        return std::format(" [HDR10, {:.0f} nits]", d.hdr_metadata.max_display_nits);
    };
    if (disps.size() == 1) {
        out << std::format("Display: {} ({}x{} @ {:.1f} Hz{})\n\n",
                           disps[0].connector_name, disps[0].width, disps[0].height, disps[0].refresh_hz,
                           hdr_tag(disps[0]));
        disp_idx = 0;
        display_out = disps[0].connector_name;
        return true;
    }
    out << "Select display:\n";
    for (size_t i = 0; i < disps.size(); ++i) {
        const auto &d = disps[i];
        out << std::format("   [{}] {:<10} {}x{} @ {:.1f} Hz{}{}\n",
                           i + 1, d.connector_name, d.width, d.height, d.refresh_hz,
                           hdr_tag(d), i == 0 ? "  (default)" : "");
    }
    std::string ans;
    while (true) {
        if (!prompt_line(in, out, "   Display [1]: ", ans)) return false;
        if (ans.empty()) { disp_idx = 0; break; }
        size_t n = 0;
        auto [p, ec] = std::from_chars(ans.data(), ans.data() + ans.size(), n);
        if (ec == std::errc() && p == ans.data() + ans.size() && n >= 1 && n <= disps.size()) {
            disp_idx = n - 1;
            break;
        }
        bool matched = false;
        std::string lo = lower_copy(ans);
        for (size_t i = 0; i < disps.size(); ++i) {
            if (lower_copy(disps[i].connector_name) == lo) {
                disp_idx = i;
                matched = true;
                break;
            }
        }
        if (matched) break;
        out << std::format("   Please enter 1..{} or a connector name (e.g. {}).\n",
                           disps.size(), disps[0].connector_name);
    }
    display_out = disps[disp_idx].connector_name;
    out << '\n';
    return true;
}

bool prompt_mic_device(std::istream &in, std::ostream &out, std::string &mic_device_out) {
    auto mics_res = AudioCapture::enumerate_microphones();
    if (mics_res && !mics_res->empty()) {
        const auto &mics = *mics_res;
        out << "   Select microphone:\n";
        out << "     [1] System default microphone  (default)\n";
        for (size_t i = 0; i < mics.size(); ++i) {
            out << std::format("     [{}] {}  (id={}, {})\n",
                               i + 2, mics[i].description, mics[i].id, mics[i].name);
        }
        std::string ans;
        while (true) {
            if (!prompt_line(in, out, "   Microphone [1]: ", ans)) return false;
            if (ans.empty() || ans == "1") {
                mic_device_out.clear();
                return true;
            }
            size_t n = 0;
            auto [p, ec] = std::from_chars(ans.data(), ans.data() + ans.size(), n);
            if (ec == std::errc() && p == ans.data() + ans.size() && n >= 2 && n <= mics.size() + 1) {
                mic_device_out = mics[n - 2].name;
                return true;
            }
            const std::string lo = lower_copy(ans);
            for (const auto &m : mics) {
                if (lower_copy(m.name).find(lo) != std::string::npos ||
                    lower_copy(m.description).find(lo) != std::string::npos) {
                    mic_device_out = m.name;
                    return true;
                }
            }
            out << std::format("   Please enter 1..{} or part of a microphone name.\n", mics.size() + 1);
        }
    }
    out << "   (Using system default microphone — no PipeWire source list available)\n";
    mic_device_out.clear();
    return true;
}

bool prompt_audio_section(std::istream &in, std::ostream &out, Config &cfg, bool advanced) {
    if (!prompt_yes_no(in, out, "Record system audio (all applications)? [Y/n]: ", true, cfg.capture_system_audio)) {
        return false;
    }
    if (cfg.capture_system_audio) {
        if (!prompt_volume_slider(in, out, "System audio", 100.0, cfg.system_volume_pct)) return false;
    }

    if (!prompt_yes_no(in, out, "Record microphone? [y/N]: ", false, cfg.capture_mic)) {
        return false;
    }
    cfg.mic_device.clear();
    if (cfg.capture_mic) {
        if (!prompt_mic_device(in, out, cfg.mic_device)) return false;
        if (!prompt_volume_slider(in, out, "Microphone  ", 100.0, cfg.mic_volume_pct)) return false;
    }

    cfg.audio = cfg.capture_system_audio || cfg.capture_mic;

    if (advanced && cfg.audio) {
        if (!prompt_choice<AudioCodec>(in, out, "Audio codec:", {
                {"opus (recommended — low latency, best quality/size)", AudioCodec::Opus},
                {"aac  (broad MP4 compatibility)", AudioCodec::Aac},
                {"flac (lossless PCM audio, best in .mkv)", AudioCodec::Flac},
            }, 0, cfg.audio_codec)) {
            return false;
        }
        if (cfg.audio_codec != AudioCodec::Flac) {
            std::string ans;
            while (true) {
                if (!prompt_line(in, out, "Audio bitrate (e.g. 128k, 192k, 256k) [192k]: ", ans)) return false;
                if (ans.empty()) { cfg.audio_bitrate = 192'000; break; }
                auto r = parse_bitrate(ans);
                if (r) { cfg.audio_bitrate = *r; break; }
                out << "   " << r.error() << '\n';
            }
        }
    }
    return true;
}

bool prompt_resolution(std::istream &in, std::ostream &out,
                       const KmsDisplayInfo &d,
                       uint32_t max_coded_w, uint32_t max_coded_h,
                       Config &cfg) {
    const auto [clamped_w, clamped_h] = clamp_resolution_to_encoder(d.width, d.height, max_coded_w, max_coded_h);
    const bool native_exceeds = (clamped_w != d.width || clamped_h != d.height);
    if (native_exceeds) {
        out << std::format("   Note: display {}x{} exceeds this codec's encoder limit ({}x{}); defaulting to {}x{}.\n",
                           d.width, d.height, max_coded_w, max_coded_h, clamped_w, clamped_h);
    }
    const std::string prompt = native_exceeds
        ? std::format("Output resolution [{}x{}, or WxH e.g. 1920x1080]: ", clamped_w, clamped_h)
        : std::format("Output resolution [native {}x{}, or WxH e.g. 1920x1080]: ", d.width, d.height);

    std::string ans;
    while (true) {
        if (!prompt_line(in, out, prompt, ans)) return false;
        if (ans.empty()) {
            if (native_exceeds) {
                cfg.out_width = clamped_w;
                cfg.out_height = clamped_h;
            } else {
                cfg.out_width = 0;
                cfg.out_height = 0;
            }
            return true;
        }
        if (lower_copy(ans) == "native") {
            if (native_exceeds) {
                out << std::format("   Native {}x{} exceeds encoder limit ({}x{}). Please choose <= {}x{}.\n",
                                   d.width, d.height, max_coded_w, max_coded_h, clamped_w, clamped_h);
                continue;
            }
            cfg.out_width = 0;
            cfg.out_height = 0;
            return true;
        }
        auto res = parse_resolution(ans);
        if (res) {
            if ((max_coded_w > 0 && res->first > max_coded_w) ||
                (max_coded_h > 0 && res->second > max_coded_h)) {
                out << std::format("   Resolution {}x{} exceeds encoder limit ({}x{}).\n",
                                   res->first, res->second, max_coded_w, max_coded_h);
                continue;
            }
            cfg.out_width = res->first;
            cfg.out_height = res->second;
            return true;
        }
        out << "   " << res.error() << '\n';
    }
}

bool prompt_output_file(std::istream &in, std::ostream &out, Config &cfg) {
    const std::string def_out = cfg.output_path.empty() ? default_output_filename() : cfg.output_path;
    const bool has_audio = cfg.audio && (cfg.capture_system_audio || cfg.capture_mic);
    std::string ans;
    while (true) {
        if (!prompt_line(in, out, std::format("Output file (.mkv, .mp4, .webm, .ivf) [{}]: ", def_out), ans)) {
            return false;
        }
        const std::string chosen = ans.empty() ? def_out : expand_user_path(ans);
        if (auto compat = check_container_compatibility(chosen, cfg.codec, has_audio, cfg.audio_codec)) {
            const std::string lo = lower_copy(chosen);
            const bool hard_error = (lo.ends_with(".webm") || lo.ends_with(".ivf")) && cfg.codec != Codec::Av1;
            if (hard_error) {
                out << "   " << *compat << '\n';
                continue;
            }
            out << "   Note: " << *compat << '\n';
        }
        cfg.output_path = chosen;
        return true;
    }
}

std::string shell_quote(std::string_view s) {
    bool safe = !s.empty();
    for (char c : s) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (!(std::isalnum(uc) || c == '/' || c == '.' || c == '_' || c == '-' || c == '+' || c == ':' || c == '=' || c == '~')) {
            safe = false;
            break;
        }
    }
    if (safe) return std::string(s);
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    out.push_back('\'');
    return out;
}

std::string format_equiv_cli(const Config &cfg, const char *prog_name) {
    std::string cmd = prog_name ? prog_name : "vkcap";
    if (!cfg.display.empty()) cmd += std::format(" -D {}", cfg.display);
    if (!cfg.profile.empty() && cfg.profile != "default") {
        cmd += std::format(" -p {}", cfg.profile);
    } else {
        cmd += std::format(" -f {}", cfg.fps);
        if (cfg.codec == Codec::Hevc) cmd += " --codec hevc";
        else if (cfg.codec == Codec::H264) cmd += " --codec h264";
        if (cfg.pixfmt == PixelFormat::P010) cmd += " --pixfmt p010";
        if (cfg.rc == RateControl::Cqp && cfg.qp >= 0) cmd += std::format(" --rc cqp --qp {}", cfg.qp);
        else if (cfg.rc == RateControl::Vbr && cfg.bitrate > 0) {
            cmd += std::format(" --rc vbr -b {}k", cfg.bitrate / 1000);
            if (cfg.max_bitrate > 0) cmd += std::format(" --max-bitrate {}k", cfg.max_bitrate / 1000);
        } else if (cfg.rc == RateControl::Cbr && cfg.bitrate > 0) {
            cmd += std::format(" --rc cbr -b {}k", cfg.bitrate / 1000);
        }
        if (cfg.quality >= 0) cmd += std::format(" --quality {}", cfg.quality);
        if (cfg.tune == Tune::Default) cmd += " --tune default";
        else if (cfg.tune == Tune::Ll) cmd += " --tune ll";
        else if (cfg.tune == Tune::Ull) cmd += " --tune ull";
        else if (cfg.tune == Tune::Lossless) cmd += " --tune lossless";
        if (cfg.usage == Usage::Default) cmd += " --usage default";
        else if (cfg.usage == Usage::Stream) cmd += " --usage stream";
        else if (cfg.usage == Usage::Transcode) cmd += " --usage transcode";
        else if (cfg.usage == Usage::Conference) cmd += " --usage conference";
        if (cfg.content == Content::Default) cmd += " --content default";
        else if (cfg.content == Content::Desktop) cmd += " --content desktop";
        else if (cfg.content == Content::Camera) cmd += " --content camera";
        if (cfg.idr_interval > 0) cmd += std::format(" --idr-interval {}", cfg.idr_interval);
        if (cfg.async_depth != 4) cmd += std::format(" --async-depth {}", cfg.async_depth);
        if (cfg.b_depth != 1) cmd += std::format(" --b-depth {}", cfg.b_depth);
        if (cfg.device_index != 0) cmd += std::format(" --device {}", cfg.device_index);
        if (cfg.queue_size != 4) cmd += std::format(" --queue-size {}", cfg.queue_size);
        if (cfg.color_space == ColorSpace::Bt2020) cmd += " --color-space bt2020";
        if (cfg.color_range == ColorRange::Full) cmd += " --color-range full";
        if (cfg.pixfmt == PixelFormat::Nv12 && !cfg.dither) cmd += " --no-dither";
    }
    if (cfg.hdr == HdrMode::Off) {
        cmd += " --hdr off";
        if (cfg.input_gamut == InputGamut::Edid) cmd += " --input-gamut edid";
        else if (cfg.input_gamut == InputGamut::Auto) cmd += " --input-gamut auto";
        else if (cfg.input_gamut == InputGamut::DisplayP3) cmd += " --input-gamut p3";
        else if (cfg.input_gamut == InputGamut::Bt2020) cmd += " --input-gamut bt2020";
    } else {
        // --hdr auto is the default; only emit --hdr pq when explicitly forced
        if (cfg.hdr == HdrMode::Pq) cmd += " --hdr pq";
        if (cfg.hdr == HdrMode::Auto) {
            if (cfg.input_gamut == InputGamut::Edid) cmd += " --input-gamut edid";
            else if (cfg.input_gamut == InputGamut::Auto) cmd += " --input-gamut auto";
            else if (cfg.input_gamut == InputGamut::DisplayP3) cmd += " --input-gamut p3";
            else if (cfg.input_gamut == InputGamut::Bt2020) cmd += " --input-gamut bt2020";
        }
        if (std::abs(cfg.hdr_sdr_nits - 203.0f) > 0.5f) {
            cmd += std::format(" --hdr-sdr-nits {:.0f}", cfg.hdr_sdr_nits);
        }
        if (std::abs(cfg.hdr_scrgb_nits - 80.0f) > 0.5f) {
            cmd += std::format(" --hdr-scrgb-nits {:.0f}", cfg.hdr_scrgb_nits);
        }
    }
    if (cfg.sharp_chroma && cfg.profile != "desktop" && cfg.profile != "master") cmd += " --sharp-chroma";
    else if (!cfg.sharp_chroma && (cfg.profile == "desktop" || cfg.profile == "master")) cmd += " --no-sharp-chroma";
    if (cfg.sharpen > 0.001f) cmd += std::format(" --sharpen {:.2f}", cfg.sharpen);
    if (!cfg.scene_cut && cfg.profile != "low-latency") cmd += " --no-scene-cut";
    else if (cfg.scene_cut && cfg.profile == "low-latency") cmd += " --scene-cut";
    if (!cfg.audio || (!cfg.capture_system_audio && !cfg.capture_mic)) {
        cmd += " --no-sound";
    } else {
        if (!cfg.capture_system_audio) cmd += " --no-system-audio";
        else if (std::abs(cfg.system_volume_pct - 100.0) > 0.5) cmd += std::format(" --system-volume {:.0f}%", cfg.system_volume_pct);
        if (cfg.capture_mic) {
            if (cfg.mic_device.empty() || cfg.mic_device == "default") cmd += " --mic";
            else cmd += std::format(" --mic={}", shell_quote(cfg.mic_device));
            if (std::abs(cfg.mic_volume_pct - 100.0) > 0.5) cmd += std::format(" --mic-volume {:.0f}%", cfg.mic_volume_pct);
        }
        if (cfg.audio_codec == AudioCodec::Aac) cmd += " --audio-codec aac";
        else if (cfg.audio_codec == AudioCodec::Flac) cmd += " --audio-codec flac";
        if (cfg.audio_codec != AudioCodec::Flac && cfg.audio_bitrate != 192'000) {
            cmd += std::format(" --audio-bitrate {}k", cfg.audio_bitrate / 1000);
        }
    }
    if (cfg.crop.valid()) {
        cmd += std::format(" --crop {}x{}+{}+{}", cfg.crop.width, cfg.crop.height, cfg.crop.x, cfg.crop.y);
    }
    if (cfg.out_width > 0 && cfg.out_height > 0) cmd += std::format(" -s {}x{}", cfg.out_width, cfg.out_height);
    if (!cfg.capture_cursor) cmd += " --no-cursor";
    if (cfg.replay_seconds > 0) cmd += std::format(" --instant-replay {}", cfg.replay_seconds);
    if (cfg.duration_sec > 0.0) cmd += std::format(" -d {}", cfg.duration_sec);
    cmd += std::format(" -o {}", shell_quote(cfg.output_path));
    return cmd;
}

}  // namespace

std::expected<bool, std::string> run_interactive_setup(
    Config &cfg,
    const char *prog_name,
    std::istream &in,
    std::ostream &out,
    const std::filesystem::path &defaults_path) {
    // 0. Check if the user already has saved personal defaults
    bool had_saved_defaults = false;
    auto saved_res = load_user_defaults(defaults_path);
    if (saved_res && saved_res->has_value()) {
        had_saved_defaults = true;
        const Config &saved = **saved_res;
        out << "\n=== vkcap Saved Defaults ===\n"
            << format_config_summary(saved) << '\n';
        bool use_saved = true;
        if (!prompt_yes_no(in, out, "Use your saved default settings and start recording? [Y/n]: ", true, use_saved)) {
            return false;
        }
        if (use_saved) {
            // Preserve explicit CLI overrides passed alongside `-i` (e.g. `-i --instant-replay`, `-i -v`, `-i -o`, `-i -d`)
            const uint32_t cli_replay = cfg.replay_seconds;
            const bool cli_verbose = cfg.verbose;
            const double cli_dur = cfg.duration_sec;
            const bool cli_out_explicit = cfg.output_explicit;
            const std::string cli_out = cfg.output_path;
            cfg = saved;
            cfg.from_saved_defaults = true;
            if (cli_replay > 0) cfg.replay_seconds = cli_replay;
            if (cli_verbose) cfg.verbose = true;
            if (cli_dur > 0.0) cfg.duration_sec = cli_dur;
            if (cli_out_explicit) {
                cfg.output_path = cli_out;
                cfg.output_explicit = true;
            }
            out << '\n';
            return true;
        }
        out << '\n';
    }

    auto disps_res = KmsCapture::enumerate_displays();
    if (!disps_res) {
        return std::unexpected(disps_res.error());
    }
    const auto &disps = *disps_res;
    if (disps.empty()) {
        return std::unexpected("No connected active DRM/KMS displays found in /dev/dri/card*");
    }

    out << "=== vkcap Interactive Setup ===\n"
        << "Press Enter to accept any [default], or type 'q' to cancel.\n\n";

    // Choose Quick Setup (premade profile) vs Advanced Setup (every single setting)
    int mode = 1;
    if (!prompt_choice<int>(in, out, "Setup mode:", {
            {"Quick setup    (choose display, premade profile & audio/session options)", 1},
            {"Advanced setup (configure every video, color, audio & encoder parameter)", 2},
        }, 0, mode)) {
        return false;
    }
    out << '\n';

    size_t disp_idx = 0;
    if (!prompt_display(in, out, disps, disp_idx, cfg.display)) return false;

    // Probe target display + GPU capabilities so profile & advanced defaults are tailored to this system
    const auto &sel_disp = disps[disp_idx];
    ProfileTarget target{};
    target.width = sel_disp.width;
    target.height = sel_disp.height;
    target.refresh_hz = sel_disp.refresh_hz;
    target.display_label = std::format("{} {}x{}@{:.0f}Hz",
                                       sel_disp.connector_name, sel_disp.width, sel_disp.height, sel_disp.refresh_hz);
    if (auto gpu = probe_gpu_encode_support(cfg.device_index, cfg.device_explicit, sel_disp.card_path); gpu.probed) {
        if (!gpu.has_any_codec()) {
            return std::unexpected(no_encode_support_error(gpu.device_name));
        }
        gpu.apply_to(target);
    }

    if (mode == 1) {
        // --- Quick Setup: HDR/SDR choice + adaptive profile tailored to display & GPU ---
        const bool gpu_has_10bit = (target.av1.supported && target.av1.supports_10bit) ||
                                   (target.hevc.supported && target.hevc.supports_10bit);
        bool want_hdr = false;
        if (gpu_has_10bit) {
            if (sel_disp.hdr_metadata.active) {
                const std::string hp = std::format(
                    "HDR10 is active on {} ({:.0f} nits). Record in native HDR10 (10-bit PQ BT.2020)? [Y/n]: ",
                    sel_disp.connector_name, sel_disp.hdr_metadata.max_display_nits);
                if (!prompt_yes_no(in, out, hp, true, want_hdr)) return false;
            } else {
                if (!prompt_yes_no(in, out, "Record in native HDR10 (10-bit PQ BT.2020)? [y/N]: ", false, want_hdr)) {
                    return false;
                }
            }
            if (want_hdr) {
                cfg.hdr = sel_disp.hdr_metadata.active ? HdrMode::Auto : HdrMode::Pq;
                out << std::format("   -> HDR10 enabled ({}, 10-bit P010, BT.2020, ST.2084 PQ, limited range)\n\n",
                                   cfg.hdr == HdrMode::Auto ? "auto" : "pq");
            } else {
                // On an HDR monitor where user declined HDR, force --hdr off; on SDR keep --hdr auto
                cfg.hdr = sel_disp.hdr_metadata.active ? HdrMode::Off : HdrMode::Auto;
                out << '\n';
            }
        } else {
            cfg.hdr = HdrMode::Off;
        }

        // Filter target codecs to 10-bit capable encoders when HDR10 is chosen so profile
        // descriptions, QP/bitrate scaling, and scaled-resolution re-adaptation use the exact HDR codec.
        ProfileTarget quick_target = target;
        if (want_hdr) {
            if (!quick_target.av1.supports_10bit) quick_target.av1.supported = false;
            if (!quick_target.hevc.supports_10bit) quick_target.hevc.supported = false;
            quick_target.h264.supported = false;
        }

        const auto profiles = describe_profiles(quick_target);
        out << std::format("Select recording profile (tailored for {}{}{}):\n",
                           quick_target.display_label,
                           quick_target.gpu_name.empty() ? "" : " | ",
                           quick_target.gpu_name);
        for (size_t i = 0; i < profiles.size(); ++i) {
            out << std::format("   [{}] {:<15} {}\n       ({})\n",
                               i + 1, profiles[i].name, profiles[i].summary, profiles[i].details);
        }
        std::string ans;
        size_t prof_idx = 0;
        while (true) {
            if (!prompt_line(in, out, "   Profile [1]: ", ans)) return false;
            if (ans.empty()) { prof_idx = 0; break; }
            size_t n = 0;
            auto [p, ec] = std::from_chars(ans.data(), ans.data() + ans.size(), n);
            if (ec == std::errc() && p == ans.data() + ans.size() && n >= 1 && n <= profiles.size()) {
                prof_idx = n - 1;
                break;
            }
            if (apply_profile(cfg, ans, quick_target).has_value()) {
                prof_idx = profiles.size();
                break;
            }
            out << std::format("   Please enter 1..{} or a profile name.\n", profiles.size());
        }
        if (prof_idx < profiles.size()) {
            (void)apply_profile(cfg, profiles[prof_idx].name, quick_target);
        }
        auto enforce_quick_hdr = [&]() {
            if (!want_hdr) return;
            cfg.hdr = sel_disp.hdr_metadata.active ? HdrMode::Auto : HdrMode::Pq;
            cfg.codec_explicit = true;
            const bool upgraded_to_p010 = (cfg.pixfmt != PixelFormat::P010);
            cfg.pixfmt = PixelFormat::P010;
            cfg.pixfmt_explicit = true;
            cfg.color_space = ColorSpace::Bt2020;
            cfg.color_range = ColorRange::Limited;
            cfg.dither = false;
            cfg.input_gamut = InputGamut::Srgb;
            if (upgraded_to_p010 && (cfg.rc == RateControl::Vbr || cfg.rc == RateControl::Cbr) && cfg.bitrate > 0) {
                // Add 10-bit P010 bitrate headroom (+15%, rounded to 1 Mbps and capped to hardware ceiling)
                const auto &cc = quick_target.caps_for(cfg.codec);
                int64_t boosted = static_cast<int64_t>(std::llround((static_cast<double>(cfg.bitrate) * 1.15) / 1e6)) * 1'000'000LL;
                if (cc.max_hw_bitrate > 0) {
                    boosted = std::min<int64_t>(boosted, static_cast<int64_t>(cc.max_hw_bitrate));
                }
                cfg.bitrate = std::max<int64_t>(1'000'000LL, boosted);
                if (cfg.rc == RateControl::Vbr && cfg.max_bitrate > 0) {
                    int64_t max_b = static_cast<int64_t>(std::llround((static_cast<double>(cfg.max_bitrate) * 1.15) / 1e6)) * 1'000'000LL;
                    if (cc.max_hw_bitrate > 0) {
                        max_b = std::min<int64_t>(max_b, static_cast<int64_t>(cc.max_hw_bitrate));
                    }
                    cfg.max_bitrate = std::max(cfg.bitrate, max_b);
                }
            }
        };
        enforce_quick_hdr();

        out << "\nSession options (not set by profile):\n";
        if (!prompt_audio_section(in, out, cfg, false)) return false;
        if (!prompt_yes_no(in, out, "Capture hardware mouse cursor? [Y/n]: ", true, cfg.capture_cursor)) return false;
        const auto &cc = quick_target.caps_for(cfg.codec);
        if (!prompt_resolution(in, out, sel_disp, cc.max_coded_width, cc.max_coded_height, cfg)) return false;
        if (!prompt_output_file(in, out, cfg)) return false;
        // If user chose a scaled resolution in Quick Setup, re-tailor the profile's bitrate to the scaled size
        if (cfg.out_width > 0 && cfg.out_height > 0 && !cfg.profile.empty()) {
            ProfileTarget scaled_target = quick_target;
            scaled_target.width = cfg.out_width;
            scaled_target.height = cfg.out_height;
            Config re{};
            if (apply_profile(re, cfg.profile, scaled_target).has_value() &&
                (re.rc == RateControl::Vbr || re.rc == RateControl::Cbr)) {
                cfg.bitrate = re.bitrate;
                cfg.max_bitrate = re.max_bitrate;
                if (want_hdr) {
                    cfg.pixfmt = re.pixfmt;  // Let enforce_quick_hdr apply 10-bit boost cleanly if needed
                    enforce_quick_hdr();
                }
            }
        }
    } else {
        // --- Advanced Setup: Dynamic Range first, then every parameter tailored to SDR or HDR10 ---
        cfg.profile.clear();  // Custom advanced configuration (does not touch any profile)

        out << "-- GPU & Dynamic Range --\n";
        int dev_idx = static_cast<int>(cfg.device_index);
        if (!prompt_int(in, out, "Vulkan GPU device index", dev_idx, 0, 16, dev_idx)) return false;
        const bool dev_changed = (static_cast<uint32_t>(dev_idx) != cfg.device_index) || (dev_idx != 0 && !cfg.device_explicit);
        cfg.device_index = static_cast<uint32_t>(dev_idx);
        cfg.device_explicit = (dev_idx != 0);
        if (dev_changed) {
            if (auto gpu = probe_gpu_encode_support(cfg.device_index, cfg.device_explicit, sel_disp.card_path); gpu.probed) {
                if (!gpu.has_any_codec()) {
                    return std::unexpected(no_encode_support_error(gpu.device_name));
                }
                gpu.apply_to(target);
            }
        }

        const bool gpu_has_10bit = (target.av1.supported && target.av1.supports_10bit) ||
                                   (target.hevc.supported && target.hevc.supports_10bit);
        if (gpu_has_10bit) {
            if (!prompt_choice<HdrMode>(in, out, "Dynamic range (Auto / SDR / HDR10):", {
                    {sel_disp.hdr_metadata.active
                        ? std::format("Auto (HDR10 active on {} — {:.0f} nits, 10-bit ST.2084 PQ BT.2020)",
                                      sel_disp.connector_name, sel_disp.hdr_metadata.max_display_nits)
                        : "Auto (SDR on SDR displays, 10-bit HDR10 PQ when HDR is active)", HdrMode::Auto},
                    {"SDR  (force standard dynamic range)", HdrMode::Off},
                    {"PQ   (force native 10-bit HDR10 ST.2084 PQ BT.2020)", HdrMode::Pq},
                }, 0, cfg.hdr)) return false;
        } else {
            cfg.hdr = HdrMode::Off;
            out << "   Note: GPU lacks 10-bit P010 hardware encode; using SDR.\n";
        }
        const bool want_hdr = (cfg.hdr == HdrMode::Pq) ||
                              (cfg.hdr == HdrMode::Auto && sel_disp.hdr_metadata.active);

        out << "\n-- Video Format --\n";
        Codec rec_codec = best_codec_for(target).value_or(Codec::Av1);
        if (want_hdr && !target.caps_for(rec_codec).supports_10bit) {
            if (target.av1.supported && target.av1.supports_10bit) rec_codec = Codec::Av1;
            else if (target.hevc.supported && target.hevc.supports_10bit) rec_codec = Codec::Hevc;
        }
        const size_t def_codec_idx = (rec_codec == Codec::Av1) ? 0 : (rec_codec == Codec::Hevc ? 1 : 2);
        while (true) {
            if (!prompt_choice<Codec>(in, out, "Video codec:", {
                    {target.av1.supported
                        ? (want_hdr && !target.av1.supports_10bit ? "av1  (8-bit only — incompatible with HDR10)" : "av1  (supported on this GPU)")
                        : "av1  (not advertised by this GPU)", Codec::Av1},
                    {target.hevc.supported
                        ? (want_hdr && !target.hevc.supports_10bit ? "hevc (8-bit only — incompatible with HDR10)" : "hevc (H.265 — supported on this GPU)")
                        : "hevc (H.265 — not advertised)", Codec::Hevc},
                    {want_hdr
                        ? "h264 (8-bit only — incompatible with HDR10)"
                        : (target.h264.supported ? "h264 (AVC — supported on this GPU)" : "h264 (AVC — not advertised)"), Codec::H264},
                }, def_codec_idx, cfg.codec)) return false;
            if (want_hdr && !target.caps_for(cfg.codec).supports_10bit) {
                out << "   HDR10 requires a 10-bit capable codec (AV1 or HEVC). Please choose another codec.\n";
                continue;
            }
            break;
        }
        cfg.codec_explicit = true;

        // Use per-codec hardware capabilities for all subsequent defaults and limits
        const CodecEncodeCaps &cc = target.caps_for(cfg.codec);

        if (want_hdr) {
            cfg.pixfmt = PixelFormat::P010;
            cfg.pixfmt_explicit = true;
            out << "Pixel format: p010 (10-bit, automatically selected for HDR10)\n";
        } else {
            const bool p010_ok = cc.supports_10bit && (cfg.codec == Codec::Av1 || cfg.codec == Codec::Hevc);
            if (!prompt_choice<PixelFormat>(in, out, "Pixel format:", {
                    {"nv12 (8-bit + static R2 dithering)", PixelFormat::Nv12},
                    {p010_ok ? "p010 (10-bit, zero banding)" : "p010 (10-bit — not advertised by this GPU/codec)", PixelFormat::P010},
                }, 0, cfg.pixfmt)) return false;
        }

        if (!prompt_resolution(in, out, sel_disp, cc.max_coded_width, cc.max_coded_height, cfg)) return false;
        const uint32_t eff_w = cfg.out_width > 0 ? cfg.out_width : sel_disp.width;
        const uint32_t eff_h = cfg.out_height > 0 ? cfg.out_height : sel_disp.height;

        const int def_fps = static_cast<int>(recommended_standard_fps(sel_disp.refresh_hz));
        int fps_val = def_fps;
        if (!prompt_int(in, out, "Framerate (FPS)", def_fps, 1, 1000, fps_val)) return false;
        cfg.fps = static_cast<uint32_t>(fps_val);

        if (!prompt_yes_no(in, out, "Capture hardware mouse cursor? [Y/n]: ", true, cfg.capture_cursor)) return false;

        {
            std::string ans;
            while (true) {
                if (!prompt_line(in, out, "Auto-stop duration in seconds (0 = manual Ctrl+C) [0]: ", ans)) return false;
                if (ans.empty() || ans == "0") { cfg.duration_sec = 0.0; break; }
                double sec = 0.0;
                auto [p, ec] = std::from_chars(ans.data(), ans.data() + ans.size(), sec);
                if (ec == std::errc() && p == ans.data() + ans.size() && std::isfinite(sec) && sec >= 0.0 && sec <= 1e8) {
                    cfg.duration_sec = sec;
                    break;
                }
                out << "   Please enter a non-negative number of seconds.\n";
            }
        }

        out << "\n-- Rate Control & Encoder Tuning --\n";
        const size_t def_rc_idx = cc.supports_vbr ? 0 : (cc.supports_cqp ? 1 : 2);
        if (!prompt_choice<RateControl>(in, out, "Rate control mode:", {
                {cc.supports_vbr ? "vbr (variable bitrate — recommended, prevents bitrate spikes)" : "vbr (not advertised by this GPU)", RateControl::Vbr},
                {cc.supports_cqp ? "cqp (constant quality — uncapped bitrate, best for archival/desktop)" : "cqp (not advertised by this GPU)", RateControl::Cqp},
                {cc.supports_cbr ? "cbr (constant bitrate)" : "cbr (not advertised by this GPU)", RateControl::Cbr},
            }, def_rc_idx, cfg.rc)) return false;

        if (cfg.rc == RateControl::Cqp) {
            const int def_qp = default_qp_for_codec(cfg.codec);
            const int max_qp = max_qp_for_codec(cfg.codec);
            if (!prompt_int(in, out,
                            std::format("Quantizer QP (0..{}, lower = higher quality)", max_qp),
                            def_qp, 0, max_qp, cfg.qp)) {
                return false;
            }
            cfg.bitrate = 0;
            cfg.max_bitrate = 0;
        } else {
            cfg.qp = -1;
            const int64_t def_br = recommended_bitrate(
                eff_w, eff_h, cfg.fps, cfg.codec, cfg.pixfmt, 20.0, cc.max_hw_bitrate);
            const std::string def_br_label = std::format("{}M", def_br / 1'000'000);
            std::string ans;
            while (true) {
                if (!prompt_line(in, out,
                                 std::format("Target bitrate (e.g. 20M, 35M) [{}]: ", def_br_label),
                                 ans)) return false;
                if (ans.empty()) { cfg.bitrate = def_br; break; }
                auto r = parse_bitrate(ans);
                if (r) { cfg.bitrate = *r; break; }
                out << "   " << r.error() << '\n';
            }
            if (cfg.rc == RateControl::Vbr) {
                while (true) {
                    if (!prompt_line(in, out, "Max bitrate (Enter for 1.5x target): ", ans)) return false;
                    if (ans.empty()) { cfg.max_bitrate = 0; break; }
                    auto r = parse_bitrate(ans);
                    if (r) { cfg.max_bitrate = *r; break; }
                    out << "   " << r.error() << '\n';
                }
            } else {
                cfg.max_bitrate = 0;
            }
        }

        const int max_q = static_cast<int>(std::max<uint32_t>(1u, cc.max_quality_levels)) - 1;
        const int def_q = (max_q <= 1) ? max_q : std::max(1, (max_q + 1) / 2);
        if (!prompt_int(in, out,
                        std::format("Encoder quality level (0..{}, higher = slower)", std::max(max_q, 3)),
                        def_q, 0, std::max(max_q, 3), cfg.quality)) return false;

        if (!prompt_choice<Tune>(in, out, "Encoder tune:", {
                {"hq       (high quality)", Tune::Hq},
                {"default", Tune::Default},
                {"ll       (low latency)", Tune::Ll},
                {"ull      (ultra-low latency)", Tune::Ull},
                {"lossless", Tune::Lossless},
            }, 0, cfg.tune)) return false;

        if (!prompt_choice<Usage>(in, out, "Encoder usage:", {
                {"record", Usage::Record},
                {"stream", Usage::Stream},
                {"transcode", Usage::Transcode},
                {"conference", Usage::Conference},
                {"default", Usage::Default},
            }, 0, cfg.usage)) return false;

        if (!prompt_choice<Content>(in, out, "Content hint:", {
                {"rendered (games / 3D)", Content::Rendered},
                {"desktop  (UI / text)", Content::Desktop},
                {"camera", Content::Camera},
                {"default", Content::Default},
            }, 0, cfg.content)) return false;

        if (!prompt_int(in, out, "Keyframe/IDR interval in frames (0 = auto 4s w/ scene-cut, 2s without)", 0, 0, 100000, cfg.idr_interval)) return false;
        if (!prompt_int(in, out, "GPU async encode depth (1..64, recommended = 4)", 4, 1, 64, cfg.async_depth)) return false;
        const int def_b = cc.supports_b_frames ? 2 : 1;
        if (!prompt_int(in, out, "Max B-frame depth (1..8, 2 = recommended when B-frames supported)", def_b, 1, 8, cfg.b_depth)) return false;
        cfg.b_depth_explicit = true;
        int qsz = 4;
        if (!prompt_int(in, out, "GPU-to-encoder queue depth (1..64)", 4, 1, 64, qsz)) return false;
        cfg.queue_size = static_cast<size_t>(qsz);

        if (!prompt_yes_no(in, out, "Enable GPU scene-cut detection (adaptive IDR keyframes)? [Y/n]: ", true, cfg.scene_cut)) {
            return false;
        }
        cfg.scene_cut_explicit = true;

        out << "\n-- Color Management & Filtering --\n";
        if (want_hdr) {
            cfg.color_space = ColorSpace::Bt2020;
            cfg.color_range = ColorRange::Limited;
            cfg.dither = false;
            cfg.input_gamut = InputGamut::Srgb;
            if (sel_disp.hdr_metadata.crtc_gamma_lut_active) {
                out << std::format(
                    "HDR10 color: BT.2020 / ST.2084 PQ / Limited (active CRTC GAMMA_LUT, {:.0f} nits peak)\n"
                    "   (Direct-scanout fallbacks kept at cursor=203 nits, scRGB=80 nits)\n",
                    sel_disp.hdr_metadata.max_display_nits);
            } else {
                out << "HDR10 color: BT.2020 / ST.2084 PQ / Limited range (10-bit P010)\n";
                if (cfg.capture_cursor) {
                    if (!prompt_float(in, out, "Direct-scanout/FP16 HDR cursor SDR white in nits (10..1000)",
                                      203.0f, 10.0f, 1000.0f, cfg.hdr_sdr_nits)) return false;
                }
                if (!prompt_float(in, out, "FP16 scRGB 1.0 reference luminance in nits (10..1000)",
                                  80.0f, 10.0f, 1000.0f, cfg.hdr_scrgb_nits)) return false;
            }
        } else {
            if (!prompt_choice<InputGamut>(in, out, "Input framebuffer gamut:", {
                    {"srgb   (passthrough — no gamut correction)", InputGamut::Srgb},
                    {"edid   (opt-in: convert from display EDID primaries)", InputGamut::Edid},
                    {"auto   (opt-in: EDID wide-gamut on Wayland -> target)", InputGamut::Auto},
                    {"p3     (Display P3)", InputGamut::DisplayP3},
                    {"bt2020 (BT.2020)", InputGamut::Bt2020},
                }, 0, cfg.input_gamut)) return false;

            if (!prompt_choice<ColorSpace>(in, out, "Output color space:", {
                    {"bt709  (SDR standard)", ColorSpace::Bt709},
                    {"bt2020 (wide gamut container)", ColorSpace::Bt2020},
                }, 0, cfg.color_space)) return false;

            if (!prompt_choice<ColorRange>(in, out, "Color range:", {
                    {"limited (TV / 16-235 — standard video)", ColorRange::Limited},
                    {"full    (PC / 0-255)", ColorRange::Full},
                }, 0, cfg.color_range)) return false;

            if (cfg.pixfmt == PixelFormat::Nv12) {
                if (!prompt_yes_no(in, out, "Enable static spatial R2 dithering for 8-bit NV12? [Y/n]: ", true, cfg.dither)) {
                    return false;
                }
            }
        }

        const bool def_sharp = (cfg.content == Content::Desktop);
        if (!prompt_yes_no(in, out,
                           def_sharp
                               ? "Enable SharpYUV linear-light 4:2:0 chroma refinement (crisp colored text)? [Y/n]: "
                               : "Enable SharpYUV linear-light 4:2:0 chroma refinement (crisp colored text)? [y/N]: ",
                           def_sharp, cfg.sharp_chroma)) {
            return false;
        }
        cfg.sharp_chroma_explicit = true;

        if (cfg.out_width > 0 && cfg.out_height > 0 &&
            (cfg.out_width != sel_disp.width || cfg.out_height != sel_disp.height)) {
            if (!prompt_float(in, out, "FidelityFX CAS downscale sharpening strength (0.0..1.0, 0 = off)",
                              0.0f, 0.0f, 1.0f, cfg.sharpen, 2)) return false;
        }

        out << "\n-- Audio & Volume --\n";
        if (!prompt_audio_section(in, out, cfg, true)) return false;

        out << "\n-- Output --\n";
        if (!prompt_output_file(in, out, cfg)) return false;
    }

    out << "\nSelected configuration:\n"
        << format_config_summary(cfg)
        << "\nEquivalent CLI:\n  " << format_equiv_cli(cfg, prog_name) << "\n\n";

    // Optional: save as personal defaults (never touches built-in profiles)
    bool save_def = false;
    const std::string save_prompt = had_saved_defaults
        ? "Overwrite your saved defaults with these settings? (choosing 'n' keeps previous defaults) [y/N]: "
        : "Save these settings as your personal defaults for future runs? [y/N]: ";
    if (!prompt_yes_no(in, out, save_prompt, false, save_def)) return false;
    if (save_def) {
        auto sres = save_user_defaults(cfg, defaults_path);
        if (!sres) {
            out << "Warning: could not save defaults: " << sres.error() << '\n';
        } else {
            out << "Saved personal defaults to " << defaults_path.string() << '\n';
        }
    }
    cfg.from_saved_defaults = true;  // Interactive choices are already finalized for this target
    out << '\n';
    return true;
}

}  // namespace vkcap
