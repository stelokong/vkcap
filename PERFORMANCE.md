# `vkcap` Performance, Architecture & Design Philosophy

This document explains **how `vkcap` works internally**, **what optimizations it uses** to minimize game/compositor interference and CPU/GPU overhead compared to traditional Linux screen recorders (OBS Studio, `wf-recorder`, `ffmpeg -f kmsgrab`, and portal/PipeWire recorders), and **what `vkcap` intentionally does and does not try to be**.

---

## 1. Design Philosophy: Streamlined by Choice

### What `vkcap` Strives to Do
- **Zero compositor interference**: Never ask the Wayland/X11 compositor to allocate extra screencast buffers, run extra render passes, or hold swapchain images.
- **100% GPU-resident zero-copy video**: Display VRAM → Vulkan Compute → Hardware Video Encoder VRAM. Zero pixel bytes ever cross PCIe or touch system RAM.
- **Near-zero CPU footprint**: Keep steady-state recording to a fraction of a percent of total CPU, with lock-free audio capture, zero-allocation DRM ioctls, and minimal syscalls.
- **High visual & color fidelity**: Accurate opt-in EDID wide-gamut color inversion, linear FP16 scRGB & Rec.2020 OETF support, anti-aliased `AVCHROMA_LOC_LEFT` chroma filtering in both 1:1 and scaled modes, linear-light Catmull-Rom / supersampled area scaling, and static spatial dithering—all fused into a single compute dispatch.
- **Clean cross-vendor Vulkan 1.3+ portability**: Support AMD (RADV), NVIDIA, and Intel (ANV) through standard Khronos Vulkan, DRM/KMS, and Vulkan Video extensions without vendor-specific SDKs.

### What `vkcap` Intentionally Does Not Do
Traditional screen recorders accumulate dozens of capture backends (XSHM, XComposite, PipeWire portal, wlroots screencopy, KMS) paired with dozens of encoder backends (VA-API, NVENC, QSV, AMF, x264, x265, SVT-AV1) and a full scene-graph compositor. Maintaining that matrix creates fragile edge cases, duplicated synchronization bugs, extra buffer copies, and unpredictable latency.

`vkcap` intentionally commits to **one single, streamlined pipeline**:
**Linux DRM/KMS → Isolated Vulkan 1.3 Compute → Vulkan Video (`av1_vulkan` / `hevc_vulkan` / `h264_vulkan`) + Native PipeWire Audio.**

By keeping the pipeline narrow and uniform:
- There are no format-conversion fallbacks through CPU RAM (`swscale` / `glReadPixels`).
- Every vendor (AMD, NVIDIA, Intel) exercises the exact same Vulkan compute shader and Vulkan Video path.
- The hot path stays small, auditable, predictable, and far less likely to regress across driver or compositor updates.

---

## 2. Eliminating Game & Compositor Stutter

### 1. Bypassing the Compositor (Direct DRM/KMS Scanout)
Wayland screencast protocols (`xdg-desktop-portal` / PipeWire Screencast) require the compositor (KWin, Mutter, wlroots) to schedule an extra offscreen copy or retain swapchain buffers until the recorder consumes them. Under heavy 3D gaming load (e.g. 240–360 Hz competitive FPS), holding even 2–3 swapchain buffers introduces visible frame-pacing micro-stutter.

`vkcap` reads the already-scanned-out DRM/KMS primary plane (and optional hardware cursor plane) directly via `DRM_IOCTL_MODE_GETFB2` and `DRM_IOCTL_PRIME_HANDLE_TO_FD`. The compositor never knows `vkcap` is running and never waits on it.

### 2. Dual-`VkDevice` Isolation (Eliminating VCN Fence Pollution)
On AMDGPU/RADV, importing external KMS DMA-BUFs into the same `VkDevice` that runs Vulkan Video encoding places those scanout BOs on RADV's per-VM external BO list. Every hardware encode submission then attaches a read/write fence to the compositor's/game's scanout DMA-BUF, causing **6+ ms `SYNC_READ` stalls** on the display swapchain.

`vkcap` solves this with **Dual-`VkDevice` Isolation**:
- FFmpeg's `AVVulkanDeviceContext` (`vkctx->act_dev`) runs Vulkan Video encoding exclusively and **never imports** any scanout DMA-BUF.
- `vkcap` creates a separate, isolated **low-priority async compute `VkDevice`** (`compute_dev`, `VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR`, queue priority `0.0f`) on a dedicated compute-only queue family (when available).
- All external KMS primary and cursor DMA-BUFs are imported exclusively into `compute_dev`.
- FFmpeg's destination `AVVkFrame` surfaces are aliased into `compute_dev` via `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT` (with `VK_KHR_video_maintenance1` / `VK_IMAGE_CREATE_VIDEO_PROFILE_INDEPENDENT_BIT_KHR` properly chained, plus disjoint 2-plane `AVVkFrame` support for cross-vendor drivers).
- This drops scanout fence stalls on RADV from **~6.07 ms to 0.002 ms** while keeping actual GPU compute execution time (measured via `vkCmdWriteTimestamp2`) to **~0.016–0.09 ms/frame** at 1080p–4K (and **~0.10–0.18 ms/frame** under scaled or heavy 3D workloads).

### 3. DMA-BUF Synchronization Fast-Path
Before reading a scanout DMA-BUF, `vkcap` calls `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` (`DMA_BUF_SYNC_READ`, compile-time guarded for older kernels) followed by a non-blocking `poll(&pfd, 1, 0)`. When the scanout buffer is already signaled (>99% of frames), the sync fd is closed immediately without importing a Vulkan semaphore. Only if the buffer is still being rendered is the sync fd imported via `VK_SEMAPHORE_IMPORT_TEMPORARY_BIT` so the GPU waits without stalling the CPU.

---

## 3. Compute Shader Optimizations (`shaders/rgb_to_yuv.comp`)

Hardware cursor compositing, optional EDID wide-gamut color inversion, bicubic scaling, anti-aliased 4:2:0 chroma filtering, and 8-bit dithering all execute in **one single compute dispatch**—zero intermediate render targets and zero extra VRAM round-trips.

- **SPIR-V Specialization Constants (`constant_id = 0..22`) & Zero-Hitch Pre-Compilation**:
  - `kExact1To1`, `kHasCursor`, `kEnableDither`, `kConvertGamut`, the 9 floats of the 3×3 Bradford gamut matrix (`kGm00..kGm22`), `kSrcLinear`, `kDstBt2020Trc`, `kSharpChroma`, `kEnableSharpen`, `kSceneDetect`, `kDstPq`, `kSrcPq`, `kHdrSdrNits`, `kHdrScrgbNits`, and `kSharpenStrength` are specialized at pipeline creation so the driver's shader compiler completely dead-code-eliminates unused branches and constant-folds matrices into ISA.
  - Using a shared `VkPipelineCache`, `vkcap` pre-compiles **1:1 and scaled** variants—and in HDR10 mode, both **FP16 linear scRGB (`src_mode=1`)** and **pre-encoded PQ (`src_mode=2`)** variants—so neither frame 0 nor mid-recording Alt-Tab transitions between a composited scRGB desktop and a direct-scanout PQ game incur a `vkCreateComputePipelines()` stall.
- **SharpYUV Iterative Linear-Light 4:2:0 Chroma Refinement (`--sharp-chroma`)**:
  - Standard 4:2:0 subsampling washes out dark-saturated colored text and HUD overlays because averaging gamma-encoded pixels shifts luminance. `--sharp-chroma` (default on `desktop` and `master`) runs a fast 3-pass single-eval Gauss-Seidel linear-RGB solver over each `2×2` block (using exact sRGB / BT.2020-10 / PQ inverse EOTF + 4-lane vector OETF) with an early-out (`span <= 0.05`) that skips flat/smooth regions completely.
- **Single-Dispatch FidelityFX CAS Sharpening (`--sharpen <0..1>`)**:
  - When downscaling (`!kExact1To1`) with `--sharpen > 0`, the workgroup cooperatively populates a `34×34` LDS tile (`13,872 B < 16 KB` Vulkan minimum) after linear-light scaling and applies a 5-tap AMD FidelityFX Contrast Adaptive Sharpening cross-filter inside the same compute dispatch, reusing `rgb00..11` directly from VGPRs (only 8 LDS reads per thread vs 20) with zero extra render passes or VRAM traffic.
- **Zero-Stall GPU Scene-Cut Detection (`--scene-cut`)**:
  - When enabled (default on all profiles except `low-latency`, works on 100% of Vulkan 1.3 GPUs with zero subgroup-arithmetic requirement), lane `0` of each `32×32` workgroup (2,040 tiles @ 1080p, 8,160 @ 4K) emits its un-quantized `2×2` block into a 1024-byte `DEVICE_LOCAL` L2-cached VRAM buffer (`16×9` spatial luma grid + `64`-bin Y + `16`-bin Cb + `16`-bin Cr histograms)—**zero barriers, zero LDS, zero `totalBlocks` global atomic hotspot, preserving true bimodal histogram contrast**. A 1 KB `vkCmdCopyBuffer` transfers the summary to a persistently mapped host-coherent readback buffer, which `vkcap-enc` reads right after `wait_slot()` (zero extra fences or stalls) to force immediate IDR keyframes (`AV_PICTURE_TYPE_I` + `AV_FRAME_FLAG_KEY`) on genuine luma or chroma cuts while suppressing strobe flashes via a `max(fps/2, 15)`-frame cooldown synced to periodic `idr_interval` resets.
- **Compositor-Agnostic Native HDR10 (`--hdr auto|pq`) + Dynamic DRM CRTC LUT/CTM Replication**:
  - Reads the standard Linux kernel DRM `HDR_OUTPUT_METADATA` connector blob (`struct hdr_output_metadata`)—working identically across KDE Plasma/KWin, GNOME/Mutter, Hyprland, Sway, gamescope, and X11.
  - Dynamically tracks CRTC `DEGAMMA_LUT`, `CTM` (S31.32 sign-magnitude), and `GAMMA_LUT` blob IDs (0 allocations when unchanged) and uploads active 16-bit LUTs into hardware-interpolated `VK_FORMAT_R16G16B16A16_UNORM` textures. When compositors like KWin 6.2+ offload `gamma 2.2 → ST.2084 PQ` encoding to AMD CRTC `GAMMA_LUT`, `vkcap` composites the hardware cursor before the CRTC pipeline and replicates `DEGAMMA_LUT → CTM → GAMMA_LUT` directly in `rgb_to_yuv.comp`—switching seamlessly mid-recording when Alt-Tabbing to a direct-scanout 10-bit PQ game (`GAMMA_LUT = 0`) or FP16 linear scRGB desktop (`ABGR16161616F`). Writes full SMPTE ST 2086 + CTA-861.3 MaxCLL/MaxFALL metadata into both container side data and AV1/HEVC bitstream headers (`-units hdr`).
- **Full-Rate Native FP32 Shader Variants (`nv12` & `p010`)**:
  - At build time, `rgb_to_yuv.comp` compiles into two embedded SPIR-V binaries (`nv12` and `p010`). Keeping all color math in native FP32 eliminates `f16 <-> f32` pack/unpack overhead around texture fetches, gamut conversion, and image stores while still staying within 36–48 VGPRs (full 32 subgroups/SIMD occupancy).
- **`16×16` Square Tile Workgroups + Wave-0 Cooperative LDS Border + `subgroupShuffleUp` (SIMD8/Wave32/Wave64 Safe)**:
  - Each `16×16` workgroup processes a square `32×32` pixel tile (one `2×2` luma block + one UV sample per thread), matching 2D display micro-tile locality with 32-byte coalesced Y and UV stores.
  - In **both 1:1 and scaled modes**, lanes `1..15` reuse their left neighbor's already-fetched, cursor-blended, color-converted right-column texels directly from VGPRs via `subgroupShuffleUp(..., 1u)`.
  - Whenever gamut/linear conversion or scaling is active, **Wave 0 (`lid < 32`)** cooperatively computes all 32 left-edge border pixels (1 per lane, with overlapped `texelFetch`) into a tiny 384-byte `shared` array so all other waves skip border `finishColor()` completely (~30% less gamut ALU across the workgroup; passthrough 1:1 stays 100% barrier- and LDS-free). Intel ANV **SIMD8** subgroup boundaries (`gl_SubgroupSize < 16`) are handled cleanly via LDS without extra texture fetches.
- **Hardware `_SRGB` Decoding, Exact `pow()` OETF, 0-SFU Deg-5 EOTF, FP16 scRGB & Rec.2020 OETF**:
  - For 8-bit scanout formats (`XRGB8888`/`ARGB8888`/`XBGR8888`/`ABGR8888`), `vkcap` creates a mutable `_SRGB` image view (`VK_FORMAT_B8G8R8A8_SRGB` / `R8G8B8A8_SRGB`, with automatic fallback if unsupported on a modifier). Whenever scaling or gamut-converting, the GPU's fixed-function texture sampler decodes sRGB → linear **for free**, delivering true linear-light filtering and skipping shader EOTF entirely.
  - For 10-bit non-`_SRGB` scanout (`XRGB2101010`/`ARGB2101010`), `srgbToLinearF32()` uses a **0-SFU degree-5 Chebyshev polynomial** (`< 0.09` 8-bit LSB / `< 0.35` 10-bit LSB) so EOTF runs purely on full-rate VALUs and overlaps with the hardware `pow()` (`v_log_f32` + `v_exp_f32`, 2 SFU ops/ch) OETF—replacing the old 3-`sqrt` approximation (which issued 3 dependent SFU ops/ch) while also achieving exact `0.000` LSB OETF precision.
  - Linear FP16 scRGB (`ABGR16161616F`/`XBGR16161616F`) scanout buffers are detected automatically (`kSrcLinear = true`) so they convert directly through the gamut matrix and target OETF without crushing midtones. Outputting `--color-space bt2020` applies the exact ITU-R BT.2020-2 10-bit OETF matching `AVCOL_TRC_BT2020_10`.
- **Adaptive Linear-Light Scaling + Cursor AABB Early-Out**:
  - For scale ratios `≤ 1.55×` (upscaling, 1440p → 1080p, 4K → 1440p), factored 1D Catmull-Rom (`catmullRom1D()`) precomputes only 2 unique X and 2 unique Y weight sets per `2×2` block in linear light.
  - For downscale ratios `> 1.55×` (e.g. 4K → 1080p, 1440p → 720p, 4K → 720p), `sampleDownscaleArea()` switches to a 4-tap supersampled bilinear area filter (20% fewer texture fetches than 5-tap bicubic, full footprint coverage across `1.55×..4×`, zero aliasing/ringing).
  - Both 1:1 and scaled paths apply a `2×2` bounding-box early-out before `blendCursor()`, skipping cursor texture fetches across >99% of the screen.
- **Static Spatial Dual-R2 Quasirandom Triangular-PDF Dithering**:
  - 8-bit NV12 dithering uses the difference of two orthogonal plastic-constant (`R2`) quasirandom phases sharing dot products across luma and chroma—generating an exact triangular PDF in `[-0.5, +0.5]` LSB with half the `v_fract_f32` instructions of dual-IGN (10 vs 20), 2.4× cleaner blue-noise low-frequency suppression, and zero temporal grain that would waste video encoder bitrate.
- **Minimal Barriers & Fast Metadata Discard**:
  - Every frame transitions `dst_alias->image` from `VK_IMAGE_LAYOUT_UNDEFINED → VK_IMAGE_LAYOUT_GENERAL` (since the shader overwrites 100% of Y/UV pixels), cleanly re-entering after `VK_QUEUE_FAMILY_EXTERNAL` release and letting AMD DCC / Intel CCS discard stale compression metadata. Read-only source (`src.image` and `cur_img.image`) post-dispatch release barriers use `srcAccessMask = 0` to avoid unnecessary cache-flush hints.

---

## 4. CPU, Syscall, Frame-Pacing & Memory Optimizations

- **Fast-fail KMS probe & fresh frame 0**: `run_kms_pipeline()` probes KMS *before* initializing Vulkan so missing `CAP_SYS_ADMIN` or inactive displays fail in <1 ms, then immediately releases the probe's DMA-BUF FDs so frame `0` is grabbed fresh right at `base_ns` (never a stale pre-Vulkan scanout buffer).
- **Zero-allocation DRM/KMS hot path with borrowed cursor FDs & multi-monitor `SRC_X/Y/W/H`**: `grab_frame_dedup()` queries primary plane `FB_ID` + `SRC_X/Y/W/H` (supporting unified multi-monitor X11 framebuffers) and cursor plane properties via direct stack-allocated `DRM_IOCTL_MODE_OBJ_GETPROPERTIES` ioctls (with dynamic fallback only if >64 properties) and exports inside a **single `ScopedCapSysAdmin` window** per frame. Unchanged hardware cursor `fb_id`s are cached across frames (re-validated every 60 frames) and passed as zero-`dup`/zero-`close` borrowed FDs (`owns_fds = false`).
- **Zero-IOCTL + zero-compute duplicate-frame & modeset CFR fast-path**: Using `DRM_IOCTL_CRTC_GET_SEQUENCE`, whenever the CRTC vblank sequence has not advanced since the previous grab and primary `fb_id` + plane rect + cursor state are identical, `vkcap` skips all `CAP_SYS_ADMIN` / `GETFB2` / `PRIME` ioctls *and* skips the Vulkan compute dispatch entirely, reusing the previous GPU `AVFrame` via zero-copy `av_frame_clone()`. Brief transient KMS grab misses during Alt-Tab/modesets also clone `last_submitted_frame` to preserve strict CFR continuity with zero PTS gaps.
- **Asynchronous GPU compute pipelining (`submit_frame` / `wait_slot`) with GPU timestamp queries**: `VulkanCompute` maintains `max(queue_size + 3, 6)` independent `CmdSlot`s (command pool, command buffer, fence, semaphore, and 2-query `VkQueryPool`). The capture thread submits compute work and returns immediately (using C++20/23 `std::atomic::wait` / `notify_one` with 0% CPU wait if all slots are busy); `vkcap-enc` waits on the slot fence right before `avcodec_send_frame()` and reads hardware `vkCmdWriteTimestamp2` deltas for true GPU compute timing unaffected by queue wait.
- **Single-GPU zero-overhead device selection**: On multi-GPU systems, `VK_EXT_physical_device_drm` automatically matches the Vulkan physical device to the selected `/dev/dri/card*` node; on single-GPU systems, `/dev/dri` inspection short-circuits immediately without creating a temporary `VkInstance` or loading implicit Vulkan layers twice.
- **Multi-plane / disjoint DMA-BUF import**: Single-BO buffers take a zero-overhead single-allocation path; multi-BO compressed modifiers (such as Intel CCS) automatically use `VK_IMAGE_CREATE_DISJOINT_BIT` and `VkBindImagePlaneMemoryInfo`.
- **Flat L1-resident MRU caches with stale BO eviction**: Both the 12-entry `st_ino` DMA-BUF import cache (`src_cache`, with in-flight async slot eviction guards) and `AVVkFrame` alias cache (`dst_alias_cache`) are flat contiguous arrays on the single capture thread—no mutexes, no hash maps. Triple-buffered scanout hits indices `0..2` in L1 cache, while automatic stale-surface eviction (releasing scanout DMA-BUFs unused for >180 frames) and a compact `AVHWFramesContext` pool (`queue_size + async_depth + 6`) ensure destroyed desktop/game swapchain BOs are never left pinned in VRAM across fullscreen launches.
- **LIFO `AVBufferPool` probing**: Probes FFmpeg's LIFO hardware frame pool via `vkGetSemaphoreCounterValue()` using reusable empty `AVFrame` shells (`probe_shells`) to grab an idle `AVVkFrame` immediately without stalling on in-flight hardware encodes.
- **Coalesced muxer locking, crash-safe fragmented MP4 & recycled `AVPacket` pool**: `vkcap-enc`, `vkcap-aenc`, and `vkcap-mux` share a fixed 256-entry packet ring and a 32-entry recycled `AVPacket` pool with coalesced `pkt_mtx` locking. Live `.mp4` recordings use fragmented MP4 (`+frag_keyframe+delay_moov+default_base_moof+negative_cts_offsets`) for crash safety on every keyframe, true CFR frame-0 timing with Opus/AAC pre-skip edit lists, and instant 0 ms stop on Ctrl+C (avoiding multi-GB `+faststart` rewrites).
- **Zero-stutter, zero-VRAM Instant Replay (`--instant-replay`)**: Copies only the compressed hardware-encoded video bytes (`p->size`, ~2–50 KiB/frame) into plain CPU `AVPacket`s and immediately calls `av_packet_unref()` on the encoder packet so `av1_vulkan`'s multi-megabyte Vulkan `VkDeviceMemory` bitstream buffers are returned to FFmpeg's pool immediately (**0 GPU BOs / 0 VRAM / 0 GTT** held by the replay ring, **0 disk I/O** while buffering; audio packets are pushed zero-copy). A dedicated keyframe index deque (`replay_kf_seqs`) keeps rolling-window eviction strictly **O(1) amortized** even on 600-second 120 fps buffers. On save (`SIGUSR2` or `'s'`/`Enter`), takes an `O(1)` shallow `av_packet_ref()` snapshot (**~0.06 ms**, zero bitstream memcpy, shifting both video `pts`/`dts` and audio `pts` by `v_origin = min(v_base_pts, v_base_dts)` to preserve B-frame CTS offsets) and muxes straight to disk (with `+faststart` for `.mp4`) on a low-priority (`nice(10)`) `vkcap-save` thread.
- **Rational beat-centering CFR frame pacing (`FramePacer`)**:
  - Uses `CLOCK_MONOTONIC` `clock_nanosleep(TIMER_ABSTIME)` with `PR_SET_TIMERSLACK(1)`, per-thread `nice(-5)` priority on `vkcap` and `vkcap-aenc`, overflow-safe quotient/remainder tick math, and an immutable `base_ns` timeline (stalls advance `frame_idx` rather than shifting `base_ns`; `SIGUSR1` pause/resume atomically shifts `pause_offset_ns` across both video and audio).
  - Solves for the smallest reduced rational `p/q` (`q ∈ [1..12]`, comb spacing `≥ 1.0 ms`) matching `refresh_hz / fps`: integer multiples (`59.94/60/120/240/360/480/540 Hz`, `q = 1`) phase-lock to a post-vblank lead (`0.25–1.5 ms`), while non-integer gaming rates (`144/60` = `12/5`, `165/60` = `11/4`, `75/60`, `100/60`, `144/120`, `280/120`) center the entire `q`-frame beat comb halfway between vblank commits to eliminate beat-edge coin-flipping.
  - On fractional clock skew (`59.94 Hz`, `143.98 Hz`, `164.84 Hz`), wraps `phase_offset_ns_` atomically across `±lock_period / 2` in a single tick instead of clamping or slewing across vblank. Ignores stale PSR timestamps, gently relaxes phase to `0` during sustained VRR (3+ unstable intervals), and dynamically re-locks via `query_refresh_hz()` if a fullscreen game changes refresh rate or resolution mid-recording (clamping active `--crop` rects safely).
  - `--verbose` prints end-of-run pacing & audio sync diagnostics (`wake jitter avg/max µs`, `dup_reused`, `stall_skips`, `kms_misses`, `q_drops`, `vb_wraps`, audio crystal skew `ppm`, `underruns`, `overrun_trims`).

---

## 5. Low-Overhead, Zero-Drift, Glitch-Free Audio

- **Drift-free, click-free PI-controlled Catmull-Rom resampling (`AdaptiveAudioBuffer`)**:
  - Each PipeWire stream (`vkcap-system` and `vkcap-mic`) feeds its own cache-line-aligned **lock-free SPSC ring buffer** (`65536` frames—zero locks, zero syscalls, zero heap allocations inside the RT audio callback).
  - Instead of hard silence-padding or hard sample-dropping when the audio hardware crystal drifts relative to `CLOCK_MONOTONIC`, each stream runs an independent **4-point Catmull-Rom cubic fractional resampler** driven by a critically damped PI controller (`ζ ≈ 0.71`) behind a **2-pole cascaded EMA** (suppressing 1024/2048-frame PipeWire quantum sawtooth ripple to `< 10 ppm` for zero audible pitch flutter and zero cumulative A/V drift across arbitrary recording lengths).
- **Quantum-safe ~42.7 ms jitter cushion, dynamic channel handling & zero-dropout resume**:
  - Requests PipeWire's `960/48000` (20 ms) quantum to match Opus while maintaining a **`2048`-frame (~42.7 ms) cushion** paired with a matching ~42.7 ms wall-clock read offset in `vkcap-aenc` (stamping `pts = a_idx * a_frame_sz` anchored to `base_ns`). A half-cushion start gate (`1984` frames) lets 256, 512, 960, 1024, and 2048-frame PipeWire graph quanta start cleanly on packet 0 with **0.0 ms A/V offset** in the output file.
  - Hooks PipeWire's `param_changed` (`spa_format_audio_raw_parse`) to track negotiated channel counts dynamically, supporting zero-allocation stack upmixing for mono USB/XLR microphones and SMPTE 5.1/7.1 downmixing for multi-channel sinks.
  - On pause → resume, `trim_to_cushion()` retains the latest `2048` live frames with a 64-sample (~1.33 ms) fade-in instead of emptying the ring, resuming seamlessly with **0 ms audio dropout**.
- **Real-time tuned `libopus` (`compression_level = 5`)**: Feeds `AV_SAMPLE_FMT_FLT` directly to `libopus` with zero resampling and complexity `5` (~3× lower CPU usage during loud gameplay than default `10`, while remaining acoustically transparent at 192 kbps). Also supports AAC (`AV_SAMPLE_FMT_FLTP`) and 32-bit lossless FLAC (`AV_SAMPLE_FMT_S32`).
- **Independent gain + soft-limiting**: System audio and microphone have independent `0..1000%` linear gain passed through an `[[unlikely]]`-guarded `tanh` soft-limiter above `0.95` so boosted voice + game explosions never harshly clip.

---

## 6. Verified GPU Throughput

Measured via `ctest --test-dir build --output-on-failure --verbose` on **AMD Radeon RX 9060 XT (RADV GFX1200)**, Mesa RADV 26.3.1, FFmpeg 9.x (end-to-end DMA-BUF → Compute → `av1_vulkan` at auto `quality=2` → Mux → Full AV1 Software Decode Verification, plus `FramePacer` fractional/rational lock & `AdaptiveAudioBuffer` 960/1024/2048-quantum ±500 ppm + `trim_to_cushion()` zero-click verification). Compute times are hardware GPU timestamps measured via `vkCmdWriteTimestamp2`:

| Workload | End-to-End Throughput | GPU Compute Time (`vkCmdWriteTimestamp2`) |
| :--- | :---: | :---: |
| 1080p NV12 + HW Cursor + `_SRGB` Wide-Gamut → fMP4 (AV1 `q=2` + Opus) | **323 fps** | **0.030 ms / frame** |
| 1080p P010 (10-bit) + HW Cursor → MKV (AV1 `q=2` + Opus) | **326 fps** | **0.017 ms / frame** |
| 4K → 1440p Linear Catmull-Rom + `AVCHROMA_LOC_LEFT` + HW Cursor → WebM (AV1 `q=2`) | **187 fps** | **0.164 ms / frame** |
| 4K → 1080p Linear 4-Tap Area + `AVCHROMA_LOC_LEFT` + HW Cursor → MKV (AV1 `q=2`) | **327 fps** | **0.083 ms / frame** |
| 4K Native NV12 → MKV (AV1 `q=2`) | **86 fps** | **0.070 ms / frame** |
| 720p FP16 Linear scRGB → P010 BT.2020 OETF + Borrowed HW Cursor → MKV (AV1 `B-depth 2`) | **Decode verified** | **0.013 ms / frame** |
| Instant Replay + GPU Crop (1080p → 720p, 2s ring, O(1) eviction + Opus) | **0.046 ms snapshot** | Zero-stutter async mux, full decode verified |
