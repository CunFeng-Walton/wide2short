# wide2short

[繁體中文](README.zh-TW.md) · [Command examples](example.md) · [Developer guide](docs/agent-handoff.md)

Turn a landscape video into a portrait MP4. By default, the camera follows a person and renders 1080×1920 at the source frame rate. Segmentation can skip inference, but the writer still receives each source frame. If the audio ends early, FFmpeg pads it with silence rather than cutting off the video.

## Quick start

Run from the checkout in an isolated **Python 3.13+** environment with `ffmpeg` on `PATH`. Use `ffprobe` to inspect the result.

```bash
python3 -m pip install -e .
python3 -m reframe input.mp4 output.mp4
```

Use different paths for input, output and any debug preview. The first run may download model weights. For a CPU-only machine, use the [CPU recipe](example.md#cpu-only) to skip the default CUDA decoder probe.

The distribution is `auto-vertical-reframe` 0.2.2. Both `auto-reframe` and `auto_reframe.py` invoke the same CLI as `python3 -m reframe`. Run `python3 -m reframe --help` for all public options or `python3 -m reframe --diagnose-env` to inspect the environment. After a checkout update, refresh metadata with `python3 -m pip install --no-deps -e .` only if dependencies are already satisfied.

### Colab installation

In a fresh runtime, point this cell at your checkout:

```python
!python3 -u /content/wide2short/install_colab.py
```

[The installer](install_colab.py) removes MediaPipe and two old cached models, replaces overlapping OpenCV packages with `opencv-python`, and preserves installed PyTorch and TorchVision builds. It checks imports and reports CUDA availability in a new process. Restart the kernel if you already imported the affected packages. Keep the checkout for the editable install.

TorchCodec is optional and **not installed by [requirements.txt](requirements.txt)**. For NVDEC, match the wheel to the actual Python, PyTorch and CUDA builds and provide loadable FFmpeg shared libraries. A working `ffmpeg` command alone is insufficient. See [T4 setup and checks](docs/t4-validation.md).

## Choose the framing

| Goal | Options | What to expect |
| --- | --- | --- |
| Pick subjects | `--preset` | `talking_head` targets people by default. `sports`, `pets` and `cars` change the classes and camera limits. Override targets with `--classes`. |
| Stay with the initial subject | `--lock-first-subject` | A cut triggers re-evaluation. The same track ID may not survive a cut or prolonged occlusion. |
| Keep two people in view | `--two-person-framing` | [Podcast example](example.md#two-person-podcast) with switching and hold controls. |
| Reduce small movements | `--dead-zone`, `--pan-time` | Pan dead zone is a fraction of crop width and height, default `0` for every preset. Zoom has a separate dead zone. |
| Stop zoom changes | `--fixed-zoom` | Choose a value within the preset's zoom range. [Fixed zoom example](example.md#fixed-zoom-and-initial-subject). |
| Change output | `--output-width`, `--output-height`, `--video-encoder`, `--crf`, `--audio-bitrate` | Use even dimensions of at least 64 pixels. Encoding defaults to `auto`; `--post-restore` opts into denoising and sharpening. |

### `--precrop`: inference region

Only use `--precrop` when the subject stays in a known area. Detection, pose and saliency never search outside it, even when the subject leaves. The final crop can extend beyond it because rendering uses the original frame. Model resizing means half the input width need not halve the work.

| Setting | Horizontal span, full height | x bounds at 3840×2160 |
| --- | --- | --- |
| Omit the flag | 0–100% | 0–3840 |
| `left` | 0–50% | 0–1920 |
| `middle` | 25–75% | 960–2880 |
| `right` | 50–100% | 1920–3840 |

## Video decoding and processing

Decoding, model inference and encoding select devices independently. `--device 0` requests GPU 0 for YOLO, not for every stage. See [decoder commands](example.md#decoder-and-processing-modes).

| Path | Selection | Processing |
| --- | --- | --- |
| Default | `--video-decoder torchcodec --decode-device cuda:0` | Sequential batches of 4, configurable with `--decode-batch-size` from 1 to 8. `--frame-processing reference` uses NumPy images. |
| Tensor | `--frame-processing tensor` | Requires TorchCodec, PyTorch `.pt` YOLO weights and ByteTrack. Keeps preprocessing, the small DeepGaze window and crop/resize on tensors. |
| OpenCV | `--video-decoder opencv` | Skips TorchCodec entirely. Use `reference`, not `tensor`. |

### Fallback and failure boundaries

- During import, construction or validation of the first batch, `ImportError`, `OSError`, `RuntimeError`, `TypeError` or `AssertionError` logs a warning with the native traceback. OpenCV restarts at frame 1 and `tensor` becomes `reference`. This does not move models to CPU.
- `ValueError` and decode failures after the first batch stop the run. There is no midstream replay.
- TorchCodec checks presentation timestamps against the header FPS, falling back to the content average when the header rate is absent. It allows 1 ms rounding and warns on forward gaps of 1–4 whole frame slots, at most 10 slots per file. It does not insert frames. Later images therefore appear earlier than their source timestamps. Other discontinuities and off-grid VFR fail. OpenCV uses reported FPS without this per-frame check.

### Read the Summary

Keep stderr, stdout and FFmpeg diagnostics. Inspect `Summary.video_io` before treating a successful render as a hardware result.

| Question | Fields |
| --- | --- |
| Did the pipeline change? | Compare `requested_decoder` and `requested_frame_processing` with `decoder` and `frame_processing`. Check `decoder_fallback` and `decoder_fallback_reason`. |
| Did TorchCodec use NVDEC? | `actual_device` must match the requested CUDA device, `cpu_fallback_status_known` must be true and `cpu_fallback` false. CPU fallback is distinct from switching to OpenCV. |
| Why does FPS differ? | TorchCodec reports `fps_source`, `source_fps`, `metadata_fps`, `gap_count` and `pts_offset_frames`. Both gap counters count missing slots, not events. |

For output, compare `frames_processed` with the intended frame count and `video_encoder_actual` with `video_encoder_requested` at the top level. For a visible tracking problem, [save a debug preview](example.md#debug-preview-and-bounded-validation).

## Tune tracking and inference

### Pose and subject framing

YOLO26 segmentation and ByteTrack supply tracks. Pose estimates the head from nose, eye and ear keypoints, not a separate face detector. If the face is hidden, three reliable shoulder and hip points spanning both groups can establish torso geometry. Boxes and masks remain available when pose cues are weak.

| Options | Defaults and use |
| --- | --- |
| `--seg-model`, `--pose-model` | `yolo26n-seg.pt`, `yolo26n-pose.pt`. For local pose weights use a COCO-17 person `.pt` checkpoint. |
| `--device`, `--pose-batch-size` | `auto` for YOLO, up to `4` person regions per pose batch. |
| `--pose-imgsz`, `--pose-conf`, `--keypoint-conf` | `640`, `0.25`, `0.35`. Image size must be a positive multiple of 32. The thresholds apply to person boxes and individual keypoints respectively. |

### Adaptive segmentation

`--tracking-profile` controls how often models run, independently of the subject preset. Explicit options override the profile regardless of flag order.

| Profile | `--seg-max-gap` in frames | `--seg-max-age` in seconds | `--cue-interval` in seconds | `--pose-max-age` in seconds |
| --- | ---: | ---: | ---: | ---: |
| `conservative` | 3 | 0.1 | 0.2 | 0.2 |
| `balanced` (default) | 6 | 0.1 | 0.2 | 0.35 |
| `fast` | 6 | 0.1 | 0.25 | 0.4 |

These are ceilings. At 0.1 seconds, `balanced` allows at most 3 and 6 frames at 30 and 60 FPS, but 2 and 5 at 29.97 and 59.94 FPS. Stable pose and masks can extend the gap beyond 3. Optical flow corrects intermediate tracks; cuts, crossings, loss or failed flow can force earlier detection.

- `--seg-max-gap 1` requests segmentation every frame. `--pose-max-age 0` separately prevents pose reuse. A soft pose refresh can wait until the hard expiry.
- `--seg-skip-policy primary` gives less weight to distant low-risk tracks; `all` requires all tracks to settle. Thumbnail defaults are `--seg-thumbnail-mode lazy` and `--seg-thumbnail-method gray-area`.

### Three-tier composition and DeepGaze MR

L1 uses stable pose and masks. L2 uses low-resolution spectral residuals and motion. L3 can call DeepGaze MR when focus is ambiguous. The temporal window receives **16 consecutive source frames**, including frames without a YOLO call. A scene cut resets the window. A stable clip may never load the model, and an L3 decision can reuse a cache. Check `saliency_actual_forward_calls` for real inference.

`--saliency-device auto`, `--saliency-max-side 384` and `--saliency-interval 3` control the device, resolution and refresh interval. CUDA uses FP16 autocast by default. Use `--no-saliency-amp` for FP32. A forward failure can disable autocast and use the lightweight method. This is independent of decoder fallback.

## Development and validation

| Task | Start here |
| --- | --- |
| Run local checks or diagnose a regression | [Test guide](docs/new-testing-plan.md) |
| Understand current behavior and past evidence | [Handoff and report index](docs/agent-handoff.md) |
| Review proposed changes, not current behavior | [Refactor plan](docs/refactor-plan.en.md) |
| Verify NVDEC, NVENC and CUDA on a T4 | [T4 procedure](docs/t4-validation.md) · [Notebook](notebooks/colab-torchcodec.ipynb) |
| Review 4K portrait clips | [Selection and calibration](4K人像測試_PLAN.md) · [Notebook](notebooks/colab-youtube-validation.ipynb) |

Reports apply only to their recorded snapshots. CPU results, skipped CUDA tests and models with zero calls do not establish current GPU coverage.

## Origin and license

Built and maintained with AI. Derived from [KazKozDev/auto-vertical-reframe](https://github.com/KazKozDev/auto-vertical-reframe). [MIT license](LICENSE).
