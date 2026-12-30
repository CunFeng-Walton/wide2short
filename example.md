# Command examples

[Installation](README.md#quick-start) · [繁體中文手冊](README.zh-TW.md#快速開始) · [Validation guide](docs/new-testing-plan.md)

Replace the video paths with your own. Each command stands alone. Start with a short preview before rendering a long source. Model weights may download on first use.

## CPU only

Use OpenCV to avoid a CUDA startup probe, run both model groups on CPU and encode with software H.264. This recipe requires an FFmpeg build with `libx264`.

```bash
python3 -m reframe input.mp4 preview.mp4 \
    --video-decoder opencv --device cpu --saliency-device cpu \
    --video-encoder libx264 --max-frames 180
```

Remove `--max-frames 180` for the full video. If you have a compatible CPU TorchCodec installation and need timestamp checks, replace `--video-decoder opencv` with `--video-decoder torchcodec --decode-device cpu`. Check `video_io.decoder` to rule out a startup fallback.

## Decoder and processing modes

These examples request CUDA for both model groups. Only the decoder and processing mode change. The filenames correspond to the T4 collector's data paths, not its acceptance tests.

```bash
# OpenCV decoding and NumPy processing
python3 -m reframe input.mp4 baseline.mp4 \
    --device 0 --saliency-device cuda --video-decoder opencv

# Default TorchCodec CUDA decoding and NumPy processing
python3 -m reframe input.mp4 stage1.mp4 \
    --device 0 --saliency-device cuda

# TorchCodec with tensor processing, .pt YOLO weights and ByteTrack
python3 -m reframe input.mp4 stage2.mp4 \
    --device 0 --saliency-device cuda --frame-processing tensor
```

If the last command reports `opencv` and `reference`, inspect `decoder_fallback_reason` and the native traceback. [Startup fallback](README.md#fallback-and-failure-boundaries) does not recover a midstream error. Use the [T4 collector](docs/t4-validation.md) for comparable hardware measurements.

## Colab T4: central-half inference and subject lock

Use this when the subject stays in the middle half of the frame. `--precrop middle` limits the search, not the output crop. The camera will not search outside that region. `--no-saliency-amp` requests FP32 for DeepGaze. FFmpeg must support HEVC NVENC.

```bash
python3 -m reframe input.mp4 output_vertical.mp4 \
    --preset talking_head --device 0 --precrop middle \
    --lock-first-subject --saliency-device cuda --no-saliency-amp \
    --video-encoder hevc_nvenc
```

## Fixed zoom and initial subject

Keep zoom at 1.10× while allowing the camera to pan. The 8% dead zone filters small movements; `--pan-time` controls recentering. Subject lock cannot guarantee the same ID after a cut or long occlusion.

```bash
python3 -m reframe input.mp4 output_fixed.mp4 \
    --preset talking_head --lock-first-subject \
    --fixed-zoom 1.10 --dead-zone 0.08 --pan-time 0.55
```

## Two-person podcast

Allow a joint crop and set the minimum hold time in seconds rather than frames.

```bash
python3 -m reframe podcast.mp4 output_podcast.mp4 \
    --preset talking_head --two-person-framing \
    --two-person-threshold 0.75 --switch-score-threshold 1.25 \
    --subject-hold-seconds 0.6
```

## Sports and action

Limit the sports preset to people, bicycles and motorcycles. The pan settings preserve the earlier recipe's response and horizontal speed.

```bash
python3 -m reframe skate.mp4 output_sports.mp4 \
    --preset sports --classes person bicycle motorcycle \
    --pan-time 0.1902173913043478 --pan-speed-x 0.25
```

## Debug preview and bounded validation

Write the overlay to a separate file. Compare it with the clean output around cuts, crossings and occlusions. `--stats-interval 1` adds one-second segments and cut boundaries to the terminal log.

```bash
python3 -u -m reframe footage.mp4 output_test.mp4 \
    --preset talking_head --save-debug-preview --debug-path output_debug_hud.mp4 \
    --max-frames 90 --stats-interval 1 --native-debug \
    --log-level DEBUG --ffmpeg-log-level info
```

If `saliency_actual_forward_calls` is zero, the run did not exercise neural inference. Choose an ambiguous scene with at least 16 consecutive frames between cuts. Do not pass the removed `--saliency-model` option. For older command lines, see the [migration table](docs/agent-handoff.md#舊參數遷移).
