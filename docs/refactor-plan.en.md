# Refactor plan: configuration, decoder fallback and frame decisions

[繁體中文](refactor-plan.md) · [Current implementation](agent-handoff.md) · [Local tests](new-testing-plan.md) · [T4 validation](t4-validation.md)

**Status: design agreed, not implemented.** Decisions dated 2026-11-09, baseline `abc6f15`. Record current behavior before separating responsibilities. Only the error policies in step 2 may change observable behavior.

## Locate the coupling

| Baseline observation | Design consequence |
| --- | --- |
| [auto_reframe.py](../auto_reframe.py) has 6 lines and [__main__.py](../reframe/__main__.py) has 4. Both call [cli.main](../reframe/cli.py). | Keep both thin entry points and one parser. |
| [pipeline._process_video](../reframe/pipeline.py) has 645 lines and 70 `if` statements. It writes `args.runtime_fps` and `args.max_missed_frames` and calls `replace(args, frame_processing=...)` on fallback. | Separate requests from runtime results. Moving argparse alone cannot do that. |
| [segmentation](../reframe/perception/segmentation.py) has 734 lines, 129 `if` statements and 5 assignments to `_interval`. [cascade](../reframe/saliency/cascade.py) has 485 lines and 77 `if` statements. | Centralize each machine's transition rules without merging their state spaces. |
| Constructing a decoder for `cuda:0` with PyTorch 2.14.1+cpu and TorchCodec 0.17.0+cpu locally raised `RuntimeError: Unsupported device: cuda:0`. | Neither `RuntimeError` alone nor its message identifies an unavailable decoder. Classify by phase. |

## Step 0: capture behavior before changing it

Pin the code fingerprint, clip, real weights, packages, thread settings and devices. Record a CPU baseline with `--max-frames 120`. Instrumentation may observe decisions but must not alter them. Include occlusion, a cut and a shot with at least 16 consecutive frames that actually exercises L3 inference. Check `saliency_actual_forward_calls`, not clip length alone.

| Evidence to capture | Comparison |
| --- | --- |
| CPU golden | Match every crop window, uncompressed output frame hash and non-timing Summary field against the same original baseline after each step. |
| Decision trace | Record `Evidence` at each machine's own decision point, tier, reason, interval, detect/predict, frame index written to the ring and reset events. Replay the original trace in step 3. |

Confirm the baseline is repeatable. Locate the first differing frame, field or event instead of recording a new baseline over a failure. Capture and replay are planned work, not existing CLI options.

## Step 1: separate configuration from runtime state

Freeze `AppConfig` to retain the request. Put the actual FPS, frame counts derived from seconds, resolved devices, selected decoder and processing mode in `RunContext`. Neither the CLI nor the pipeline should mutate the input configuration.

Preserve defaults, explicit overrides and legacy option precedence. Run the same configuration twice and check that the previous run's FPS, devices and fallback do not leak into the next run. Require a matching CPU golden.

## Step 2: limit who can downgrade execution

### Decoder

The current CLI catches five exception types at startup. See [current fallback rules](../README.md#fallback-and-failure-boundaries). The proposed gate accepts only `ImportError` and `DecoderUnavailable`. It returns `DecoderSelection(kind, reason, frame_processing)` for `RunContext`. Only this gate may restart with OpenCV at frame 1. Never replay after processing starts.

| Fault or input | Target outcome |
| --- | --- |
| TorchCodec cannot be imported | Select OpenCV and record `ImportError` in `decoder_fallback_reason`. |
| `RuntimeError` or `OSError` during `_open_decoder()` construction, including `cuda:0` without CUDA | Wrap as `DecoderUnavailable`, preserve the native exception and traceback via `__cause__`, then fall back. |
| Unverified NVDEC or device mismatch in the first batch | The reader explicitly raises `DecoderUnavailable`. Close the reader on fallback and deliver the first frame exactly once. |
| Other first-batch errors, including `TypeError`, `AssertionError` or untranslated `RuntimeError` | Propagate unchanged. Do not misclassify a programming error as an unavailable device. |
| Invalid timestamps, unsupported VFR or decode errors after the first batch | Remain fatal. Keep existing whole-slot gap rules and never switch decoders. |

When requested `tensor` falls back to `reference`, only storage of the decision changes. Check the requested and actual Summary values and the reason field individually.

### Model devices and precision

Resolve YOLO and saliency devices and AMP precision once at startup in `RunContext.devices`. Do not eagerly load DeepGaze to resolve a device. Today a failed CUDA inference can disable FP16. The plan makes the failure fatal instead of changing precision midstream. This needs T4 fault injection, which the CPU golden cannot cover.

List expected differences in advance: startup errors that no longer fall back, exception chains preserving native causes, and fatal AMP failures. Ordinary successful paths must still match the golden. Collectors should read the resolved decisions and retain actual execution evidence.

## Step 3: run two state machines in sequence

Scheduling and tier selection each use a pure transition `step(state, evidence) -> (state', action)`. Keep immutable dataclass state and a table of named predicates. The caller runs inference, updates caches and writes frames.

```mermaid
flowchart TD
  F[Source frame] --> Q{Scene cut?}
  Q -->|Yes| R[Reset tracking, pose, camera and saliency window]
  Q -->|No| S[Schedule and detect or predict]
  R --> S
  S --> P[Observe poses and call tracker.feedback]
  P --> O[Ingest frame into temporal window]
  O --> C[Select L1 / L2 / L3 using tracks, pose and risk]
  C --> A[Select subject and crop]
```

Preserve `tracker.track` → `observe_poses` → `tracker.feedback` → `saliency_helper.process`. Each machine keeps its triggers. They share only the `SceneCut` reset event. A new saliency risk invalidates relevant caches but does not reset scheduling. Introducing that coupling would be a separate change after equivalence passes.

The DeepGaze ring buffer observes every frame independently of tier state. Replay step 0 and require identical decisions per frame. Verify consecutive indices within a scene, a fresh window after each cut and no L3 forward before 16 consecutive source frames are available.

## End of each round: T4 hardware validation

Run the [T4 procedure](t4-validation.md) once per completed round. The TorchCodec CUDA path requires `video_io.decoder_fallback=false`, `cpu_fallback=false`, `cpu_fallback_status_known=true`, an `actual_device` matching the requested CUDA device and `frames_yielded` equal to `frames_processed`. The [collector](../scripts/colab_torchcodec.py) sets `decoder_validation.status` to `nvdec_verified`. It is not a reader field. Also verify NVENC, actual model CUDA devices and real calls.

GPU inference and NVENC need not be bit-identical. T4 cannot replace the CPU golden or decision replay. A previous full run took about 23 minutes, not a time guarantee. Mark unavailable hardware `pending` and uncalled models `not_exercised`.
