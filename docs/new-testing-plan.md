# 測試指南：從本機回歸到實機驗收

[安裝](../README.zh-TW.md#快速開始) · [開發交接](agent-handoff.md) · [重構等價驗證](refactor-plan.md) · [T4 規格](t4-validation.md) · [4K 人像評審](../4K人像測試_PLAN.md)

先選要證明的行為。CLI 能解析參數、模型確實執行、成片品質合格是三種不同結論。舊版測試數與耗時不能當成這次的通過門檻。

| 層級 | 要回答的問題 | 執行位置與完成條件 |
| --- | --- | --- |
| 0 環境 | 能啟動所需的套件與編碼器嗎？ | 目標直譯器與 FFmpeg 可用，記下實際建置與診斷結果。 |
| 1 行為 | 哪個模組的規則改變了？ | 先跑受影響模組和呼叫端測試，記錄跳過原因。 |
| 2 資料流 | 順序、色彩、座標或時間有偏差嗎？ | 檢查實際 EOF、餘批和張量路徑。需要 CUDA 的項目必須在 CUDA 上驗證。 |
| 3 事件 | 錯誤能在短片重現嗎？ | 保留滿足觸發條件的前導和尾端，核對成片、日誌和事件時間。 |
| 4 長片 | 硬體、視覺品質和資源是否全程穩定？ | 完成相符短測後，依 [T4 驗收清單](t4-validation.md#6-每階段驗證責任)逐項記錄。 |

## 0. 確認執行環境

安裝依賴後，在專案根目錄執行。使用 Python 3.13 或更新版本，記下實際版本。

```bash
python3 --version
ffmpeg -version
ffprobe -version
python3 -m reframe --help
python3 -m reframe --diagnose-env --device cpu --video-encoder libx264
```

`--help` 不載入模型。`--diagnose-env` 檢查套件、系統工具與指定編碼器，不讀來源、不做真實模型推論，也不能證明 NVDEC 可用。只有 CPU 的主機可能沒有 `nvidia-smi`。若工作依賴 TorchCodec，再以同一個直譯器執行 `python3 -c 'from torchcodec.decoders import VideoDecoder'` 排查原生函式庫載入錯誤。

## 1. 按改動選測試

以下列出 [tests 目錄](../tests)內的測試模組。以解碼為例：

```bash
python3 -m unittest discover -s tests -p 'test_decoder*.py' -v
python3 -m unittest discover -s tests -p 'test_torchcodec_reader.py' -v
```

| 改動 | 對應測試 | 觀察點 |
| --- | --- | --- |
| CLI、預設與遷移 | `test_tracking_profiles.py`、`test_decoder_config.py`、`test_adaptive_config.py` | 旗標順序、明確覆寫、錯誤參數與舊指令換算 |
| 解碼與回退 | `test_torchcodec_reader.py`、`test_decoder_fallback.py` | 首幀只交付一次、時間戳、實際裝置、中途錯誤不重播、資源釋放 |
| 像素與座標 | `test_frame_pixels.py`、`test_precrop.py`、`test_tensor_yolo.py` | RGB/BGR、縮放、letterbox、ROI 還原與快取 |
| 排程與姿態 | `test_adaptive_segmentation.py`、`test_balanced_segmentation.py`、`test_primary_skip_policy.py`、`test_pose_reliability.py` | 光流失敗、量測時效、肩髖可靠度與交錯 |
| 構圖與顯著性 | `test_saliency_cascade.py`、`test_saliency_contracts.py`、`test_deepgaze_tensor.py`、`test_lean_deepgaze.py` | 狀態重置、窗口順序、快取、模型載入與推論次數 |
| 輸出與統計 | `test_audio_duration.py`、`test_runtime_diagnostics.py`、`test_segments.py` | 短音訊補靜音、原生錯誤、分段與整片統計 |
| 收集器 | `test_benchmark_colab.py`、`test_colab_torchcodec.py`、`test_youtube_validation.py` | 裝置驗收、輸出身分、重用與失敗證據 |

需要完整 `tests/` 回歸時執行 `python3 -m unittest discover -s tests -v`。分列總數、通過、失敗、錯誤與跳過。根目錄的 `test_security.py`、`test_security_reframe.py`、`test_torch_load.py` 不在此命令範圍；它們仍檢查舊 Hub 載入方式或舊檔案位置。現行權重驗證以 [deepgaze_loader.py](../reframe/saliency/backends/deepgaze_loader.py) 與 [test_lean_deepgaze.py](../tests/test_lean_deepgaze.py) 為準。

### 真實模型與選用依賴

- `REFRAME_MODEL_DIR` 指向含 `yolo26n-seg.pt` 和 `yolo26n-pose.pt` 的目錄。
- `DEEPGAZE_REFERENCE_REPO` 指向已展開、通過檔案雜湊檢查的 upstream `7beab05d96a36eb7b343995a10d5e91d46e52ddf`。`TORCH_HOME` 指向權重快取。只有冷啟動測試另用空目錄，不清空既有快取。
- 上述兩組真權重對照使用 CPU。沒有 TorchCodec、FFmpeg、CUDA、權重或參考檔時，部分測試會跳過；不得把跳過列為該路徑已驗證。

## 2. 核對解碼與張量

用可完整解碼的短 MP4 分別以 batch 1、4、8 讀至 EOF，核對順序、首尾、色彩和輸出幀數。實際 181 幀的來源可測 batch 4 的不足尾批；在長影片設 `--max-frames 181` 則是提早停止，`frames_decoded` 可能大於 `frames_yielded`。

比較 `source_fps` 與 `video_io.metadata_fps` 時，先查 `fps_source` 和 `pts_offset_frames`。以 60 FPS 為例，缺一個整格會使後續畫面相對來源提早約 16.7 毫秒；不要用放寬容差掩蓋偏移。[時間戳規則](../README.zh-TW.md#回退與錯誤邊界)僅適用 TorchCodec，OpenCV 成功不能反證來源是 CFR。

CUDA 像素測試要求 uint8 最大誤差不超過 1，4K sampled resize 的峰值增量低於原生方法一半。另檢查環形窗口跨界、切鏡重置、非同步複製同步點。這些測試不能單獨證明端到端加速。

## 3. 重現事件並檢查成片

以[CPU 短測](../example.md#cpu-only)或[除錯預覽](../example.md#debug-preview-and-bounded-validation)起步。分別準備交錯與遮擋、突然加速與切鏡、非整秒音訊尾端等事件。晚段問題要保留事件前導，記錄片段對應的原片時間；只看開頭 180 幀無法驗證第 205 秒的問題。

```bash
ffprobe -v error -count_frames -show_streams -show_format -of json preview.mp4
```

- 比對來源與成片的 `nb_read_frames`、幀率、首尾畫面及 `Summary.frames_processed`。完整輸出須保留所有來源影格；短測取實際來源幀數與上限的較小者。
- 有音訊時，比較各串流的起點加時長，終點差絕對值上限為 `max(0.1 秒, 2/FPS)`。檢查最後一秒的畫面和聲音，無聲來源應維持無聲。舊版[音訊 notebook](../notebooks/colab-audio-tail.ipynb)保存當時輸出和修補程序，不是目前的安裝流程。
- `--stats-interval 5` 可產生每五秒及切鏡的 Segment。比對時間相同的片段，分開判斷裁切品質、主角 ID、模型呼叫及耗時。需要逐幀等價時，依[重構計畫](refactor-plan.md)另錄基準。

## 4. 移交硬體驗收

一般 GPU 對照走 [T4 收集器](t4-validation.md)。資料流比較固定排程和精度；排程比較固定 stage2，不加 `--seg-max-gap 1`。全畫面 4K 片段另走[人像評審流程](../4K人像測試_PLAN.md)，不用它替代長片追蹤連續性。

失敗時保留輸入雜湊、實際命令、原生 traceback、成片、Summary 和 Segment。OOM 另記 `video_io.pixel_metrics`、`cuda_allocator_peak` 與外部顯存採樣。修正後只重跑受影響的檢查；比對新舊結果前先核對版本和有效設定。
