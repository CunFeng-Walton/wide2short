# wide2short

[English](README.md) · [指令範例](example.md) · [開發交接](docs/agent-handoff.md)

將橫向影片轉成直式 MP4。預設跟隨人物，以來源幀率輸出 1080×1920。分割模型可以跳幀推論，但每個來源影格仍會送到寫入器。音訊較短時，FFmpeg 在尾端補靜音，避免截掉畫面。

## 快速開始

在專案根目錄使用獨立的 **Python 3.13+** 環境。確認 `PATH` 能找到 `ffmpeg`，另備 `ffprobe` 檢查成片。

```bash
python3 -m pip install -e .
python3 -m reframe input.mp4 output.mp4
```

輸入、輸出與除錯預覽須使用不同路徑。首次執行可能下載模型權重。若主機只有 CPU，可用 [CPU 指令](example.md#cpu-only) 略過預設的 CUDA 解碼探測。

套件名稱為 `auto-vertical-reframe`，版本 0.2.2。安裝後，`auto-reframe`、`auto_reframe.py` 與 `python3 -m reframe` 使用同一套 CLI。執行 `python3 -m reframe --help` 查看公開選項，或用 `python3 -m reframe --diagnose-env` 檢查環境。更新原始碼後，僅在依賴已滿足時以 `python3 -m pip install --no-deps -e .` 更新套件資訊。

### Colab 安裝

在新的執行階段，把下列路徑改成實際專案位置：

```python
!python3 -u /content/wide2short/install_colab.py
```

[安裝器](install_colab.py) 會移除 MediaPipe 與兩個舊模型快取，以 `opencv-python` 取代互相覆寫的 OpenCV 套件，保留既有 PyTorch 與 TorchVision 建置。它在新程序檢查匯入並回報 CUDA 狀態。若先前已匯入受影響的套件，請重啟核心。安裝採 editable 模式，請保留專案目錄。

TorchCodec 為選用套件，**[requirements.txt](requirements.txt) 不會安裝它**。使用 NVDEC 前，須依實際 Python、PyTorch 及 CUDA 建置選擇相容 wheel，並提供可載入的 FFmpeg 共享函式庫。能執行 `ffmpeg` 不代表函式庫可用。詳見 [T4 安裝與驗證](docs/t4-validation.md)。

## 選擇構圖方式

| 目標 | 選項 | 效果與限制 |
| --- | --- | --- |
| 指定追蹤對象 | `--preset` | 預設 `talking_head` 只追蹤人物。`sports`、`pets`、`cars` 改變類別與相機限制。可用 `--classes` 覆寫類別。 |
| 跟隨最初的主角 | `--lock-first-subject` | 切鏡後會重新評估。切鏡或長時間遮擋後，不保證沿用原追蹤 ID。 |
| 讓兩人同時入鏡 | `--two-person-framing` | [雙人訪談範例](example.md#two-person-podcast) 示範切換門檻與停留時間。 |
| 減少小幅移動 | `--dead-zone`、`--pan-time` | 平移死區以裁切寬高的比例表示，所有預設皆為 `0`。變焦另有死區。 |
| 停止變焦 | `--fixed-zoom` | 指定值須落在預設的縮放範圍內。見[固定縮放範例](example.md#fixed-zoom-and-initial-subject)。 |
| 調整輸出 | `--output-width`、`--output-height`、`--video-encoder`、`--crf`、`--audio-bitrate` | 寬高須為至少 64 的偶數。編碼預設 `auto`，加上 `--post-restore` 才啟用降噪與銳化。 |

### `--precrop`：推論區域

只在主角活動範圍已知時使用 `--precrop`。偵測、姿態與顯著性都限制在指定區域，主角離開也不會往外搜尋。成片從完整原圖裁切，因此畫面可以超出推論區域。模型仍會縮放輸入，寬度減半不保證運算量減半。

| 選項 | 水平範圍，保留全高 | 3840×2160 的 x 邊界 |
| --- | --- | --- |
| 省略 | 0–100% | 0–3840 |
| `left` | 0–50% | 0–1920 |
| `middle` | 25–75% | 960–2880 |
| `right` | 50–100% | 1920–3840 |

## 解碼與影像處理

解碼、模型推論與編碼各自選擇裝置。`--device 0` 只為 YOLO 指定第 0 張 GPU，不會套用到所有階段。見[解碼指令](example.md#decoder-and-processing-modes)。

| 路徑 | 選項 | 處理方式 |
| --- | --- | --- |
| 預設 | `--video-decoder torchcodec --decode-device cuda:0` | 順序解碼，每批 4 幀，`--decode-batch-size` 可設 1 至 8。`--frame-processing reference` 使用 NumPy 影像。 |
| Tensor | `--frame-processing tensor` | 需要 TorchCodec、PyTorch `.pt` YOLO 權重與 ByteTrack。前處理、DeepGaze 小圖窗口、裁切與縮放都使用張量。 |
| OpenCV | `--video-decoder opencv` | 略過 TorchCodec。須搭配 `reference`，不可直接指定 `tensor`。 |

### 回退與錯誤邊界

- 匯入、建構或首批驗證時，若發生 `ImportError`、`OSError`、`RuntimeError`、`TypeError` 或 `AssertionError`，會記錄警告與原生 traceback，改用 OpenCV 從第 1 幀開始。`tensor` 會降為 `reference`，模型不會因此改到 CPU。
- `ValueError` 或首批通過後的解碼錯誤會中止處理，不從頭重播。
- TorchCodec 優先用容器標頭幀率檢查顯示時間戳，缺少時才用內容平均值。允許 1 毫秒捨入誤差；若向前跳過 1 至 4 個完整幀間隔，會警告並繼續，整片累計最多 10 個。系統不補幀，後續畫面會比來源時間戳提早出現。其他不連續或偏離時間格線的 VFR 會中止。OpenCV 採回報幀率，不做這項逐幀檢查。

### 判讀 Summary

保留 stderr、stdout 與 FFmpeg 診斷。成片成功不代表有用到硬體解碼，請先看 `Summary.video_io`。

| 問題 | 欄位 |
| --- | --- |
| 路徑是否改變？ | 比對 `requested_decoder`、`requested_frame_processing` 和實際的 `decoder`、`frame_processing`，查看 `decoder_fallback` 與 `decoder_fallback_reason`。 |
| TorchCodec 有用 NVDEC 嗎？ | `actual_device` 須符合指定的 CUDA 裝置，`cpu_fallback_status_known` 為 true，`cpu_fallback` 為 false。原生 CPU 回退與改用 OpenCV 是兩件事。 |
| 為何幀率不同？ | TorchCodec 回報 `fps_source`、`source_fps`、`metadata_fps`、`gap_count` 和 `pts_offset_frames`。後兩者計算缺少的時間格數，不是事件次數。 |

輸出檢查則看頂層 `frames_processed` 是否符合預期幀數，並比對 `video_encoder_actual` 與 `video_encoder_requested`。若畫面跟錯人，先[輸出除錯預覽](example.md#debug-preview-and-bounded-validation)。

## 調整追蹤與推論

### 姿態與主角構圖

YOLO26 分割與 ByteTrack 提供追蹤結果。姿態模型從鼻、眼、耳關鍵點估算頭部位置，並未另用人臉偵測器。臉部被遮擋時，若至少三個可靠關鍵點同時涵蓋肩、髖，可用來判斷軀幹幾何。姿態不足時仍可使用人體框與遮罩。

| 選項 | 預設與用途 |
| --- | --- |
| `--seg-model`、`--pose-model` | `yolo26n-seg.pt`、`yolo26n-pose.pt`。本機姿態權重須為 COCO-17 人物 `.pt` 模型。 |
| `--device`、`--pose-batch-size` | YOLO 預設 `auto`，每批最多 `4` 個人物區域。 |
| `--pose-imgsz`、`--pose-conf`、`--keypoint-conf` | `640`、`0.25`、`0.35`。影像尺寸須為 32 的正整數倍；兩個信心門檻分別用於人物框與單一關鍵點。 |

### 自適應分割

`--tracking-profile` 控制模型執行頻率，與主體預設分開。明確指定的選項優先於排程預設，不受參數順序影響。

| 排程 | `--seg-max-gap` 幀 | `--seg-max-age` 秒 | `--cue-interval` 秒 | `--pose-max-age` 秒 |
| --- | ---: | ---: | ---: | ---: |
| `conservative` | 3 | 0.1 | 0.2 | 0.2 |
| `balanced`（預設） | 6 | 0.1 | 0.2 | 0.35 |
| `fast` | 6 | 0.1 | 0.25 | 0.4 |

表中間隔是上限。以 0.1 秒計，`balanced` 在 30、60 FPS 最多間隔 3、6 幀，在 29.97、59.94 FPS 則為 2、5 幀。姿態與遮罩穩定才可能延長到 3 幀以上。光流校正中間幀；切鏡、交錯、主角遺失或光流失敗可提前觸發偵測。

- `--seg-max-gap 1` 要求逐幀分割。另設 `--pose-max-age 0` 才會停用跨幀姿態快取。姿態軟更新可延至硬期限。
- `--seg-skip-policy primary` 降低遠處低風險旁人的權重，`all` 要求所有追蹤對象穩定。縮圖預設為 `--seg-thumbnail-mode lazy` 與 `--seg-thumbnail-method gray-area`。

### 三級構圖與 DeepGaze MR

L1 依穩定姿態和遮罩構圖。L2 使用低解析度頻譜殘差與運動資訊。焦點不明確時，L3 可呼叫 DeepGaze MR。時序窗口接收 **16 個連續來源影格**，包含未執行 YOLO 的影格，切鏡時重置。穩定片段可能完全不載入模型，L3 也可能沿用快取。真實推論次數看 `saliency_actual_forward_calls`。

`--saliency-device auto`、`--saliency-max-side 384`、`--saliency-interval 3` 分別控制裝置、解析度與更新間隔。CUDA 預設使用 FP16 autocast，`--no-saliency-amp` 改用 FP32。推論失敗時可能停用 autocast 並改用輕量方法，與解碼回退無關。

## 開發與驗證

| 工作 | 入口 |
| --- | --- |
| 執行本機檢查或排查回歸 | [測試指南](docs/new-testing-plan.md) |
| 查閱現行行為與歷史證據 | [交接與報表索引](docs/agent-handoff.md) |
| 審閱尚未實作的變更 | [重構計畫](docs/refactor-plan.md) |
| 驗證 T4 上的 NVDEC、NVENC 與 CUDA | [T4 操作規格](docs/t4-validation.md) · [Notebook](notebooks/colab-torchcodec.ipynb) |
| 審核 4K 人像片段 | [選材與校準](4K人像測試_PLAN.md) · [Notebook](notebooks/colab-youtube-validation.ipynb) |

歷史報表只適用於記錄的快照。本機 CPU 通過、CUDA 測試跳過、模型零呼叫，均不能證明現版 GPU 路徑已驗證。

## 來源與授權

由 AI 建構與維護。衍生自 [KazKozDev/auto-vertical-reframe](https://github.com/KazKozDev/auto-vertical-reframe)。採 [MIT 授權](LICENSE)。
