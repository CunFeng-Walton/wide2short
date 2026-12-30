# 重構計畫：設定、解碼回退與逐幀決策

[English](refactor-plan.en.md) · [現行實作](agent-handoff.md) · [本機測試](new-testing-plan.md) · [T4 驗證](t4-validation.md)

**狀態：設計已選定，尚未實作。** 決策日期 2026-11-09，基準 `abc6f15`。先錄製現行行為，再拆分責任。只有第 2 步列出的錯誤處理政策允許改變外部行為。

## 先找出耦合點

| 基準觀察 | 設計影響 |
| --- | --- |
| [auto_reframe.py](../auto_reframe.py) 6 行，[__main__.py](../reframe/__main__.py) 4 行，均呼叫 [cli.main](../reframe/cli.py)。 | 保留兩個薄入口，不拆出第二套參數解析。 |
| [pipeline._process_video](../reframe/pipeline.py) 有 645 行、70 個 `if`，會寫入 `args.runtime_fps`、`args.max_missed_frames`，回退時呼叫 `replace(args, frame_processing=...)`。 | 將使用者要求與執行結果分開，光移動 argparse 無法解決。 |
| [segmentation](../reframe/perception/segmentation.py) 有 734 行、129 個 `if`，5 處賦值給 `_interval`。[cascade](../reframe/saliency/cascade.py) 有 485 行、77 個 `if`。 | 集中排程和層級各自的轉移條件，不將兩者合成同一狀態空間。 |
| 本機 PyTorch 2.14.1+cpu、TorchCodec 0.17.0+cpu 建構 `cuda:0` 時曾回報 `RuntimeError: Unsupported device: cuda:0`。 | 不能只靠 `RuntimeError` 或錯誤字串判定解碼器不可用，還須看失敗階段。 |

## 第 0 步：在改變行為前錄製基準

固定原始碼指紋、素材、真權重、套件、執行緒與裝置設定。先在 CPU 以 `--max-frames 120` 取得基準，只加觀測，不改決策。選有遮擋和切鏡的片段，且至少有一個鏡頭連續 16 幀以上、實際觸發 L3 神經推論。用 `saliency_actual_forward_calls` 確認，單看長度不夠。

| 要保存的證據 | 比對方式 |
| --- | --- |
| CPU golden | 每幀裁切框、未壓縮輸出影格的雜湊、Summary 非計時欄位逐一相同。每步都與同一份原始基準比較。 |
| 決策紀錄 | 分別保存兩台機器在各自決策點收到的 `Evidence`、tier、reason、interval、detect/predict、ring 寫入的 frame index 和重置事件。第 3 步使用原紀錄重播。 |

先驗證基準可重現。差異要能定位到第一個不同的影格、欄位或事件，不以重錄新基準掩蓋失敗。這些錄製與重播能力是待建工作，不是現有 CLI 選項。

## 第 1 步：分離設定與執行狀態

將 `AppConfig` 改為 frozen，保留使用者要求。實際 FPS、秒數換算的幀數、解析後的裝置、實際 decoder 與處理模式放進 `RunContext`。CLI 與管線都不再修改傳入設定。

驗收時保留預設、明確覆寫及舊旗標優先序。用同一份設定重複執行，確認前一次的實際 FPS、裝置和降級結果不會帶到下一次。CPU golden 必須相符。

## 第 2 步：限定降級責任

### 解碼器

現行 CLI 在啟動時捕捉五類例外，詳見[目前回退邊界](../README.zh-TW.md#回退與錯誤邊界)。目標是只讓 `ImportError` 與 `DecoderUnavailable` 觸發啟動回退。閘門回傳 `DecoderSelection(kind, reason, frame_processing)`，交給 `RunContext`。只有選擇閘門能從第 1 幀改走 OpenCV，處理開始後不得重播。

| 故障注入或輸入 | 目標結果 |
| --- | --- |
| 無法匯入 TorchCodec | 改用 OpenCV，`decoder_fallback_reason` 記錄 `ImportError`。 |
| `_open_decoder()` 建構時發生 `RuntimeError` 或 `OSError`，包括無 CUDA 卻要求 `cuda:0` | 包成 `DecoderUnavailable`，以 `__cause__` 保留原生例外和 traceback，再回退。 |
| 首批 NVDEC 無法驗證或裝置不符 | reader 主動拋 `DecoderUnavailable`。回退時關閉 reader，首幀不重複、不遺失。 |
| 首批其他錯誤，包括 `TypeError`、`AssertionError` 或未翻譯的 `RuntimeError` | 原樣中止，不再將程式錯誤視為裝置不可用。 |
| 無效時間戳、不可接受的 VFR、首批之後的解碼錯誤 | 維持中止，不切換 decoder。保留現行整幀缺口規則。 |

要求 `tensor` 卻回退為 `reference` 時，變更的是資料存放位置，不是外部結果。逐欄核對 Summary 的要求、實際值與原因。

### 模型裝置與精度

啟動時一次解析 YOLO、顯著性裝置與 AMP 精度，存入 `RunContext.devices`。不為解析裝置而提早載入 DeepGaze。現行 CUDA 推論失敗可能關閉 FP16；計畫改為中止，不在執行中降級。此項需 T4 故障注入，CPU golden 無法覆蓋。

先列出預期差異：不再回退的啟動錯誤、保留原始原因的例外鏈、AMP 失敗中止。一般成功路徑仍須通過 golden。收集器讀取已解析的決策，也須保留實際執行證據。

## 第 3 步：依序執行兩台狀態機

排程器與層級選擇器各有純轉移 `step(state, evidence) -> (state', action)`。狀態使用不可變 dataclass，條件集中為具名判斷表。外層執行推論、快取更新及影格寫入。

```mermaid
flowchart TD
  F[來源影格] --> Q{切鏡？}
  Q -->|是| R[重置追蹤、姿態、相機與顯著性窗口]
  Q -->|否| S[排程決策與偵測或預測]
  R --> S
  S --> P[姿態觀測與 tracker.feedback]
  P --> O[寫入連續影格窗口]
  O --> C[依 tracks、姿態與風險選擇 L1 / L2 / L3]
  C --> A[選角與裁切]
```

保持 `tracker.track` → `observe_poses` → `tracker.feedback` → `saliency_helper.process` 的依賴。兩台機器各自保留既有觸發條件，只共用 `SceneCut` 重置事件。顯著性的新風險撤銷相關快取，不重置排程器。若要新增這項耦合，須在等價驗收後另案處理。

DeepGaze ring buffer 是逐幀觀測者，不是層級狀態。重播第 0 步紀錄，逐幀決策須完全相同。另驗證每個場景內寫入索引連續，切鏡後重新累積，只有湊滿 16 個連續來源影格才允許 L3 forward。

## 每輪結束：T4 硬體驗收

依 [T4 規格](t4-validation.md)跑一次該輪的硬體驗收。TorchCodec CUDA 路徑要求 `video_io.decoder_fallback=false`、`cpu_fallback=false`、`cpu_fallback_status_known=true`，`actual_device` 與指定 CUDA 裝置一致，`frames_yielded` 等於 `frames_processed`。`decoder_validation.status` 的 `nvdec_verified` 由[收集器](../scripts/colab_torchcodec.py)產生，不是 reader 欄位。另核對 NVENC、模型實際 CUDA 裝置與真實呼叫數。

GPU 推論與 NVENC 不保證位元相同，T4 不取代 CPU golden 或決策重播。過去一支全片約 23 分鐘，不是時間保證。無配額時標 `pending`，沒有呼叫的模型標 `not_exercised`。
