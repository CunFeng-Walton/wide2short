# wide2short 開發交接

[使用手冊](../README.zh-TW.md) · [本機測試](new-testing-plan.md) · [T4 驗證](t4-validation.md) · [4K 人像選材與評審](../4K人像測試_PLAN.md) · [歷史報表](#歷史報表索引)

套件為 `auto-vertical-reframe` 0.2.2，開發與驗證使用 Python 3.13+。下文描述 `abc6f15` 的實作。[重構計畫](refactor-plan.md)與 [English plan](refactor-plan.en.md) 是待執行的設計決策，不是現行 API。

## 接手先判斷工作類型

1. 核對目前 checkout、分支、遠端、commit 與未提交差異。保留使用者修改；舊報表的分支、工作目錄與本機檔案位置只適用當次執行。
2. 修正回歸時，先保存完整命令、stdout、stderr、原生 traceback、FFmpeg 訊息與輸入識別，再依[測試指南](new-testing-plan.md)選最小對應檢查。
3. 做結構重構時，先完成[第 0 步基準錄製](refactor-plan.md)。現有單元測試不是逐幀行為基準。
4. 做硬體比較時，記錄實際環境、程式指紋、來源與權重 SHA-256。先跑相符的 180 幀短測和晚段事件，再依 [T4 第 4 節](t4-validation.md#4-最少的短測與長片矩陣)執行長片。沒有相符證據的項目維持 `pending`。

## 從入口追到輸出

| 階段 | 責任與程式入口 |
| --- | --- |
| 解析 | [腳本](../auto_reframe.py)與[模組入口](../reframe/__main__.py)共用 [cli.main](../reframe/cli.py)。`parse_args` 產生 [AppConfig](../reframe/config.py)，`apply_preset` 補預設，[runtime](../reframe/runtime.py) 解析 YOLO 裝置。 |
| 開啟 | [pipeline._open_video_input](../reframe/pipeline.py) 在寫入前預取並驗證首批，成功後把首幀接回迭代器。`_process_video` 仍會寫入實際 FPS 與秒轉幀值；tensor 回退時使用設定副本。 |
| 解碼 | [TorchCodecReader](../reframe/torchcodec_reader.py) 一次持有一批。保留舊 `TensorFrame` 可能連帶保留整批張量。裝置、時間戳和啟動回退規則見[解碼手冊](../README.zh-TW.md#回退與錯誤邊界)。 |
| 追蹤 | [segmentation](../reframe/perception/segmentation.py) 產生 tracks，[pose](../reframe/perception/pose.py) 更新人物觀測。量測來源與時間見 [contracts](../reframe/contracts.py)，可靠度見 [reliability](../reframe/perception/reliability.py)。 |
| 構圖 | [cascade](../reframe/saliency/cascade.py) 接收 tracks 與姿態，選擇層級。管線將局部觀測轉回來源座標，再評分、選角與更新相機。`--precrop` 不裁去渲染原圖。 |
| 寫入 | [frame_pixels](../reframe/frame_pixels.py) 處理像素，[video_io](../reframe/video_io.py) 用 direct 或 lossless 路徑輸出。兩條路徑均以 `apad` 補短音訊、`-shortest` 限制尾端。 |

逐幀順序是 `tracker.track` → `observe_poses` → `tracker.feedback` → `saliency_helper.process`。切鏡時，先結束舊 Segment，再重置 tracker、姿態、相機與顯著性狀態，接著處理新場景首幀。顯著性的新風險不會反向重置 YOLO 排程。

## 不能改掉的時間與品質條件

- 每個來源影格都要輸出一次。跳過的是推論，不是影格。遇到時間格缺口須保留警告並檢查音畫對齊，不能把「數量相同」直接當成「時間完全相同」。
- 分割、姿態與神經快取各自記錄真實量測時間。光流、框映射、預測遮罩不能刷新時間。`--lookahead-seconds` 是速度外推，沒有讀取未來量測；未採用離線雙向插值方案。
- [排程預設表](../README.zh-TW.md#自適應分割)中的 gap 還受 `max(1, floor(seg_max_age × FPS + 1e-9))` 限制。不要先四捨五入 FPS。`--cue-interval 0` 仍受主角優先與 `--cue-top-k` 限制，並非對全體人物推論。
- 軀幹需至少三個可靠肩髖點、兩區皆有、幾何不塌縮，信心至少 `max(0.5, keypoint_conf)`。手腕不可靠不等於姿態失效；可靠的大幅動作仍須阻止延期。
- 候選間隔依序為 1、2、3、4、6 幀。超過 3 幀須有兩次相容的真實姿態及近期穩定遮罩。`balanced` 穩定 0.5 秒才評估 4 幀、1 秒評估 6 幀；`fast` 於 0.5 秒評估 6 幀。弱姿態配可靠遮罩時，兩者最多退守 3 幀；`conservative` 遇當幀真實弱姿態會要求下幀偵測。
- 遮罩只比較面積、質心、頂部摘要；光流以平移為主。遠處已確認的低風險旁人可保留低信任預測，但不可用來延長間隔。新人、靠近、交錯、主角消失或光流失敗仍須重新評估。
- 每幀都先觀測再決定層級。DeepGaze 需要同場景連續 16 幀，不能拿 16 個 YOLO 關鍵幀替代。新風險可撤銷神經快取並越過冷卻，同一持續風險不可每幀重置；輕量方法足夠時仍可停在 L2。
- [DeepGaze 載入器](../reframe/saliency/backends/deepgaze_loader.py) 驗證 checkpoint 與 center bias 的 SHA-256，嚴格載入所需特徵層。省去約 548 MiB 的 ImageNet VGG 下載不代表穩態 forward 加速。[顯著圖快取](../reframe/saliency/cache.py) 限制數值範圍，仍拒絕空、非二維及非有限圖。

## 舊參數遷移

舊旗標在一般 help 隱藏。新參數優先，順序不影響結果。每次命令只印一則合併提示，Summary 的 `legacy_flags` 可追查來源。精確邊界以 [apply_preset](../reframe/config.py) 為準。

| 舊旗標 | 現行入口 | 換算 |
| --- | --- | --- |
| `--motion-response`、`--motion-damping` | `--pan-time` | 沿用原公式，不直接當秒數 |
| `--zoom-response`、`--zoom-damping` | `--zoom-time` | 同樣依兩項換算 |
| `--target-alpha` | `--target-time` | `-(1/30) / log(1 - min(alpha, 0.999))` |
| `--zoom-alpha` | `--zoom-speed` | 乘 30 |
| `--max-step-x`、`--max-step-y` | `--pan-speed-x`、`--pan-speed-y` | 分別乘 30/1920、30/1080 |
| `--max-missed-frames`、`--min-subject-hold-frames` | `--lost-hold-seconds`、`--subject-hold-seconds` | 除以 30 |
| `--saliency-trust-repo` | 移除即可 | 相容接受，已無作用。`--saliency-model` 則已移除，不接受。 |

## 從成片定位問題

先看整片 `Summary.tracking_settings`、`video_io` 和模型實際裝置，再用 [Segment](../reframe/segments.py) 對到原片時間。CLI 的 `--stats-interval` 預設 0，收集器則每 5 秒及切鏡分段。實際偵測間距 `seg_detector_gap_counts` 在 Segment，`seg_interval_counts` 才是排程候選間隔。其餘欄位與計時限制見 [T4 第 7 節](t4-validation.md#7-計時分段與驗收判讀)。

視覺焦點、追蹤 ID 與模型呼叫數是不同指標。歷史 170 秒 3D 素材曾在交錯和暗場丟失 ID，使用者仍確認視覺焦點正確。約 242.62 秒固定鏡頭的 139 次 DeepGaze 呼叫中，有 111 次集中在 205 秒後，部分片段的第二人確實更顯眼。不要為降低計數強行接回舊 ID。

## 歷史報表索引

報表中的路徑與可取得性以當時為準。不要將舊安裝、旗標、快照雜湊或驗證狀態直接套到新 checkout。

| 日期與範圍 | 可查證的內容 |
| --- | --- |
| [2026-10-08 Colab T4](colab-t4-results-2026-10-08.md) | 使用者提供的安裝及 90 幀短測 log |
| [截至 2026-10-10](reports/historical-validation-through-2026-10-10.md) | 早期模型證據、CPU 對照與中斷背景 |
| [2026-10-12 本機驗證](reports/implementation-validation-2026-10-12.md) | 方案 B、CPU tensor、載入器與權重來源 |
| [2026-10-13 前置清查](reports/t4-2026-10-13-5534958.md) | `5534958` 本機結果與缺口，非 GPU 通過報告 |
| [2026-10-13 T4 實測](reports/t4-2026-10-13-gpu-verified.md) | `3079cd0d9549` 的 180 幀與 1,200 幀實測，非 170 秒長片 |
| [2026-10-13 4K 人像](reports/youtube-validation-2026-10-13-3079cd0d9549.md) | 同快照的候選、人工校準與批次結果 |

`3079cd0d9549` 含未提交優化，不能只用 `5534958` 重建。[歷史 manifest](../snapshot-manifest.json) 記錄原雜湊；交接時本機 `reframe-snapshot-3079cd0d9549.tar.gz` 已缺失。需從原持久儲存取回並驗證，不可用新 archive 覆蓋。

### 報表後的相容性紀錄

- Colab 曾在 Python 3.13.15、PyTorch 2.11.0+cu130、T4 回報 `output_dtype` 建構錯誤，未提供 TorchCodec 版號。0.2.2 移除該參數，仍檢查 RGB uint8 NCHW、裝置、時間戳及 fallback。更新後的 metadata 安裝方式見[快速開始](../README.zh-TW.md#快速開始)。
- 當時本機為 Python 3.13.5、PyTorch 2.14.1+cpu、TorchCodec 0.17.0+cpu。初次回歸共 374 項，364 通過、10 跳過；預設切換後共 380 項，370 通過、10 跳過。這些是歷史數字，不是目前的測試總數。
- 當時 30 FPS、11 幀真實影片按序解碼，RGB 正確，3 批、最大 4 幀。CPU TorchCodec、注入匯入失敗、注入 tensor 啟動失敗與顯式 OpenCV 各輸出 11 幀。無 CUDA 時預設 `cuda:0` 觸發原生 `RuntimeError`，回退後輸出 7/7 幀。這組端到端檢查替換了感知輸出，不能證明真模型或 GPU 執行。
- 後續 `ced691c` 的單片 T4 紀錄為 Python 3.13.16、PyTorch 2.14.1+cu130、TorchCodec 0.17.0+cu130、Tesla T4、driver 580.82.07。`墨迹.mp4` 依標頭 60 FPS 輸出 9,516 幀，`gap_count=1`。此為單次執行紀錄，成片未取回，沒有可供複驗的完整報表，不代替現版硬體矩陣。

新結果另存 `docs/reports/t4-YYYY-MM-DD-<short-sha>.md` 及小型 JSON／CSV。影片、權重、大型 log 和 ZIP 放在持久儲存，記錄位置、雜湊及可取得性，勿提交憑證。停止前核對成片與備份，列出未完成項目和下一條命令。
