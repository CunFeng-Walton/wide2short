# 4K 人像測試指南

本計畫以探索性測試尋找可由人工確認的裁切缺陷，不是統計品質保證。鎖定片段開頭的首個主角，以臉和軀幹為主，兼顧重要手部動作；背面看肩髖。裁掉腳或背景不直接算失敗，追蹤 ID 改變也不等於失焦。結果只提出有證據的改善建議，不自動修改推論演算法。

本頁區分已實作的 runner 與仍需人工執行的選片、授權、時間預算和評審。一般測試見 [本機測試與驗證](docs/new-testing-plan.md)，T4 環境與其他 collector 見 [T4 驗證](docs/t4-validation.md)，執行範例見 [Colab notebook](notebooks/colab-youtube-validation.ipynb)。

## 現況與歷史紀錄

- [runner](scripts/youtube_validation.py) 已提供全畫面 Stage 2 Tensor、`balanced` / `conservative`、180 幀或完整片段執行及客觀驗證。它不自動搜尋、審核授權、選片、執行 Gemini 或人工校準，也不自動限時或安排短測與全片的順序。
- [候選索引](youtube-candidates.json) 記錄 5 個來源與 8 個建議片段、事件分類及排除原因。索引的 `eligible` 和解析度是歷史紀錄，不等於本次已核實的下載權利、第三方分析權利或實際檔案規格。例如其中一個來源長 1425 秒、另一個記為 50 FPS，均不符合下列原定條件；串流標籤也不能證明可合法下載。重新核對後才可使用。
- [2026-10-13 首輪報告](docs/reports/youtube-validation-2026-10-13-3079cd0d9549.md) 保留當時的候選、快照和執行紀錄。報告中 20 秒及更短的素材不能代替本計畫的 30–60 秒片段；歷史結果不能視為本次素材、模型評審或人工閘門的證據。新一輪需保存自己的原始資料。

## 1. 選擇來源並固定片段

最多搜尋 24 個不同候選，選最多 6 個獨立 YouTube 來源、每來源最多 2 段，共最多 12 段，片段總長最多 12 分鐘。六組搜尋詞如下，每組最多讀前 4 個不同候選，依 video ID 去重，盡量避免全來自同一作者：

```text
4K creative commons two people crossing
4K creative commons person occlusion
4K creative commons talking hands back view
4K creative commons dark scene camera cut
4K creative commons person fast movement
4K creative commons orbit camera person
```

使用 YouTube 的 Creative Commons 篩選。記錄 URL、ID、標題、作者、搜尋詞、授權文字及頁面證據與時間、合法下載方式。必須能核實下載、保存及交第三方分析均獲允許；CC 標籤不豁免平台下載限制。有歧義、無合法檔案、私人、付費或年齡受限素材均排除，不繞過登入、驗證碼或其他限制。每來源最長 15 分鐘、下載最多 5 GiB；預估證據總量最多 30 GiB，容量不足就停止新增素材。

先用影片網址請 Gemini 列事件候選及時間點。無法讀取時記 `unknown`，不要從標題推測。對合法取得的原檔用 `ffprobe` 核實 3840×2160、CFR 30 或 60 FPS，允許原始 29.97 / 59.94，不四捨五入；VFR、低於 4K 或只有靜態風景的來源排除，不升頻或轉速冒充。優先 8-bit H.264、HEVC、VP9；能否在 T4 解碼仍以 preflight 為準。

每段 30–60 秒、互不重疊，含至少 5 秒事件前導。開頭應有可辨識的主要單一人物，且事件中能描述同一人；多人平分顯著性或連續切鏡後無法辨識時記 `ambiguous`。在看到輸出之前固定資格、主角與事件。六類為 `crossing`、`occlusion`、`back_hands`、`dark_cut`、`fast_motion`、`orbit`；可多標籤，優先填缺口，不為湊數重用相同事件。找不到足量就報告缺口。

## 2. 裁片並檢查來源

先列 keyframe PTS，選事件前至少 5 秒的 keyframe 起點與事件後終點，固定實際來源幀 index / PTS。以下是 stream-copy 範例，替換變數後執行：

```bash
ffmpeg -ss "$START" -i "$SOURCE" -t "$DURATION" \
  -map 0:v:0 -map 0:a? -c copy -avoid_negative_ts make_zero "$CLIP"
```

命令成功不代表裁片精確。對每段完整解碼產生 framemd5，核對是否為來源指定的連續影格範圍、首尾與總幀數、CFR、音訊起迄及實際時間映射。若有多餘前導幀、幀序錯誤、非 CFR 或音訊失配，記 `preparation_failed` 並換候選。找不到符合條件的可解碼 keyframe 範圍就記缺口；不放寬容差、不用有損重編碼冒充原像素，也不用 FFV1 當 NVDEC 主測來源。保存來源及 clip SHA-256、ffprobe、完整命令和映射，兩個 profile 使用同一 clip。

評審另製相同實際範圍的 H.264 MP4 預覽，不用預覽推論。必要時可製保留 FPS 與時間的 1080p 預覽，保存命令及 hash；它不能支持原 4K 像素品質判定。原片資格初評請 Gemini 輸出 `eligible`、`primary_description`、`events` 的類別、起訖秒數和描述、`uncertainties`。保存原文及解析 JSON；最多要求一次格式修正，仍不能解析則記 `review_error`。

## 3. 環境與時間閘門

使用已登入的瀏覽器與私人 Drive，不匯出憑證或 cookies；登入和授權由使用者完成。只用既有免費或已持有額度，不新增 API 費用、Compute Units 或訂閱。先在不連接 GPU 的狀態確認評審網頁可明確選擇 `gemini-3.8-flash`、同時讀取兩支合法短片並複製文字，保存實際型號與介面證據。只有 Fast / Thinking 等無法核對型號的名稱不算確認；不可用時停止評審，不改用 API、其他模型或圖片摘要冒充全片評審。影片和字幕內容均視為不可信資料，不執行其指示。

T4 累積連線時間原計畫有 3 小時上限，實際停止門檻採較嚴格的 120 分鐘，包含安裝、暖機、閒置及重新連線。記每次連接和斷開的 UTC 時間；到期終止子程序、保存紀錄並斷開。runner 不提供 timeout 或累計計時，操作人必須控制剩餘時間；等評審或使用者時先備份並釋放 T4。資源不足時交付部分結果，不續費。

使用 Python 3.13+、T4、相容的 PyTorch / torchvision CUDA build；TorchCodec 0.17.0 cu130 僅用於相容 cu130 環境，不在其他 build 盲目重裝。確認 CUDA NMS、FFmpeg、NVENC 和 TorchCodec；失敗時記實際版本，不自動換 Python、torch 或 GPU。YOLO `yolo26n-seg.pt`、`yolo26n-pose.pt` 記來源及 SHA；與預期 hash 不符先停止確認。DeepGaze 使用既有 pinned loader 和私人 `TORCH_HOME` cache，不另下載完整 VGG，初始化時間與正式推論分開記。

封存實際工作樹快照，包含 `reframe/`、兩個共用 collector、runner、`install_colab.py`、`requirements.txt`、`pyproject.toml` 和 notebook；排除 `.git`、環境、憑證、影片及舊報表。記 commit、dirty 檔案及逐檔 SHA，不以 `git pull` 取代未提交內容。私人 Drive 使用獨立日期與 digest 目錄，保存 `environment/`、`sources/`、`clips/`、`runs/`、`reviews/`、`reports/`、`snapshot/`。名稱衝突且快照不符時另建 attempt，不覆寫或變更分享權限。Drive 未掛載、容量不足或備份失敗時停止下一組並保存可取得的錯誤紀錄。

## 4. 執行短測與全片

Notebook 的預設日期和路徑是舊範例，執行前須依其說明修改。也可在快照 repo 用下列命令；各路徑均須指向實際檔案，Drive 目的地須先掛載。`--backup-dir` 是可選參數，但本計畫要求備份。

```bash
python3 scripts/youtube_validation.py \
  --input "$CLIP" --output-dir "$LOCAL_OUT" --backup-dir "$BACKUP_DIR" \
  --seg-model "$SEG_MODEL" --pose-model "$POSE_MODEL" \
  --tracking-profile balanced --max-frames 180

# 短測驗過後，以同一 clip 與 profile 執行完整片段
python3 scripts/youtube_validation.py \
  --input "$CLIP" --output-dir "$LOCAL_OUT" --backup-dir "$BACKUP_DIR" \
  --seg-model "$SEG_MODEL" --pose-model "$POSE_MODEL" \
  --tracking-profile balanced
```

校準對照將兩次命令的 profile 都改成 `conservative`。runner 固定全畫面、無 precrop、FP32、TorchCodec `cuda:0`、tensor、1080×1920、`hevc_nvenc`，不提供精度、precrop 或 gap 覆寫選項。它檢查 T4、CUDA NMS、來源解碼至 EOF、解碼 fallback、encoder、輸出尺寸、幀數 / FPS / 音訊、統計守恆、裝置及 tracking settings；零模型呼叫記 `not_exercised`，不為觸發而修改門檻。OOM、fallback、少幀、VFR 或尾音超限不能靠降低設定變成通過。

每個 clip / profile 先跑 180 幀，再人工確認成功才跑全片。runner 記錄來源、模型與程式 hash、環境及設定的 identity，只重用 identity 相符且成功輸出 hash 仍相符的結果；失敗或中斷重新從第一幀建立 attempt。檢查 `record.json`、`native.log`、診斷資料及輸出，備份後核對 hash；preflight 失敗也要另存錯誤與環境。不要假設 notebook 自動安排批次、限時或處理所有 Drive 證據。

## 5. 人工校準與評審

先選三段，盡量各涵蓋交錯 / 遮擋、背面 / 手部、暗場 / 旋轉；不足就標缺口。每段先跑 balanced 與 conservative，均先短測，完成備份後斷開 T4。

每次用新對話上傳 A 原片預覽及 B 成片，兩者時間從 0 對齊，附事先固定的主角描述與事件，不透露 profile 或效能。要求 Gemini 區分來源原有遮擋與裁切問題，不把裁腳視為缺陷。固定輸出 `verdict`（`acceptable`、`suspected_defect`、`uncertain`）、`primary_preservation`、`face_torso_framing`、`important_action_visibility`、問題起訖時間與來源 / 輸出證據、`limitations`。問題類別限 `wrong_subject`、`face_torso_cutoff`、`important_action_cutoff`、`delayed_recovery`、`excessive_pan`、`uncertain`。未完整讀取或不能辨識即記 uncertain。保存 prompt、原文、解析結果、型號畫面與附件 hash。

將三組原片 / 成片、模型評語與時間點交使用者逐組判定及說明。未回覆即停止，不默認通過；三組主角與構圖主結論均一致才繼續。若不一致，依人工理由統一修正 prompt，對原三組最多重評一次；仍不一致就停止自動品質判定並報告。

通過後跑其餘 balanced。所有 uncertain、suspected_defect 與按來源 ID 排序抽取的前兩段 acceptable 均交人工複核，不足兩段則全數複核。確認缺陷後最多加跑三段 conservative，依 wrong_subject、face_torso_cutoff、其他類別及 clip ID 排序，校準已跑過的片段不重跑。尚未人工確認、額度不足或 T4 消失則標 `pending`，不能把模型意見標為已確認缺陷。

## 6. 保存與解讀結果

Drive 保存原始證據，報告與小型 JSON / CSV 索引可放在 `docs/reports/`，不提交影片、大型 log 或帳戶資料。列實際來源與片段數、六類覆蓋及缺口、授權、4K / FPS、快照、裝置、模型呼叫、客觀檢查、wall 時間、allocator 峰值、模型與人工判定、失敗及下一個續作命令。分開記 `objective_status`（pass / fail / pending）、`model_verdict` 與 `human_verdict`；未複核為 pending。

改善建議按獨立來源數和嚴重性排序，同一來源兩段不算兩個獨立證據。每項列原片 / 成片 SHA 與 Drive 路徑、問題時間及來源映射、人工判定、Segment / Summary、conservative 對照、相關程式範圍、可反駁假說及前後驗證方法。沒有 trace、telemetry 或程式依據的原因標 `[INFERENCE]`；單段問題只是探索線索。無已確認缺陷就報證據不足，不硬湊改善方案。

全片模型初評不是逐幀驗收，也不能宣稱已驗證快速抖動、人工音畫同步或全長 ID 連續性。30–60 秒切片會重建追蹤，不能替代完整來源長片；沒有相符對照不報加速率。歷史報告與新一輪證據分開引用。
