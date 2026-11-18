# 2026-11-13 續做交接：HW10 路線與轉錄

## HW10 已接到哪裡

講義 ID 是 `transfer-and-jpeg-attack-workshop-2022`，標題為「2022 HW10：從一張狗圖，看懂攻擊轉移與 JPEG 防禦」。目前為 ready，34 節、34 題、39 張原片關鍵幀與 4 張實驗圖。先備保留 `adversarial-examples`。

| 既有路線 | 目前的相鄰順序 |
|---|---|
| `train-small-model` | 對抗樣本 → 2021 作業 `adversarial-attack-workshop` → 2022 HW10 → 2023 作業 `momentum-diversity-attack-workshop-2023` → `nlp-adversarial-attacks-2022` |
| `foundations` | 對抗樣本 → 2021 作業 → 2022 HW10 → 原有的 `llm-anatomy-workshop` |

這個順序先讓讀者沿梯度修改一張圖片，再在 2022 作業追 200 張圖的保存、轉移與 JPEG 結果，接著到 2023 作業比較動量、輸入變換與集成。文字攻擊篇接續離散字詞的候選搜尋與語意條件。

路線順序取自 [app.js](../../app.js) 的 `routeDefs.lessonIds`。`routeLessons()` 依這個陣列選出 ready 講義；正文的 `routes` 欄位另外保存適用路線。這次 root 已將 HW10 加入兩條路線。

內容覆核與實驗在：

- [hw10-2022-full-reading-20261113.json](hw10-2022-full-reading-20261113.json)：31 頁 PDF、33 格保存 Notebook、完整原片 ASR、補段與採用原幀的實際閱讀範圍。
- [hw10-2022-peer-20261113.json](hw10-2022-peer-20261113.json)：34 節、34 題、43 圖、9 表的獨立覆核。
- [hw10-2022-peer-recomputed-20261113.json](hw10-2022-peer-recomputed-20261113.json)：由保存 logits 和像素陣列重算的結果。
- [hw10_2022_follow_along.ipynb](../../experiments/hw10_2022_follow_along.ipynb) 與 [10 步變體](../../experiments/output/hw10-2022/variant/follow_along.ipynb)：兩本都已從新執行狀態跑完。

桌機 1745 px 與手機 355 px 的頁面檢查已通過：43 張圖片、33 個公式、零公式錯誤；整頁寬度正常，寬表可用鍵盤在表格內捲動。見 [session-browser-review-20261113.json](session-browser-review-20261113.json)。

## 整片轉錄用 GPU，從現有進度接著跑

工作目錄是 `C:\Users\hpisj\learn_cs\李弘毅class`。沿用 WebCodex task `0d38fd0995c84251a2830debf2cb5fc6`，工具的 `cwd` 填 `.`。

[transcribe_lessons.py](../../scripts/transcribe_lessons.py) 的目前預設是 `medium / cuda / float16 / batch_size=16`，CPU threads 預設 6。下列命令明寫本次成功使用的 medium、4 threads 與 batch 16：

```powershell
.\.qa\asr-env\Scripts\python.exe scripts\transcribe_lessons.py VIDEO_ID --model medium --threads 4 --batch-size 16
```

`VIDEO_ID` 換成待做影片的 ID；同一條命令也可接多個 ID。媒體檔使用 `sources/audio/VIDEO_ID.*` 或 `sources/video/VIDEO_ID.*`，放在這兩個資料夾的第一層。主程式按副檔名尋找 m4a、webm、mp3、wav、mp4、mkv；先找到的音訊檔會優先使用。暫存的 16 kHz 單聲道 WAV 在 `.qa/asr-audio/VIDEO_ID.wav`。

輸出為 `sources/transcripts/VIDEO_ID.asr.json`，主程式用這個檔名判定接續與完成。前面批次採用其他字幕檔名的影片，沿 production 的 source_read 指定路徑繼續閱讀。接續未完成的主 ASR 時保留這份 JSON 與暫存 WAV，再執行同一條命令：

1. `complete=true` 會輸出 `already_complete` 並略過該片。
2. 未完成的檔案保留原有 `cues`；程式從最後一筆 `cue.end` 裁出剩餘音訊。
3. 新 cue 加回原片時間偏移，總 cue 數到 40 的倍數就保存一次。
4. 所有餘段迭代完才寫入 `complete=true`。`reviewed` 留待完整閱讀與原圖對照後更新。

`transcription_runs` 保存每輪的模型、裝置、精度、起訖範圍與 cue 編號。保留 CPU 舊段、接上 GPU 新段的檔案，最外層 `device` 和 `compute_type` 會是 `mixed`；各段的實際配置可在 `transcription_runs` 找到。`elapsed_seconds_scope=latest_run` 表示時間屬於最近一輪。

目前 ASR 環境已安裝 CUDA 12／cuDNN 9 所需的 NVIDIA wheels。主程式會將同一 Python 環境的 NVIDIA bin 目錄加入本程序的 DLL 搜尋路徑。環境與實測依據在 [stt-gpu-migration-20261113.json](stt-gpu-migration-20261113.json)。

這次 `17IGYGs3lLI` 保留 CPU 的 120 cues，從 3408.22 秒續到原片末尾 8420.089625 秒；餘段約 83 分 32 秒，CUDA／float16 用 44.7 秒完成。最終共 278 cues，最後一句結束於 8418.28 秒。這 44.7 秒記錄的是續跑階段，模型載入時間另計。30 秒試片的辨識時間為 3.375 秒，見 `.qa/gpu-asr-smoke-20261113.json`。

## 短片補轉與 OpenAI 金鑰

特定區間出現重複詞、聽不清楚的問答或缺段時，使用 [transcribe_openai_clip.py](../../scripts/transcribe_openai_clip.py)。金鑰檔固定使用使用者指定的 `C:\Users\hpisj\echoscript\.env`；由程式讀取 `OPENAI_API_KEY` 後直接交給 OpenAI client。交接與閱讀程式均未開啟或輸出該檔內容。

```powershell
.\.venv\Scripts\python.exe scripts\transcribe_openai_clip.py VIDEO_ID --start 120 --end 180 --env-file "C:\Users\hpisj\echoscript\.env"
```

這裡的 120、180 都是原片秒數，換成需要補轉的實際區間。程式從 `sources/video/VIDEO_ID.mp4`、webm 或 mkv 擷取單聲道 16 kHz AAC，預設模型為 `gpt-transcribe`，API timeout 為 180 秒，SDK 自動重試次數為 0。暫存片段保存在 `.qa/`。

輸出檔名是 `sources/transcripts/VIDEO_ID.openai-000120-000180.json`，內含片段起訖與整段回應文字。精確時間依據是原片片段邊界；細部字幕時間沿用完整 ASR 與原片對照。

本次已完成的範例是 `17IGYGs3lLI.openai-004717-004970.json`，保存 4717–4970 秒的 253 秒片段，回應時間 48.638 秒。續做時直接讀取已保存的補段 JSON，接回 source_read 與正文需要的段落。補段 helper 每次執行都會送出一次 API 請求並寫出結果；整片 ASR 的完成略過與 checkpoint 接續由前一支主程式處理。

## 文件更新與下一輪入口

最後 strict build 為 `2026-11-13T08:52:12+00:00`，exit 0、warnings=[]；目前 194 ready／0 draft，241／823 支影片圖文完成。`session-browser-review-20261113.json` 的八項檢查全部 passed。最後 355 px 視窗的 body 為 341 px；LargeLM 兩個長 inline 序列已自然斷行，77 個公式零錯誤，kNN-LM 也通過手機覆查。村莊新增的 4348 秒直播圖已核對 854 px 原尺寸與來源跳轉。截圖保存在 `.qa/session-browser-preview-20261113.png`。

README 的現況數字應取本輪 strict build 後的 `data/build-report.json`、`data/production.json` 與 ready 正文。PROJECT_NOTES 最前方保留本輪結果與下一步，舊紀錄按原順序留下。

下次選片先看逐片 production 的 `remaining` 與官方 `sources/course-outline.json`。PROJECT_NOTES 末段保留了早期優先順序，當中數篇已在後續批次完成；以最前方交接和目前 production 決定新工作。

本次讀取範圍：

- README 更新前全文，共 387 行。
- PROJECT_NOTES 全部章節標題；最新兩筆紀錄，以及「專案與接續入口」到「來源工具」、「後續優先順序」到「整合與驗收」的全文。
- app.js 的兩條目標路線完整成員、其餘路線名稱，以及 `routeLessons()`、`lessonHref()`。
- 兩支轉錄 helper 全文；GPU helper 的預設更新後另行讀回確認。
- GPU migration 與 smoke 紀錄全文；完成直播 ASR 的 metadata／各輪執行範圍；API 補段的 metadata。完整直播正文的閱讀與來源映射由 largelm_finish 負責。
