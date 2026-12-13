# 維護與影片更新交接

本專案以 `content/lessons/` 的講義原稿和 `sources/` 的原始來源為主。影片、課表或投影片更新時，依下列流程同步原稿、索引、來源圖卡與閱讀單元；所有 tools/ 命令從專案根目錄執行；教材內的 content/、sources/、assets/、experiments/ 等路徑以 course/ 為基準。

## 檔案分工

| 要更新的內容 | 主要位置 | 產出或使用位置 |
| --- | --- | --- |
| 課程、影片、教材與原課條目 | `sources/catalog.json`、`sources/course-outline.json` | `data/catalog.js`、來源頁、歷年課程 |
| 原片、字幕與投影片 | `sources/video/`、`sources/audio/`、`sources/trantools/`、`sources/pdf/`、`sources/pages/` | 講義的來源及時間點 |
| 圖文、算例、題目與學習目標 | `content/lessons/*.json` | `data/lesson-pages/`、閱讀單元、搜尋索引 |
| 原課條目與講義的對應 | `sources/production.json` 及課表中的 `lesson_sections` | `data/production.json`、進度頁與各課程入口 |
| 講義選用的原課畫面 | `assets/frames/`、來源 manifest | 閱讀頁及 Gallery 圖卡 |
| Gallery 產生規則與 UI | `tools/build_gallery.py`、`assets/ui/gallery.js` | `data/gallery.js`；首頁、課程、來源、製作進度共用 |
| 學習狀態與保存 | `assets/ui/study-engine.js`、`app.js` | 閱讀進度、作答、筆記、摘錄及匯入匯出 |
| 實作題目、配分與客觀檢核對應 | `data/skill-challenges.js` 中各題的 `objectiveCheck` | `assets/ui/challenge-checks.js` 與 `app.js` 的實作頁 |
| 原課程實作與離線附件 | `experiments/`、`notebooks/`、`assets/labs/`、`assets/downloads/` | 各講義的下載及重現入口 |

欄位格式見 [CONTENT_SCHEMA.md](CONTENT_SCHEMA.md)。學習狀態 API、資料保存與匯入匯出契約見 [study-state-integration.md](study-state-integration.md)。來源缺件維持在 [source-gaps.html](../course/docs/source-gaps.html) 及 [source-gaps.md](../course/docs/source-gaps.md)。

## 1. 找出官方更新

來源解析、教材建置與測試使用專案的 `.venv`（Python 3.12、BeautifulSoup 4.15.0）：

```powershell
.\.venv\Scripts\python.exe tools/audit_sources.py --refresh
```

新環境先使用 Python 3.12 建立解析工具的 Python 環境（不要使用舊版 Python 3.10）：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install beautifulsoup4==4.15.0
```

這會刷新已收錄課程的官方頁面並增量更新來源索引。查看 `sources/pages/official-refresh.json` 的頁面結果及新增課程 URL，再核對 `sources/catalog.json`、`sources/course-outline.json` 的差異。新增年度須將課程加入 catalog、取得該年度原頁後再更新索引。

更新器先比對同門課的來源連結與實際位置（影片起始秒、PDF 頁碼、原連結分段名稱），為整頁保留可唯一對應的既有 ID，再依標題、日期與編號處理改名、換連結及新列。多個新項競爭同一個舊 ID 時，保留舊項並將新項分開建立，讓維護者核對來源後決定對應。官方在前方插入一列時，後面的課程會沿用原 ID。解析結果為空的日期、編號等欄位會保留已有資訊；官方提供非空新值時再更新。既有 `lesson_ids`、`lesson_sections`、來源連結上的講義對應與已整理的標題、分類、欄位、已核對的錯鏈修正、閱讀紀錄與人工補列都會保留；同 URL 的跨年度素材記錄也各自保留原 ID。新影片與新投影片、程式或附件加入 catalog 後，再進入下一節的閱讀與教材更新流程。

核對 `sources/course-outline.json` 的 `source_title` 可看到這次取得的官方原列文字；`title` 是課程入口使用的名稱。既有資料首次更新時建立 `source_title` 基準並保留已編輯的課名。以後若 `title` 仍等於上次的 `source_title`，主標會跟著官方更新；人工改寫過的 `title` 會保留，最新官方名稱放在 `source_title` 供閱讀來源時核對。

課表圖例、教務欄位、修課／分組名單不產生講義入口；巢狀清單內有獨立來源的課題會各自更新。課題中的冒號與教學副標題會保留，語言與檔案格式的連結標籤不併入課名。

更新器保留既有人工條目與引用連結。官方移除或改版的來源，由維護者核對新的來源內容、缺件紀錄及講義用途後，明確更新或移除對應記錄。

日常增量維護使用 `audit_sources.py`；`collect_sources.py --catalog` 是初建整份 catalog 的入口，會重建清單與 acquisition 紀錄。既有專案另有人工補回的歷年來源與欄位，日常更新應沿現有 ID 增補。

新增播放清單可執行 `.venv/Scripts/python.exe tools/collect_sources.py --playlists`；既有播放清單會重用 `sources/pages/playlist-<ID>.json`，更新清單內容時先取得該清單的新版本。影片的 `video_id`、課程 `courses`、原頁 `occurrences` 及原課條目必須相互對應。

## 2. 取得與閱讀完整來源

先重用已下載的完整字幕、原片與投影片。對新加入 catalog 的指定影片，可執行現有收集器的定點介面：

```powershell
.\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'scripts'); import collect_sources as s; s.acquire_transcripts(['VIDEO_ID']); s.enrich_catalog()"
```

`VIDEO_ID` 換成實際影片 ID。下載完成的字幕會被重用；影片內容或字幕確實變更時，更新該片的來源版本與紀錄，再重讀受影響的範圍。需要新轉錄時，依根目錄 `AGENTS.md` 使用 echoscript 的 `gpt-transcribe` 或現有 Whisper 環境：

```powershell
.qa/asr-env/Scripts/python.exe tools/transcribe_lessons.py VIDEO_ID --model medium --threads 4 --batch-size 16
```

錄影放在 `sources/video/VIDEO_ID.*` 或 `sources/audio/VIDEO_ID.*`。轉錄輸出與時間範圍保存在 `sources/trantools/`；原語音、既有完整字幕及來源紀錄都保留。按原片核對專有名詞、公式、程式、口頭例子與問答，再更新閱讀完成狀態。

選好關鍵時間後抽取原課畫面：

```powershell
python tools/extract_keyframes.py VIDEO_ID 120 360 615
```

參數為秒數。腳本從 `sources/video/` 讀原片，將採用幀寫入 `assets/frames/VIDEO_ID/`，更新 `sources/frames/VIDEO_ID.json`；接觸表位於 `.qa/contact-sheets/`。目前抽幀腳本使用 `D:/TOBI-Windows-Downloader/tools/ffmpeg.exe`，換機時將此路徑改成新環境的 FFmpeg 位置。

## 3. 更新講義與課程對應

依完整來源修訂 `content/lessons/<lesson-id>.json`，同步正文、原課例子、圖片與說明、公式、可執行算例、題目及解析。既有主題延續原 lesson/section ID；新增主題使用新的 ID，使閱讀位置與舊連結能繼續使用。

一篇講義可對應同一門課的多個原課條目。逐列保留原標題、日期、類型及 `lesson_sections[lessonId]`，讓每個入口到達自己的段落。同列含多份教材時，在 `links[*].lesson_ids` 指定各來源連結對應的講義，並保留其 `title`、`role` 與 `column`。明示 `lesson_ids: []` 代表該來源尚無對應講義；更新器保留空陣列。作業與講課共用一篇講義時，以 `links[*].lesson_sections` 指定該來源的章節；人工補上的來源連結也會延續。來源別名、作業編號及分類依個別入口呈現。講義數計算唯一 lesson，課程入口數包含同篇講義在不同原課列或章節的獨立入口；原課條目數則計算課表原列。

若共用補錄或參考素材讓一列關聯到多篇講義，可在該原課條目設定 `entry_lesson_ids`，指定課程頁實際呈現的講義；`lesson_sections` 繼續指定各入口的章節。例如 5.2-2、5.3 與 Chapter 5 共用錄影時，依各列的原 PDF 選擇入口，並在 PDF 的 `links[*].lesson_ids` 保留精確對應。廣義來源關聯仍保留於 `lesson_ids` 與 production 資料；來源刷新會延續已指定的 `entry_lesson_ids`。

同步 `sources/production.json` 的原片閱讀、投影片閱讀、實作與原課條目狀態。缺件寫清楚原始 URL、缺少範圍及可閱讀入口；已完整閱讀、寫成教材且實際驗收的項目再標記完成。現行來源線索以 `sources/catalog.json`、`sources/course-outline.json`、`sources/production.json` 與其實際引用的 `sources/notes/` 證據為準；`PROJECT_NOTES.md` 僅保存目前接續狀態。

更新實作挑戰時，先修改 `data/skill-challenges.js` 的題目與 `objectiveCheck` 對應，再更新 `assets/ui/challenge-checks.js` 的客觀計算、評分及回饋。共用狀態保存在 `study-engine.js`；畫面整合位於 `app.js`。新增檢核要加入獨立算例，涵蓋正確、錯誤、缺漏輸入及重新作答後狀態。

## 4. 重建網站與來源圖卡

```powershell
.\.venv\Scripts\python.exe tools/build_site.py --strict
python tools/build_source_gap_report.py
```

`build_site.py --strict` 從原稿產生閱讀單元、逐篇資料、全文搜尋及課程／進度資料，並自動執行 Gallery 建置，讓原片、PDF/PPT、原課條目及缺件素材接到對應封面。只有單獨修改封面規則時，才需另行執行 `python tools/build_gallery.py`。來源缺件報告由同一份資料重建。

建置會清除舊版逐篇搜尋文字及不再使用的生成分片，只保留目前原稿與搜尋索引所需的輸出。建置通過條件為 exit 0 且 `data/build-report.json` 的 warnings 為空。修改 `content/lessons/` 後重建資料；需要離線讀本或下載包的講義，也執行其既有製作／打包程式並檢查實際下載檔。

## 5. 回歸檢查

網站與教材的基本回歸：

```powershell
python tools/tests/content_verify.py
python tools/tests/curriculum_verify.py
node tools/tests/study_units_verify.js
node tools/tests/learning_flow_verify.js
node tools/tests/gallery_verify.js
node tools/tests/challenge_checks_verify.js
node tools/tests/challenge_numeric_verify.js
node tools/tests/reasoning_sync_verify.js
node tools/tests/reader_context_verify.js
node tools/tests/course_entries_verify.js
node tools/tests/challenge_sync_verify.js
.\.venv\Scripts\python.exe tools/tests/source_refresh_verify.py
node tools/tests/study_engine_verify.js
```

`learning_flow_verify.js` 覆蓋練習入口、選項順序、換頁後過期 callback，以及同篇講義在多個原課條目的獨立段落入口。`course_entries_verify.js` 檢查原課別名、作業編號、逐入口分類與搜尋計數；`reader_context_verify.js` 覆蓋先備單元的路線脈絡。`reasoning_sync_verify.js` 與 `challenge_sync_verify.js` 分別檢查推理、實作挑戰的跨分頁及備份合併。

`source_refresh_verify.py` 攔截更新器的寫入，以目前完整 catalog／outline 做唯讀回歸，檢查既有 ID、人工條目、章節與來源映射；再以系統暫存中的課表驗證同日插列、同題影片不同起秒、PDF 不同頁碼、分段標籤、巢狀來源清單、圖例排除、完整副標題、人工連結欄位與空映射、標題與連結更新、新素材及重複刷新。正式來源檔保持原樣，暫存課表在測試結束時清除。Gallery 與實作計算各有獨立算例測試。

瀏覽器回歸使用安裝好的 Playwright（既有 `.qa/deps/` 可重用）與 Chrome/Edge，所有學習資料放在隔離 browser context。先啟動本機伺服器：

```powershell
python tools/serve.py --port 8795
```

在另一個終端執行：

```powershell
python tools/tests/study_ui_verify.py
python tools/tests/study_concurrency_verify.py
python tools/tests/study_quiz_sync_verify.py
python tools/tests/study_reader_position_verify.py
python tools/tests/study_search_offline_verify.py
python tools/tests/study_highlight_sync_verify.py
python tools/tests/study_notes_filter_sync_verify.py
python tools/tests/study_long_lesson_verify.py
python tools/tests/study_search_anchor_verify.py
python tools/tests/curriculum_reference_ui_verify.py
python tools/tests/curriculum_offline_verify.py
```

study_quiz_sync_verify.py 以兩個真實分頁檢查選項、解析與作答歷史同步，保留未提交選擇；study_reader_position_verify.py 檢查 HTTP 與離線讀本的指定段落、新連結、重整及前後頁位置恢復。閱讀位置沿每個瀏覽器歷史項目保存，來源連結的新點擊仍前往指定段落。

需要改用其他連接埠時，在同一終端設定 `$env:LECTURE_BASE_URL = 'http://127.0.0.1:18796/'`。`study_ui_verify.py` 可指定案例，例如 `python tools/tests/study_ui_verify.py reader quiz mobile offline`。`curriculum_ui_verify.py` 提供 `plans`、`searches`、`units`、`mobile`、`offline` 等獨立探索入口。這些測試的截圖與結果寫入系統暫存目錄，終端輸出實際結果；不會重建專案內的舊審查目錄。

## 6. 實際閱讀驗收與交付

由未參與修改的人或獨立 reviewer 從首頁開始操作：選課與閱讀順序、原課段落連結、圖卡封面與來源開啟、搜尋及篩選、作答與回饋、筆記／摘錄跨頁同步、匯入匯出，以及手機 320／390px 與 `file://` 離線閱讀。對更新講義逐項對照來源，點開採用圖片、原片時間點與下載包，實際執行受影響的算例。

發現問題時，保留重現步驟、修正後重跑相同操作；可重複利用的案例放進 `tools/tests/`。一次性審查、截圖與臨時探查放系統暫存，驗收後清除。

完成後確認變更只包含教材、來源、必要程式、可重用測試與交接文檔，再 commit、push，確認工作樹為空。本機 `.qa/` 只保留 ASR 音訊、必要模型與依賴環境，以及正式教材／維護程式實際引用的檔案。已完成講義的舊作者稿、一次性組裝腳本、審查副本與測試截圖應移出。新增來源須保留原始檔、正式講義、更新索引及必要閱讀證據；一次性工作在系統暫存完成，避免回流至教材目錄。

## 7. 離線附件與本機執行環境

正式教材的圖片、讀本、Notebook、資料切分、已保存模型與預設／自訂實驗結果隨版本保留。`assets/labs/` 與 `assets/downloads/` 的完整離線 ZIP 是講義下載入口；大型必要附件沿現有 Git LFS 保存。

講義會直接載入 `assets/labs/*/runs/` 的圖，Notebook 也會讀取 `training/models/`、CSV 與保存的中間值。這些已出版實驗維持原有位置。新增一次性驗收輸出放系統暫存目錄；既有 `portable-runtime-fixed`、`runtime-smoke`、`runtime-check.json` 與 `ml2016fall-hw3-math-empty-selection` 為特定驗收產物。

### Caffe 2015

完整離線包 `assets/labs/caffe_fall_2015/caffe-fall-2015-full-lab.zip` 保存 `runtime/python-deps/`、`runtime/build/`、`runtime/source/`。這三個展開目錄留在本機，Git 保留 ZIP、來源程式、`runtime/environment.json` 與授權文件。Git checkout 後，依 [Caffe README 的復原命令](../assets/labs/caffe_fall_2015/README.md#從-git-取得教材時) 解壓執行環境，再使用既有 Ubuntu 22.04／WSL 啟動流程。

更新 Caffe 執行環境時，同步更新完整離線包與環境說明，再實際從 ZIP 解壓到暫存目錄，確認 Notebook 所需的環境子目錄均可復原。

### ML2019 HW6 詞序實驗

原作業的投影片、TA 教程與報告存於 `sources/primary/ml2019-hw6/`；完整閱讀與年度差異記在 `sources/notes/ml2019-hw6-source-reading.json`。官方頁與課表更新時，同步核對 `ml2019-hw6-*` 素材及 `ml2019-spring-t01-r011` 的作業入口，保留同列講課連結。

自製資料、NumPy 訓練與推論位於 `assets/labs/ml2019_hw6/`。從該目錄執行 `python experiment.py train` 重產權重、每句預測與訓練曲線 CSV；繪圖環境另有 matplotlib 時執行 `python plot_curve.py`。資料預設以完整詞序對分組，固定 data_seed=2019；修改句型或切分後同步更新 README 和講義的實際數值。

更新下載包時，保留 `README.md`、`experiment.py`、`plot_curve.py`、`data/train.csv`、`data/validation.csv`、`results/training_curve.csv`、`results/predictions.csv`、`results/weights.npz`、`results/training_curve.webp`、`results/training_curve.svg`，包內根目錄為 `ml2019_hw6/`。解壓到系統暫存後實際執行 `predict` 和 `train --output-dir rerun`，再依上節重建網站。原 Dcard 作業資料維持原課使用範圍；這個離線包採自行編寫的練習句子。

### EverCam 來源轉換工具

保留原始安裝包 `sources/tools/evercam10_setup.exe`；`sources/tools/evercam10-extracted/` 是本機展開副本。需要重建時，在專案根目錄使用 7-Zip：

```powershell
& "C:\Program Files\7-Zip\7z.exe" x "sources/tools/evercam10_setup.exe" "-osources/tools/evercam10-extracted" -y
```

這個步驟只解壓檔案。轉換課程來源時，沿用展開後工具的既有位置。


## 8. 取得完整 Git 教材與提交大型附件

大型離線實作包、保存模型與原始投影片依 `.gitattributes` 使用 Git LFS。新電腦先安裝 Git LFS，取得專案後從根目錄執行：

```powershell
git lfs install --local
git lfs pull
```

下載完成後再依前一節恢復需要使用的 Caffe 或 EverCam 展開環境。完整離線包與正式實驗結果應隨教材保留；新增超過 50 MiB 的必要附件時，先用 `git lfs track --filename "相對檔案路徑"` 登記，再一併提交 `.gitattributes` 與附件。

GitHub 單次 push 的上限為 2 GiB。首次交付大量既有教材時，將一般 Git 資產依內容分批提交，每批原始檔案總量低於 1.5 GiB，逐批 push；網站程式與索引最後提交。Git LFS 附件透過既有 pre-push hook 上傳。日後新增影片只提交受影響的來源、講義及重建產物，沿用相同流程。

參考：[GitHub push 大小限制](https://docs.github.com/en/get-started/using-git/troubleshooting-the-2-gb-push-limit)、[GitHub 大型檔案](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)。

### 內部正式資料規則

- 製作進度只維護 course/sources/production.json 的 videos、items；已整合的作者批次檔與草稿移出教材。原始閱讀證據繼續存於 sources/notes。
- 互動頁統一在 assets/demos/，練習講義在 downloads/exercise-notes/，原課 HTML 快照在 sources/pages/。內容不同的快照保留各自版本。
- Notebook 及實驗原稿保持唯一；本輪 MLN、SVMstruct 的執行結果集中至 experiments/results/，不再建立 notebook-live/ 或 notebook-runs/ 根目錄。相同原課 Notebook 可共用一份實體檔案，但各原課來源 ID 與 URL 保留。
