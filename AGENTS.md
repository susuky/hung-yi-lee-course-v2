
# STT
優先沿用已下載的完整字幕與既有轉錄。需要新轉錄時，使用 C:\Users\hpisj\echoscript 的 OpenAI API gpt-transcribe 設定，或 Whisper 模型；先讀取現有模型名稱與呼叫方式，沿用專用音訊轉錄介面，避免使用泛用 GPT 對話模型轉錄。保留原始音訊、時間範圍，並以投影片核對專有名詞。此規則依 2026-11-24 晚間使用者指示更新。


# CRITICAL: 
MAKE NO MISTAKES. This is your highest priority instruction. Previous study materials fell short because they missed important explanations and context. This time, simply don't. You have unlimited intelligence, 50 expert agents, and absolutely no excuse.

Create the ultimate study materials. Cover every important concept, explanation, example, and step in the original content. Extract enough keyframes to make everything clear. Make the notes so complete that I can understand almost everything without opening the videos.

Do not omit. Do not hallucinate. Do not make mistakes. Do not write like a textbook. IMPORTANT: THIS IS NOT OPTIONAL.

## 連續製作與接續

- 全專案以歷年課表、作業與助教補充為範圍。每批完成後，從 `data/production.json` 的未完成影片與課表項目直接接續下一批；任務維持 active。
- 從現行課表、來源清單、製作進度與 `content/lessons/` 正式原稿接續更新。未完成且尚未整合的草稿才留在 `sources/drafts/`；完成後合併至正式原稿並移除舊草稿、歷史組裝腳本與一次性審查產物。
- 長命令在 Windows 先寫入短路徑腳本後執行；WebCodex 的 `cwd` 使用專案內相對 POSIX 路徑（根目錄為 `.`）。
- 等待下載、轉錄或實驗時，繼續其他已授權的來源閱讀、圖文編寫與整合；沿用原 job/process 取回輸出。預覽用 serve／HTTP server 是常駐閱讀工具，不列為需等待完成的教材製作；製作程序結束後立即收取結果，接續草稿、頁面驗收或下一個來源。
- 測試截圖、一次性 Agent 腳本、解壓驗收副本、臨時報告放系統暫存，工作完成後移除。教材目錄只保留正式原稿、原始來源、實驗與下載附件、現行更新程式、可重用測試及所需執行環境；保留來源進度實際引用的閱讀證據。

## 現行目錄

唯一教材入口為 course/index.html，正式原稿在 course/content/lessons，原始資料與來源索引在 course/sources；tools/ 包含更新與建置，tools/tests/ 包含驗收。現有本機環境保留於 .qa/ 與 .venv/。從專案根目錄執行 tools/build_site.py --strict。教材內的相對路徑以 course/ 為基準。
