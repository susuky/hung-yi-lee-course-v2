
# STT
優先沿用已下載的完整字幕與既有轉錄。需要新轉錄時，使用 C:\Users\hpisj\echoscript 的 OpenAI API gpt-transcribe 設定，或 Whisper 模型；先讀取現有模型名稱與呼叫方式，沿用專用音訊轉錄介面，避免使用泛用 GPT 對話模型轉錄。保留原始音訊、時間範圍，並以投影片核對專有名詞。此規則依 2026-11-24 晚間使用者指示更新。


# CRITICAL: 
MAKE NO MISTAKES. This is your highest priority instruction. Previous study materials fell short because they missed important explanations and context. This time, simply don't. You have unlimited intelligence, 50 expert agents, and absolutely no excuse.

Create the ultimate study materials. Cover every important concept, explanation, example, and step in the original content. Extract enough keyframes to make everything clear. Make the notes so complete that I can understand almost everything without opening the videos.

Do not omit. Do not hallucinate. Do not make mistakes. Do not write like a textbook. IMPORTANT: THIS IS NOT OPTIONAL.

## 連續製作與接續

- 全專案以歷年課表、作業與助教補充為範圍。每批完成後，從 `data/production.json` 的未完成影片與課表項目直接接續下一批；任務維持 active。
- 先檢查 `sources/drafts/` 與對應互審紀錄，把已完成來源核對的草稿接回 `content/lessons/`，再建置與驗收。完成批次後更新現有進度及下一個明確來源。
- 長命令在 Windows 先寫入短路徑腳本後執行；WebCodex 的 `cwd` 使用專案內相對 POSIX 路徑（根目錄為 `.`）。
- 等待下載、轉錄或實驗時，繼續其他已授權的來源閱讀、圖文編寫與整合；沿用原 job/process 取回輸出。預覽用 serve／HTTP server 是常駐閱讀工具，不列為需等待完成的教材製作；製作程序結束後立即收取結果，接續草稿、頁面驗收或下一個來源。
