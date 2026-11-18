# Teaching Monster Bonus 講義閱讀紀錄

## 成品

- 隔離稿：.qa/morning-bonus2026-workshop-draft-20261111.json
- 課程 ml2026-spring；官方項目 ml2026-spring-t02-r005
- 影片 Xk_utjmoK5A，20:06；講義 ID teaching-monster-workshop
- 31 節、30 題、18 個來源；正文 20 張原片影格、6 張實跑投影片、1 張時間軸圖。

## 來源讀到哪裡

原片全長音訊以 faster-whisper small/int8 轉成 533 段字幕，分 0–179、180–359、360–532 段讀完。術語、API、成績與日期用原片影格及官方投影片核對。PDF 23 頁文字與連結全部讀完，23 頁圖像經 4 張接觸表檢視。
官方規則與首頁全文讀完，保留 2026-11-11 快照。程式庫公開 main 的 42 個檔案全部讀完，包含 server、client、outline、PPT、TTS、cursor 與繪圖支援。補讀 uvloop 0.22.1 setup.py 第 1–30 行，以及 Transformers 4.57.3 的 bitsandbytes 文件，據此補上 Linux GPU 執行條件與量化依賴。

## 原圖與成品

共抽取 52 張原片候選影格，先看 8 張接觸表，再逐張看 22 張原生影格，正文使用其中 20 張。兩部實際 MP4 各抽 5 張圖核對頁序。10 張成品投影片全部實看；mamba_lesson 另渲染並逐頁檢查兩份 PDF 共 10 頁。字幕時間圖已原生實看。
speech_evolution 解碼兩部實際 MP4 音訊並另行轉錄，全文比對 38 段，重要數字和頁序符合講稿；兩個連讀邊界的 ASR 文字差異保留在 peer-output-asr。

## 可重跑結果

morning-bonus2026-local-pipeline.py demo 完成 2 次本機 POST 和 6 次 GET，全部成功。各產生五頁圖片、Zira 旁白、MP4、SRT、PDF。POST 約 4.101／4.071 秒；影片 81.625／86.875 秒，H.264 1280×720、24fps，AAC 24kHz mono。
morning-bonus2026-mechanics.py 使用官方字幕純函式與 Wrapper_PPT.run，在固定輸入重現第二頁字幕提早 0.6 秒、數字頁碼排序及缺少講稿填空字串；另實算個人加分、AoE 時區、診斷價格與第一頁14.958333秒。程式與結果均保存。

## 版本與校閱

課表、投影片、課程登記表與競賽首頁的截止時間各自保留。競賽規則第 7 節指定首頁時程，因此競賽日期採首頁；影片有限次決賽嘗試與目前無上限測試／最後提交並列。
混合修課隊伍的講解確定可認列對象；除法算例均使用全員修課且登記的隊伍。跨隊採最高個人分數，各級距不累加。
Root 已讀完31節與30題，實際在瀏覽器播放兩部影片並跳到第4／5頁。兩位peer皆已通過，各自紀錄範圍與證據。正式內容與全域資料由root整合。