# 語音表示與生成：來源閱讀紀錄

## 正文

- speech-representation：30 節、26 題，19 張原片畫面、5 張實驗圖、原音與三份還原音訊播放器。
- speech-generation：34 節、28 題，34 張原片畫面、2 張實驗圖。
- 原有 11 個 section IDs 與有用內容保留；speech-token 互動保留。
- 兩篇共 53 張採用原幀，全部以 1920×1080 原尺寸看過；各圖的 HTML width/height 取自實際檔案。
- 完整主片、部分補片、論文閱讀範圍分別如下。

## 主片：2025 春，完整閱讀

- 官方課程：https://speech.ee.ntu.edu.tw/~hylee/ml/2025-spring.php
- 官方 outline ID：ml2025-spring-t01-r015
- Video ID：gkAyqoQkOSk
- 原片：https://www.youtube.com/watch?v=gkAyqoQkOSk
- 影片：sources/video/gkAyqoQkOSk.mp4
- 實際時長：5478.56254 秒；1080p AV1，原音 AAC 44.1 kHz stereo。
- 創作者字幕：sources/transcripts/gkAyqoQkOSk.zh-TW.json
- 已讀全部 2,350 則 cues（0–2349），口播範圍 0–5478.039 秒。
- 官方 PDF：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2025-course-data/speech.pdf
- 本機 PDF：sources/pdf/ml2025-speech.pdf；文字 sources/text/ml2025-speech.json。
- 已逐頁讀完第 1–72 頁。
- 本批正文使用此片 40 張原幀；候選與原尺寸閱讀詳見 speech-series-frame-review.json。

### 閱讀內容與正文處理

| 原片範圍 | 內容 | 寫入講義的重點 |
| --- | --- | --- |
| 00:00–06:30 | 語音中的內容、語者、情緒、環境及對話示例 | 固定字詞、改說法的評估方式；原片示範提供語音互動的起點 |
| 06:30–14:30 | tokenizer→LM→detokenizer、文字／語音差異、PCM | 8 kHz 每分鐘 480,000 個原始位置；將 samples、frames、code indices、LM steps 分開 |
| 14:30–28:50 | Codec-SUPERB、DASB、SSL、量化、去重與 BPE、codec、RVQ | [3,2,2,2,77,3,3,2] 的逐步縮短；去重需另處理時長；semantic/acoustic 的重疊；語音老師引導 RVQ |
| 28:50–38:50 | 多層 token 順序、VALL-E、時間交錯、平行 heads、acoustic delay、temporal/depth | 第一個完整局部何時備妥；同幀依賴與流水線；30,000 indices 對應 3,750 時間位置 |
| 38:50–44:30 | 連續回歸與多種合理後續 | 以自訂 ±1 例子推導平方誤差平均，補上分類分布與連續生成方法 |
| 44:30–49:40 | BreezyVoice TTS、voice prompt、語音 continuation | 區分給定文字、前文聲音、對話回應三種條件；保留接續內容散亂的失敗 |
| 49:40–56:50 | 語音內容資料量、scaling、文字初始化 | 明列每分鐘 100 text tokens 假設；一百萬小時→60 億；研究圖的橫軸為 FLOPs |
| 56:50–63:40 | 句子／單字交錯、長度不等、blank／CTC／duration | Mini-Omni、LLaMA-Omni、Moshi 的對齊規則；文字空白與持續語音輸出的關係 |
| 63:40–73:10 | TASTE、Whisper、文字 query、交換發音表示 | 原片架構另與論文 v2 核對；一對一是位置，位置內可有 4 層索引 |
| 73:10–80:10 | 英文接續、重複失敗、日本語開頭接英文 | 保存 continuation 中的重複；春季英語 Emilia 40k hours 與秋季後段示範分開記述 |
| 80:10–87:00 | 合成語音對話 SFT、AI feedback／DPO | 文字對話→TTS→配對；內容評分路徑與聲音偏好所需資料 |
| 87:00–91:18 | full-duplex、評估、資源 | 插話、附和、停止時間與任務完成；聲音／內容／時間使用各自觀察量 |

## 補片：2025 秋，部分閱讀

- 官方課程：https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall.php
- 官方 outline ID：genai-ml2025-fall-t01-r016
- Video ID：CbIPjrOj2Tc
- 原片：https://www.youtube.com/watch?v=CbIPjrOj2Tc
- 影片：sources/video/CbIPjrOj2Tc.mp4
- 實際時長：8941.098957 秒；1080p VP9，原音 AAC 44.1 kHz stereo。
- 創作者字幕：sources/transcripts/CbIPjrOj2Tc.zh-TW.json；共 4,459 cues。
- 本次已讀 cues 3098–4458，共 1,361 則；6119.246–8941.032 秒（約 1:41:59–2:29:01）。
- 官方 PDF：https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/SpeechLLM.pdf
- 本機 PDF：sources/pdf/genai-ml2025-speechllm.pdf；文字 sources/text/genai-ml2025-speechllm.json。
- 本次已讀 PDF 第 74–128 頁，共 55 頁。
- 正文使用此片 13 張原幀，全部看過原尺寸。
- 剩餘：本片 cues 0–3097、PDF 第 1–73 頁的本次完整閱讀。課程來源狀態維持 partial。

### 本次補讀的內容

- 1:41:59 起：TASTE 等長位置、Whisper attention、重建、交換發音時間、評估。
- 中文 continuation 示範：接續可產生連貫句，也出現虛構自述、重複與無意義延續；音樂／情緒在 tokenization 後的變化。
- 對話 SFT 與聲音風格回饋：正文以同樣字詞、不同情緒作訓練資料例子。
- STITCH：13 text + 26 speech tokens、播放緩衝、R／S 順序、訓練重排、平均數學正確率、動態推理長度、外部 reasoner。
- full-duplex／FullDuplex-Bench：pause、backchannel、interruption、任務目標。
- 最後時間測試：等待十秒、60 BPM、指定口令同時發聲。

## 逐項核對的原始研究

### TASTE 2504.07053v2

本機 sources/papers/speech-taste-2504.07053v2.pdf；共 18 頁。已讀 1–7、15 頁。

- K 來自 Whisper 最深層，V 來自淺層，Q 為文字嵌入；Whisper 的 log-Mel 前處理在 encoder 之前。
- 4 層 RVQ、512 個碼字／層、256 維；等長指位置數，語音索引為每位置四個。
- Unit decoder 接收文字、量化表示與 speaker embedding；以 CosyVoice S3 unit 為重建目標；flow + HiFi-GAN 產聲。
- 主要目標為 unit cross-entropy 加 RVQ loss；直通估計用於量化過程。
- 離散 LM 同時輸出下一文字及 4 個 code heads，各自條件均為過去文字與語音。
- ASR 與 LLM tokenizer 映射採 word-level 平均，再複製到對應 LLM subwords。
- PDF 連續 latent 公式中方差符號存在值得核對的細節，本批正文聚焦已核對的離散版本。

### STITCH 2507.15375v1

本機 sources/papers/speech-stitch-2507.15375v1.pdf；共 24 頁。已讀 1–10、19 頁。

- R 先產生 reasoning chunk；S 先產生 response text + speech。
- 首段主要 tokens 為 R=139、S=39；這是論文簡化計數，播放器牆鐘另外包含 prefill、控制符號、合成與排程。
- A100 80 GB / vLLM 約 80 tokens/s；2 秒播放→160 tokens，扣39後121；訓練採100 reasoning tokens。
- Table 1a：generated response text tokens 的數學答案評估；STITCH-S平均78.04%、GSM8K56.72%。
- 相對 no-reasoning 微調平均 +15.06 percentage points；相對 TBS平均 −1.08，GSM8K −8.22。
- Table 6（p19）：speech→Whisper-large-v3 transcription→evaluation，STITCH-S平均71.70%；與Table1a差6.34 percentage points，含語音生成與ASR的影響。
- 動態推理60–100，Figure3b是S；外部reasoner Figure3c是R。
- p19也讀到作者的LoRA、只用數學資料、特殊attention mask失敗與負面結果；正文未展開這些額外實驗。

## 真正執行的 codec 實驗

- 輸入：主片425–431秒，6秒，轉24kHz mono PCM16，共144000samples。
- 固定 facebook/encodec_24khz 權重；CPU、2 threads，PyTorch2.15.0+cpu、Transformers4.57.3。
- 75Hz、450frames、1024codebook、10bits/index；Q=2/4/8。
- 1.5kbps：900indices、1125bytes、MSE0.0016455851996532815、SNR1.7098902719933526dB。
- 3kbps：1800indices、2250bytes、MSE0.0011748429003151186、SNR3.173296031254329dB。
- 6kbps：3600indices、4500bytes、MSE0.0006251966828303301、SNR5.912927347984586dB。
- waveform MSE/SNR按相同sample位置、WAV量化前浮點數計算。
- 四份WAV、實際codes、浮點波形、10-bit打包payload與完整結果均保存。
- 圖中仍有局部波形差異。聆聽比較透過正文播放器完成；本批沒有指派主觀聽感分數。
- generation-order、buffer-budget、variable-alignment及attention/MSE/資料量計算是明示輸入的教學算例；排程保留0.3秒斷流結果。

## 完成的覆核

- 原幀：56張看過原尺寸，53張採用；7張實驗圖全數看過。
- 本地圖／音訊／檔案連結、所有圖片width/height、11舊錨點、54題答案索引檢查通過。
- 86段數學式以專案KaTeX0.19.1解析通過。
- 顯示的scheduler程式實跑100/40/0。
- Root完整讀30+34節、26+28題，覆核3份程式與TASTE primary；獨立由arrays重算MSE/SNR最大差約2.3e-15。
- Root原尺寸看waveforms、waveform-detail、generation-order、buffer-budget，並重跑顯示scheduler。
- 同行修正：索引77措辭、Whisper log-Mel前處理、STITCH Table6精確數字與評估路徑。
- 桌機／手機UI及全域目錄由root整合；來源涵蓋如上，秋季維持partial。
