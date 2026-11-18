# Agent 作者區：生成與語音第二批閱讀紀錄

更新：2026-11-10

## 完成的講義

| order | 講義 ID | 主題 | 正文漢字 | 原圖 | 題目 |
|---:|---|---|---:|---:|---:|
| 60 | diffusion-basics | DDPM 訓練、雜訊預測與反向取樣 | 1549 | 6 | 2 |
| 61 | flow-matching | 條件路徑、速度場、Euler 取樣與生成 head | 1567 | 5 | 2 |
| 62 | generation-control | 文字條件、latent、CFG 與生成一致性 | 1640 | 6 | 2 |
| 63 | speech-representation | SSL／codec、RVQ、位元率、TASTE | 1551 | 5 | 2 |
| 64 | speech-generation | 多層 token 排列、串流、STITCH、full-duplex | 1755 | 7 | 2 |

五篇均為 ready。影像三篇 topic 為「影像生成」、routes 含 generation；語音兩篇 topic 為「語音與語言」、routes 含 speech。正文漢字統計已去除 HTML 標籤，保留圖說，不含練習解析。

第一批 10 篇的 order 已按教學順序設為 40–49：agent-tool-loop、context-selection、context-memory、harness-feedback、evaluation-agent、agent-collaboration、self-correction、self-improving-experience、self-improving-training、agent-research。

## 本批完整閱讀的官方 PDF

所有逐頁文字都已完整讀取；講義引用的原圖另以逐張接觸表視覺檢查。頁碼採 PDF 頁序，從 1 起算。

| source_id | 頁數 | 官方檔案 |
|---|---:|---|
| genai-ml2025-generation | 101 | [Generation.pdf](https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/Generation.pdf) |
| genai-ml2025-speechllm | 128 | [SpeechLLM.pdf](https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/SpeechLLM.pdf) |
| ml2025-speech | 72 | [speech.pdf](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2025-course-data/speech.pdf) |
| ml2023-diffusionmodel-v2 | 14 | [DiffusionModel v2](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2023-course-data/DiffusionModel%20(v2).pdf) |
| ml2023-stablediffusion-v2 | 18 | [StableDiffusion v2](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2023-course-data/StableDiffusion%20(v2).pdf) |
| ml2023-ddpm-v7 | 51 | [DDPM v7](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2023-course-data/DDPM%20(v7).pdf) |

本批合計 384 頁；加上第一批的 548 頁，這個作者區共讀取 14 份官方 PDF、932 頁。第一批完整範圍見 agent-reading-log.md。

本地路徑規則：

- PDF：sources/pdf/{source_id}.pdf
- 逐頁全文：sources/text/{source_id}.json
- 原圖：assets/slides/{source_id}/page-NNN.webp

## 實際讀取的字幕範圍

均採來源代理下載的創作者繁中字幕。子主題以完整上下文閱讀，未讀的時段保留在資料庫供後續整編。

| 影片 | 已讀時段 | 覆蓋內容 |
|---|---|---|
| [azBugJzmz-o](https://www.youtube.com/watch?v=azBugJzmz-o) | 全片字幕，共 263 cues；0–838.766 秒（最後 cue 的結束標記） | Diffusion 短講：取樣、時間條件、雜訊預測、加噪訓練、文字條件 |
| [JbfcAaBT66U](https://www.youtube.com/watch?v=JbfcAaBT66U) | 全片字幕，共 465 cues；0–1186.500 秒 | 三模組架構、FID／CLIP、編解碼、latent 加噪與生成 |
| [ccqCDD9LqCA](https://www.youtube.com/watch?v=ccqCDD9LqCA) | 56:40–1:06:40；1:32:00–1:52:45 | MaskGIT 訓練與生成；Flow Matching 取樣、直線條件路徑、二維程式示範及 latent 接續段 |
| [gkAyqoQkOSk](https://www.youtube.com/watch?v=gkAyqoQkOSk) | 12:00–39:00 | 語音 token 設計、評估、SSL／codec、多層 token 排列、acoustic delay、depth Transformer |
| [CbIPjrOj2Tc](https://www.youtube.com/watch?v=CbIPjrOj2Tc) | 1:42:00–1:52:00；2:08:00–片尾 2:29 左右 | TASTE 完整機制與交換 token 示範；STITCH、動態推理長度、full-duplex 與時間感知 |

ifCDXFdeaaM（DDPM 原理剖析 1/4）經來源代理查詢，無公開字幕；本篇的理論推導依共用 PDF 51 頁與原始 DDPM 論文。其餘系列影片的來源狀態由 catalog 維護。

## 核對的原始論文

- [Denoising Diffusion Probabilistic Models](https://arxiv.org/html/2006.11239v2)：第 2 節式 4、第 3.2–3.4 節、Algorithm 1–2。核對加噪閉式解、雜訊預測損失與反向取樣的係數。
- [Flow Matching for Generative Modeling](https://arxiv.org/html/2210.02747v2)：第 2 節、第 3.1–3.2 節。核對條件與邊際速度場，以及 CFM 的訓練目標。
- [Classifier-Free Diffusion Guidance](https://arxiv.org/html/2207.12598v1)：第 3.2 節、Algorithm 1–2、第 4.1 節與第 5 節。講義採 epsilon_u + s(epsilon_c-epsilon_u)，與原文參數的對應為 s=1+w。
- [High Fidelity Neural Audio Compression](https://arxiv.org/html/2210.13438v1)：摘要與第 3.2 節。核對 RVQ 每層量化前一層殘差，以及碼本索引的表示。

## 圖像與互動檢查

本批 29 張不同的原始投影片已全部視覺核對。修正過 Diffusion 概念圖的閱讀方向：由左上角雜訊沿箭頭走到右下角清楚圖片。每張圖可點開原圖，圖說含 PDF 頁碼。

互動由 UI 作者實作在 assets/ui/generative-labs.js，已回報通過數值與 390px 版面檢查：

- diffusion-steps：固定 x0=[0,0,1,1,1,1,0,0]、epsilon=[0.7,-1.1,0.3,1.2,-0.8,0.4,-0.5,0.9]。alpha-bar 預設 0.5，delta 預設 0.15。預測 epsilon_hat=epsilon+delta，重建誤差每維為 -sqrt((1-alpha-bar)/alpha-bar)*delta；預設每維 -0.15。
- flow-matching：已知速度場 v=(pi/2)(-y,x)，起點 (1,0)、t=0 到 1，精確終點 (0,1)。N=2,4,8,16,32,64，Euler 更新與精確四分之一圓並列。UI 作者已把平面座標改為等比例，並用複數冪的解析形式核對數字。
- speech-token：預設 2 秒、50 Hz、8 碼本、每碼本 1024 種索引，得到 100 幀、800 索引、4 kbps。計算採固定長度索引與展平序列。

## 本批覆蓋與後續整編

講義 status 記錄可閱讀的成稿；影片進度按各自主題覆蓋維護。

- 2025 Generation：已整合 token／RVQ 概念、MaskGIT、Flow Matching、latent 與 generation head。後續可獨立寫 PixelCNN／PixelRNN、影片 token、TiTok、VAR／多尺度生成，以及重建損失的完整比較。
- 2025 SpeechLLM：已整合表示、文字語音對齊、TASTE、STITCH、即時對話。前段語音研究史、無監督 ASR、SUPERB 各層表示與完整基準比較仍適合另開專章。
- 2023 Stable Diffusion：本篇主軸為生成架構與控制。FID、CLIP 評估可接續獨立章節，使用已讀全片與 PDF 第 7–9 頁。
- 2023 DDPM 系列：本篇涵蓋可實作的訓練與取樣；ELBO、KL 分解與 posterior 推導適合進階數學章。

## 最終檔案驗證

15 篇全部 JSON 可解析、status=ready、order 存在。所有 sources.read、來源 PDF、原圖、related／prerequisites 目標、選擇題答案索引與解析均通過檢查。

作者區合計：15 篇、24,132 個正文漢字、85 次原圖引用／85 張不同原圖、30 題附解析練習。五個不同互動名稱：agent-loop、self-correction、diffusion-steps、flow-matching、speech-token；agent-loop 在兩篇中使用。

驗證命令程序 ID：8bde6f611538482895f21d971192200e，exit_code=0。
