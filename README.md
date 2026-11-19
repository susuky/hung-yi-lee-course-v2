# 李宏毅教授課程自學講義與互動學習站

這是一個將臺灣大學電機工程學系李宏毅教授歷年《機器學習》、《線性代數》、《深度學習與人類語言處理（DLHLP）》及《生成式 AI》公開課程整理為結構化中文講義、視覺圖解、互動實驗與課後練習的自學專案。

每篇講義盡可能將課程投影片的推導脈絡、關鍵算例的逐步運算、PyTorch 實作觀察與常見迷思完整展開，方便不用頻頻重開原片或反覆對照多份投影片，就能順暢掌握概念與數學細節。

---

## 目前收錄規模

依據 [`data/build-report.json`](data/build-report.json) 與 `content/lessons/` 統計：

- **講義總篇數**：`395` 篇（`394` 篇完稿，`1` 篇草稿 `continual-learning-evaluation-2019`）
- **插圖與圖解**：`17,266` 張課程投影片關鍵畫面、手算對照圖與實驗圖表
- **追蹤課程清單**：`24` 個學期／系列課表（涵蓋 2014–2026 年的課程、助教實作與補充錄影）
- **互動實驗室**：`21` 種內嵌瀏覽器互動實驗面板（橫跨 `23` 篇講義）
- **純文字練習集**：[`notes/`](notes/) 目錄下附 `4` 份長篇逐題練習與詳解

---

## 離線閱讀與本地開啟方式

本學習網站為純靜態前端架構，所有講義與課表資料已編譯進 `data/lessons.js`、`data/catalog.js` 與 `data/production.js`，**不依賴後端伺服器**：

1. **直接雙擊開啟**：直接用瀏覽器打開根目錄的 [`index.html`](index.html)，即可離線閱讀全部講義、搜尋關鍵字與操作互動面板。
2. **使用本地靜態伺服器（建議，避免部分瀏覽器 `file://` 限制）**：

```bash
python -m http.server 8000
```

啟動後在瀏覽器開啟 `http://localhost:8000/` 即可。

---

## 七條推薦學習路線

網站首頁（定義於 [`app.js`](app.js)）將龐雜的跨年度講義整理為 **7 條主題式學習路線**，可依需求從任一條切入：

| 路線 ID | 路線名稱 | 收錄篇數 | 適合學習目標 |
| :--- | :--- | :---: | :--- |
| `foundations` | **機器學習基礎** | 235 | 從監督式學習、梯度下降、CNN、RNN 到強化學習與經典機器學習核心觀念 |
| `train-small-model` | **訓練與調整小模型** | 256 | 深入理解優化器、泛化與正則化、微調、模型剪枝／蒸餾／壓縮與實作除錯 |
| `local-llm` | **看懂本機模型與推論** | 76 | 掌握 Transformer、KV Cache、FlashAttention、位置編碼、推測解碼與推理模型 |
| `coding-agent` | **設計與改善 Coding Agent** | 45 | 探索工具呼叫迴圈、規劃與反思、多 Agent 協作、長程記憶與安全／真實性評估 |
| `speech` | **語音與語言** | 71 | 涵蓋 HMM、CTC、RNN-T、LAS、ASR、語音合成（Tacotron / Vocoder）與語音轉換 |
| `generation` | **影像生成** | 42 | 橫跨 GAN、Wasserstein GAN、VAE、Diffusion / Flow Matching 與個人化微調 |
| `linear-algebra` | **線性代數與降維** | 67 | 從線性組合、空間基底、座標變換、特徵對角化、SVD 到 PCA 與 PageRank |

---

## 八大主題分類與內容分佈

全部 `395` 篇講義依教學定位分為以下八大主題（對應網站分類標籤）：

| 主題分類 | 篇數 | 代表內容 |
| :--- | :---: | :--- |
| **基礎與訓練** | 174 | 監督學習概念、優化與正則化、RNN / CNN / Self-Attention、強化學習與經典實作作業 |
| **語音與語言** | 72 | 語音辨識（HMM、CTC、Transducer）、語音轉換與合成、詞向量、預訓練語言模型與 NLP 任務 |
| **模型訓練與調整** | 39 | 領域對齊、終身／持續學習、少樣本與元學習（MAML）、Parameter-Efficient Fine-Tuning、知識編輯 |
| **Agent 與評估** | 35 | Tool Use 與執行迴圈、研究與規劃 Agent、LLM 安全／偏見／幻覺檢測與評估陷阱 |
| **影像生成** | 34 | GAN 理論與變體（WGAN、CycleGAN）、VAE 重參數化與異常偵測、擴散模型（DDPM / DDIM）與控制生成 |
| **推論與架構** | 19 | KV Cache、FlashAttention、RoPE 與長上下文、SSM / Mamba、Speculative Decoding 與 Test-Time Scaling |
| **深入專題** | 13 | 深度線性損失地形、神經網膜神經科學類比、可解釋性、通用近似定理與學習理論 |
| **數學** | 9 | 微積分與線性代數核心直覺（線性系統、矩陣運算與數值檢驗基礎） |

---

## 歷年課程追蹤清單（2014–2026）

網站進度與課表模組共追蹤 `24` 個官方課程／學期錄影清單（詳見 [`data/production.json`](data/production.json)）：

| 年份區間 | 主要課程系列 |涵蓋課表 |
| :--- | :--- | :--- |
| **2024–2026** | **生成式 AI 與新一代 ML 主課** | `ml2026-spring`、`genai-ml2025-fall`、`ml2025-spring`、`genai2024-spring` |
| **2021–2023** | **新版機器學習與作業精講** | `ml2023-spring`、`ml2022-spring`、`ml2021-spring` |
| **2019–2020** | **ML、DLHLP 語音語言專題** | `dlhlp2020-spring`、`ml2020-spring`、`ml2019-spring` |
| **2015–2018** | **MLDS 與經典 ML 基礎課程** | `mlds2018-spring`、`mlds2017-spring`、`ml2017-fall`、`ml2017-spring`、`ml2016-fall`、`mlds2015-fall` |
| **2016–2023** | **線性代數歷年完整系列** | `la2023-fall`、`la2022-fall`、`la2021-fall`、`la2020-fall`、`la2019-fall`、`la2018-fall`、`la2016-spring` |
| **2014** | **早期電路學預備清單** | `circuit2014-fall` |

---

## 互動實驗室、純文字練習與實驗重現

### 1. 瀏覽器內嵌互動實驗面板（`assets/ui/`）

講義正文中嵌入了 `21` 種由純前端 JavaScript 驅動的互動實驗面板（程式位於 [`assets/ui/`](assets/ui/)）：

- **數學與空間直覺**（`math-labs.js`）：`gradient`、`projection`、`svd-rank`、`pca-direction`
- **模型機制與架構**（`model-labs.js`）：`attention`、`rope`、`kv-cache`、`streaming-softmax`、`tensor-shape`、`zero-memory`
- **生成式模型**（`generative-labs.js`）：`diffusion-steps`、`flow-matching`、`conditional-fid`
- **訓練動態與 Agent**（`extra-labs.js` / `meta-lab.js` / `practice-labs.js`）：`agent-loop`、`self-correction`、`forgetting`、`task-vector`、`meta-initialization`、`rank-one-edit`、`rrf`、`speech-token`

### 2. 純文字練習彙編（`notes/`）

除站內每篇講義末尾的互動測驗外，[`notes/`](notes/) 目錄下也整理了四份獨立的題庫與詳解檔案，方便離線複習或列印演練：

- [`gated-rnn-sequence-generation-2017-exercises.md`](notes/gated-rnn-sequence-generation-2017-exercises.md)（66 題）
- [`policy-gradient-supplement-2018-exercises.md`](notes/policy-gradient-supplement-2018-exercises.md)（36 題）
- [`q-learning-2018-exercises.md`](notes/q-learning-2018-exercises.md)（68 題）
- [`reinforcement-learning-2016-exercises.md`](notes/reinforcement-learning-2016-exercises.md)（63 題）

### 3. 本地實驗腳本與重建網站資料

- **重現數值算例與小實驗**：部分講義附有對應的 Python 範例或可執行 Notebook，放在 `experiments/` 與相關程式目錄中，使用標準 Python 與 PyTorch 環境即可執行。
- **修改講義後重建靜態資料**：當更新 `content/lessons/*.json` 或課程進度設定後，執行以下指令即可同步檢查 Schema 並重新產生 `data/` 底下的打包檔案：

```bash
python scripts/build_site.py --strict
```
