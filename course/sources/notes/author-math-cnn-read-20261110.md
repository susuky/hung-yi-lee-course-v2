# CNN 全片來源閱讀與選圖紀錄

- 日期：2026-11-10
- 作者：math_lessons
- 講義：cnn；草稿 .qa/math-cnn-draft.json
- 來源：https://www.youtube.com/watch?v=OP5HcXJg2Aw
- 原始課程：Machine Learning 2021 Spring，官網 CNN 中文錄影列 ml2021-spring-block-013；投影片列 ml2021-spring-block-016。
- 影片後續在 2022 Image as input、2023 optional／HW3 prerequisite、2025 training tips extra 重用，沿 catalog 的同一 video ID 管理。
- 課程入口：https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php

## 實際讀過的全文

作者繁中字幕 sources/transcripts/OP5HcXJg2Aw.zh-TW.json，1404 段全部依序閱讀；原字幕與 VTT 沿用既有檔，沒有啟動 ASR。來源總長度 3339 秒，ffprobe 實際影音長度 3338.913379 秒，最後字幕到 3338.82 秒，相差 0.093379 秒。

完整閱讀時展開為 .qa/math-cnn-source-cues.txt（SHA 386cd991ea961d1036b32aebecc1c190fe57b64413655b38ce46edd31177b462），各次範圍如下：

| 字幕段落 | 時間範圍（秒） | 內容 |
|---|---:|---|
| 1–280 | 0.20–770.64 | 分類輸出、RGB、全連接參數、局部特徵與感受野 |
| 281–560 | 770.64–1429.22 | 重疊視窗、不同視窗形狀、標準設定、stride/padding、參數共享 |
| 561–840 | 1429.22–2032.91 | filter bank、函數集合、兩種解說、6×6 與兩個 3×3 filter |
| 841–1120 | 2032.91–2679.09 | 輸出通道、下一層感受野、神經元對照、池化與完整分類 CNN |
| 1121–1404 | 2679.09–3338.82 | 圍棋／AlphaGo、保留棋盤位置、語音文字、縮放旋轉與 Spatial Transformer 延伸 |

投影片 sources/pdf/ml2021-cnn-v4.pdf 共 35 頁，全文文字 sources/text/ml2021-cnn-v4.json 全部閱讀。第 19／20 頁影像原尺寸核過，原片畫面逐段對照第 2–35 頁的概念與動畫。原片第二張 feature map 的數字在動畫中比帶黑框標籤的 PDF 更清楚，採原片 2030 秒畫面逐格核對。

PDF URL：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/cnn_v4.pdf

## 來源詞句的處理

- 原字幕把平均池化附近一個英文名寫成 Min Pooling，正文依定義寫 average pooling，算例為 (1+3+2+0)/4=1.5。
- 末段延伸名稱依投影片寫 Spatial Transformer Layer。
- 多維數字陣列稱為張量，影像例子為三維，沒有沿用「只有超過二維才叫 tensor」的口頭簡化。
- 同樣權重讀到不同輸入時，輸出可以不同；沒有把「不同輸入必定不同輸出」當作數學性質。
- Pooling 圖直接使用原片保留負值的 feature maps；正文說明先接 ReLU 時負值的去向。
- 圍棋段採影片展示的早期 AlphaGo 架構，保留最後層各位置自己的偏差這個細節。

## 影片與畫面

- 影音：sources/video/OP5HcXJg2Aw.mp4，96,610,707 bytes，960×720，format 398+140。
- 取得紀錄：sources/notes/author-math-cnn-video-acquisition.json。
- 沿用 scripts/extract_keyframes.py，manifest：sources/frames/OP5HcXJg2Aw.json。
- 47 張候選畫面均以單張完整影像逐一查看。儲存圖為 1280×960，是從 960×720 原片等比例放大，沒有額外細節。
- 採用 33 張原片幀；每張圖的 alt、因果圖說與原片秒數已逐一對照。
- 3338 秒尾幀與最後字幕一起確認來源到片尾；本片字幕沒有明顯的尾段缺口。

完整候選秒數：
160, 245, 385, 500, 540, 715, 795, 985, 1080, 1155, 1205, 1275, 1405, 1455, 1482, 1555, 1668, 1725, 1820, 1875, 1912, 1940, 1950, 1964, 1988, 2030, 2088, 2178, 2238, 2305, 2347, 2390, 2429, 2497, 2557, 2638, 2675, 2788, 2865, 2955, 2985, 3109, 3138, 3154, 3212, 3314, 3338

採用畫面與講義段落：

| 秒數 | 段落 |
|---:|---|
| 160 | image |
| 245 | image |
| 385 | image |
| 500 | local |
| 540 | local |
| 715 | local |
| 795 | local |
| 1275 | sharing |
| 1455 | sharing |
| 1555 | sharing |
| 1725 | parameters |
| 1912 | compute |
| 1950 | compute |
| 1988 | compute |
| 1875 | two-filters |
| 2030 | two-filters |
| 2305 | cross-correlation |
| 1080 | shape |
| 1155 | shape |
| 1820 | channels |
| 2178 | channels |
| 2390 | matrix-view |
| 2238 | receptive-field |
| 2429 | pool |
| 2497 | pool |
| 2557 | pool |
| 2347 | shared-gradient |
| 2675 | design |
| 2865 | go |
| 2985 | go |
| 3138 | go |
| 3212 | other-axes |
| 3314 | rotation-scale |

## 手算與實跑

experiments/math_cnn_examples.py（422 行，SHA f0e8e14b5f9bcc941568f5800630b56c6d30aa75be998aafd92f6f0ad7e8bd74）以 float64／CPU threads=2 執行，exit code 0。輸出 experiments/output/math-cnn/results.json（1754 行，SHA da05efff885579fd34bf76d383652b8c12d91f1b56a5ade678311d5119d47971）全文讀過，16 組 50 項核對通過。

原片的 6×6 輸入、兩個 filter、兩張 4×4 特徵圖、兩張 2×2 池化結果逐格對上。其餘為講義補充：參數比較、形狀與 dilation、跨通道、1×1、patch matrix、感受野梯度、共享梯度、一次 SGD、池化梯度、循環與有限邊界平移、stride 相位、GAP／flatten、旋轉尺度、小型分類器。

具體結果：

- 共用權重梯度 [[9,17],[8,11]]、bias 梯度 10；中心輸入梯度 5。
- 中央差分最大差 2.1461801225086674e-9。
- 一步 SGD：12.5 → 10.090525。
- conv3 → pool2 → conv3 感受野跨度 8，平均池化版本有 64 個非零輸入梯度。
- 零補邊平移的邊界差 [1,0,0,-4]。
- stride=2，輸入移一格與任意整數輸出循環平移的最小最大差 4。
- 循環平移前後全域平均皆 3.25，位置加權 flatten 分數 103 → 121。
- 小分類器參數 25,578；GAP 版本 5,418。

root 已逐行閱讀 422 行實驗與 1754 行輸出，16 組均通過獨立覆核。正文全文 peer 另存 author-math-cnn-peer-20261110.json。

## 實作定義核對

已讀 PyTorch 2.15 官方 Conv2d 定義與參數／shape 說明、MaxPool2d 定義與輸出尺寸條件。實驗實際環境 Torch 2.15.0+cpu、NumPy 2.5.4。

- https://docs.pytorch.org/docs/2.15/generated/torch.nn.Conv2d.html
- https://docs.pytorch.org/docs/2.15/generated/torch.nn.MaxPool2d.html

HTML 原文數學與解析後數學已比對，424 式以專案 vendored KaTeX 實際渲染，108 個本地／站內引用通過；紀錄 sources/notes/author-math-cnn-render-check.json。寬表使用可聚焦的橫向捲動容器。最終網站與手機頁面驗收由 root 整合。

## Root 原片獨立抽查補記

root 已逐張原尺寸核對 1912、1988、2030、2557、3138、3212 秒共 6 張原片幀。6×6 輸入、完整兩個 feature maps、負數 pooling、AlphaGo 48 planes／k=192／位置 bias，以及語音與文字的 axes 均與正文相符。全文 23 節／15 題、422 行實驗與 1754 行結果的獨立覆核也已通過。詳見 sources/notes/author-math-cnn-peer-20261110.json。
