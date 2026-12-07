# Special Structure v6：2017 課表與現成講義對照

兩個待接課次已有完整原片與實算講義。r009 接 Spatial Transformer，r011 接 Recursive；共同使用的 41 頁簡報依下表閱讀。

| v6 頁碼 | 內容 | 講義 |
|---|---|---|
| 1–14 | Spatial Transformer | spatial-transformer-2017 |
| 15–24 | Highway Network、Grid LSTM | highway-grid-lstm-2017 |
| 25–39 | Recursive、RNTN、MV-RNN、Tree-LSTM | recursive-network-2018 |
| 40–41 | Batch Normalization 標題與 ImageNet 曲線 | normalization 的 why-it-helps；2017 版本另有 imagenet-curves、imagenet-table、imagenet-recipe |

## 兩個課次

- mlds2017-spring-t01-r009：SoCywZ1hZak，2017-03-20 上傳，完整 1975.530522 秒。既有 44 節、44 題、25 圖與已執行 Notebook。
- mlds2017-spring-t01-r011：z0uOq2wEGcc，2017-03-24 上傳，完整 1497.794 秒。既有 50 節、50 題、51 圖與已執行 Notebook。2018 課程再次使用同一支影片，HW2-2 保留其 2018 年歸屬。
- 官方課表將三支 Special Structure 影片列在 03/17、03/24 的同一組。這是課表組日期；以上上傳日來自既有影片資料。

## 版本對照

2017 v6 第 25–39 頁，依序對應 2018 獨立 Recursive 第 1–15 頁。全文及 PPT 備註已逐頁讀取；RNTN、兩張情緒樹、MV-RNN、Tree-LSTM 與句對相似度的六組原圖亦逐一對照。兩版的 learned-tree 備註都連向同一篇論文，既有 learn-the-tree 已讀入該來源。v6 最後兩頁是 BN 標題與原始 ImageNet 曲線，接 normalization 的曲線與訓練設定說明。

本輪新增來源／頁碼對照與兩段入口文字。既有原片、論文、數值、訓練與圖像的完整覆核，分別保存在 linkage JSON 列出的原 peer 報告。

## 整合

author-patch JSON 只含兩篇入口 section、來源新增與 related 建議。Root 可按 lesson／section ID 合併，再將 r009、r011 的 production 狀態與共用材料綁定接到現有成品；r010 已完成。

[官方課表](https://speech.ee.ntu.edu.tw/~hylee/mlds/2017-spring.php)

[原始 v6 PDF](https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2017/Lecture/Special%20Structure%20(v6).pdf)
