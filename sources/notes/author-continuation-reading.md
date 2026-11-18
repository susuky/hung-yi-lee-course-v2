# 模型講義續作閱讀紀錄

更新：2026-11-10

## 已完成的正文

| 講義 | 章節 | 原片圖 | 練習 |
| --- | ---: | ---: | ---: |
| normalization | 8 | 10 | 5 |
| vae | 8 | 13 | 5 |
| gan | 9 | 19 | 6 |
| rnn | 13 | 38 | 7 |

四篇共 80 張原片圖、23 題。原片圖由下載影片經 ffmpeg 擷取；投影片 PDF 用於全文閱讀、公式與清晰圖面的交叉核對。每個正文 figure 都有概念解說、原片時間與回看片段連結。

## 影片與完整字幕閱讀

| 影片 | 創作者字幕 | 已讀範圍 | 對應正文 |
| --- | ---: | --- | --- |
| BABPWOkSbLE | 845 段 | 01:10.55–30:26.45 全部；另完整補讀 00:00–01:11（31 段）、30:20–30:55（13 段）音訊轉錄 | normalization |
| 8zomhgKrsmQ | 1264 段 | 00:00–63:30.58 全部 | vae；約 42 分鐘後的 GAN 接入 gan |
| DQNNMiAP5lw | 1371 段 | 00:00.24–93:14.24 全部 | gan |
| xCGidAeyS4M | 662 段 | 00:00.23–48:56.98 全部 | rnn |
| rTqmWlnwz_0 | 1203 段 | 00:00–90:05 全部；主講內容至約 87:10，後為課程資訊 | rnn |

全部使用 sources/transcripts/{video_id}.zh-TW.json 與對應 VTT。共完整讀完 5345 段創作者字幕。逐段閱讀發生工具輸出截斷時，已以原 process 的輸出或重讀缺漏段補齊；VAE 的 640–699、GAN 的 0–89 與 1280–1319、RNN Part II 的 300–599 均已補全。影片完成狀態使用 transcript 方法，紀錄在 sources/production/author-models.json。

## 投影片閱讀

| ID | 頁數 | 閱讀情況 |
| --- | ---: | --- |
| ml2021-normalization-v4 | 14 | 全文 |
| ml2016-vae-v5 | 50 | 全文；VAE 與後段 GAN 分別編入兩篇 |
| ml2020-gan-v2 | 69 | 全文；導論影片主要對應前 62 頁，後 7 頁為理論延伸 |
| ml2020-rnn-v2 | 89 | 全文；兩部 RNN 共同使用 |
| ml2021-gan-v10 | 95 | 已取得與轉圖，本批正文未採用，未計入已讀 |

本批採用的四份投影片共 222 頁。新增檔案的 metadata 已交給 catalog 分工，以 sources/notes/author-materials.json 合併；沒有直接改 shared catalog。

## 原片幀與圖說核對

- BatchNorm：抽取 17 幀，17 幀均已檢視，正文使用 10 幀。包含公式、統計軸、running mean 與曲線。
- VAE / 2016 GAN：抽取 22 幀，以三張 contact sheet 看完整組，再放大公式與範例；VAE 用 13 幀，GAN 用 3415 秒的分布示意。
- 2018 GAN：抽取 26 幀，全組檢視；正文用 18 幀。演算法 1455、1637、2096，像素比較 3708，插值 2348，toy 4008 / 5358，FID 5530 等已另放大。
- RNN Part I：抽取 20 幀，全組檢視；正文用 15 幀。LSTM 2018、2058、2110、2162、2200 秒是連續五步的同一組示範。
- RNN Part II：抽取 29 幀，全組檢視；正文用 23 幀。另放大 999 的長序列乘法、2030 的 CTC、2855 的 seqAE 箭頭與 4557 的 Bayes 關係。

各幀時間與路徑列在 production 分片及 sources/frames/{video_id}.json。BN 早期幀名是五位數，其餘使用 frame-六位數。

## 原始研究與實作補核

- Layer Normalization，2016：讀摘要，補單筆資料統計與 train/eval 計算。
- PyTorch BatchNorm1d、LayerNorm 官方 API：讀公式、形狀、momentum、variance estimator、running statistics、normalized_shape。
- PyTorch functional.py：完整讀 _verify_batch_size 與 batch_norm，確認每 channel 只聚合一個值時的 train-mode 拋錯條件。
- Auto-Encoding Variational Bayes：讀 §2.2–2.4、§3 相關 Gaussian 設定、Appendix B/C，核對 ELBO、KL 與 reparameterization。
- Generative Adversarial Networks，2014：讀 §3 與 §4.1，核對 minimax / non-saturating、最佳 D 與平衡條件。
- Heusel 等，2017：讀第 6 頁 FID 定義與第 7 頁計算段落。
- Graves 等，2006 CTC：完整讀 §3.1–3.2，讀 §4.1 遞迴與 §4.2 最大概似目標定義；補合併順序、路徑加總與 greedy 解碼範例。

各來源網址與實際閱讀範圍已放進相應 lesson.sources。

## 校正與教學決定

1. VAE 統一記號為 log variance ℓ=log σ²，取樣尺度寫 exp(ℓ/2)，KL 寫 1/2 Σ(μ²+expℓ−1−ℓ)。原課圖的 σ 記號與尺度寫法，以這組一致公式接回實作。
2. GAN PDF 的生成器更新式與影片版本不同；影片 34:56 正確使用最大化目標的加號。正文統一以 −log D 為 loss、用梯度下降。
3. GAN 平衡點用真 / 假先驗各半下 D*=1/2，並明說固定 G、最佳分類器的條件。
4. GAN toy 圖 4008：綠色真實、藍色生成；5358：藍色真實、紅色生成，灰階是 WGAN-GP critic，可有負值。
5. LSTM forget gate 接近 1 是保留。加總示範的候選與讀出 activation 是線性函數；常見 tanh 版本另外列式。
6. LSTM 跨時間導數明說是 cell 的直接路徑；完整梯度還有 gate / hidden 的其他路徑。
7. CTC 先合併相鄰重複，再刪 blank；兩時間點 A 的總機率 0.88，另給 greedy 空字串 0.36 對 A 總機率 0.64 的反例。
8. seqAE 2855 秒圖上排時間軸由右向左，沿箭頭的重建詞序與輸入相同。已按放大原圖與同儕校閱修正圖說。
9. BN 已加入 PyTorch [N,C]、N=1 的 train-mode ValueError 與 model.eval / running statistics 說明。
10. VAE 模糊範例明說先加總每張圖的像素平方差，再對圖片平均。對像素再取平均時，0.5 / 1 變為 0.25 / 0.5。

## 驗證

四份 JSON 可解析；所有正文圖片與 PDF 路徑存在；prerequisites / related 指向現有講義；每題答案索引有效。數值另重算：BN/LN、VAE KL、GAN loss 與密度比、RNN w^999、forget gate 連乘、CTC 路徑加總、LSTM 參數計數。

progress_ui 已協助逐節核對 normalization、vae、gan 與 rnn；按其指出的單筆 BN 條件、VAE 誤差尺度與 seqAE 方向修正文句。網站建置與桌面 / 行動版檢查由 root 和 progress_ui 整合進行。

## BatchNorm 首尾音訊補核

2026-11-10 取得完整原片音軌，轉成 16 kHz mono PCM16 後，只重轉錄創作者字幕未涵蓋的首尾。`BABPWOkSbLE-000000-000071.json` 31 段與 `BABPWOkSbLE-001820-001855.json` 13 段均已完整讀完。片頭說明課程配合作業進度，HW3 的 CNN 助教程式已使用 BatchNorm；這項情境已寫入正文。尾段列出其他 normalization 方法，之後詢問現場與線上同學問題、宣布休息十分鐘，未新增公式或實驗。兩端與創作者字幕重疊，完整覆蓋 00:00–30:55。原音訊保存於 `sources/audio/BABPWOkSbLE.m4a`，兩份補讀檔路徑已加入 production.source_read。
