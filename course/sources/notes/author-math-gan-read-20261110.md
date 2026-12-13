# GAN 前兩講：來源全文、畫面與教學覆核

作者：math_lessons。工作日期：2026-11-10 至 Windows 當地 2026-11-11。兩份待合併稿為 .qa/math-gan-draft.json 與 .qa/math-gan-wasserstein-draft.json。正式頁由 root 比較既有內容後整合。

## 原片與逐字內容

### 4OWp0wDu6Xw，基本概念，39:08.025

- 原片 sources/video/4OWp0wDu6Xw.mp4，原生 960×720。
- 公開繁中字幕 sources/transcripts/4OWp0wDu6Xw.zh-TW.json，1039 段，1.26–2324.72 秒。取得時 source_type 標成 creator；原始 metadata 保留於同目錄。
- 全文閱讀副本 sources/notes/author-math-gan-captions-4OWp0wDu6Xw.txt。依 1–260、261–520、521–780、781–1039 四段讀完。
- 字幕尾端後仍有口述。以本機 small/int8、CPU 2 threads 補轉錄 2300–2348.025 秒；sources/transcripts/rechecks/4OWp0wDu6Xw-caption-tail.json 共 22 段全部讀完，閱讀副本 author-math-gan-tail-4OWp0wDu6Xw.txt。
- 補讀內容包括狗與網球的組合、接續理論課與休息安排。最後 ASR cue 到 2344.96 秒；音訊最後超過 0.002 振幅的位置 2344.8724375 秒，音檔終點 2348.0250625 秒。片尾已覆核。
- 本篇使用 shared PDF 1–30 頁；31 頁為下一講理論標題。正文保留多解預測、隨機輸入、D 的學習標準、D/G 兩步、合成網路的反向路徑、六階段生成圖、模型演進與潛在插值。

### jNY1WBb8l4U，理論與 WGAN，46:39.978

- 原片 sources/video/jNY1WBb8l4U.mp4，原生 960×720。
- 公開繁中字幕 sources/transcripts/jNY1WBb8l4U.zh-TW.json，1099 段，1.89–2504.85 秒。全文副本 author-math-gan-captions-jNY1WBb8l4U.txt；依 1–275、276–550、551–825、826–1099 四段讀完。
- 2480–2799.978 秒以相同 ASR 設定補讀，共 98 段。sources/transcripts/rechecks/jNY1WBb8l4U-caption-tail.json 與 author-math-gan-tail-jNY1WBb8l4U.txt 全部讀完。
- 片尾問答處的公開字幕約比實際音訊晚 18 秒；圖的時間連結採原片畫面秒數。遠處提問聲音較小，轉錄有誤詞；正文依老師清楚的答覆與原論文寫成完整解說，沒有逐字引用模糊問題。
- 補讀問答包括舊 generator 樣本、當前 generator 所對應的 critic 問題、D 的有限內圈更新，以及先選 divergence 再建立估計。最後 cue 到 2798.72 秒，音訊最後超過 0.002 振幅的位置 2798.5679375 秒，音檔終點 2799.97825 秒。
- 原課口述曾把內層最大化和重新初始化 D 連在一起。正文依 GAN Algorithm 1 與 WGAN Algorithm 1 說明：每輪要改善的是當前 G 的 critic 問題；參數沿用前一輪，繼續做內圈更新。
- 本篇使用 shared PDF 31–47 頁，完整接上 D*、JS、支撐集、搬運成本、對偶 critic、clipping、GP、SN 與片尾問答。

## 課程 PDF 與補充原文

sources/pdf/ml2021-gan-v10.pdf 共 95 頁，文字檔 sources/text/ml2021-gan-v10.json。全文依 1–20、21–40、41–65、66–95 頁讀完。這輪兩份正文的核心分別是 1–30 與 31–47 頁。後面的技巧、條件生成、CycleGAN 與評估作為課程脈絡閱讀；另外兩支影片的製作狀態由各自作者處理，本紀錄只新增前兩支的全文完成證據。

補充原文均以 PDF 實際頁序記錄：

| 本機文件 | 實際讀取範圍 | 用到的內容 |
| --- | --- | --- |
| sources/papers/gan-1406.2661v1.pdf／-text.json | 1–5 頁 | non-saturating objective、Algorithm 1（PDF 4）、D*、最優值與 JS |
| sources/papers/wgan-arjovsky17a.pdf／-text.json | 1–7 頁 | Example 1（PDF 3）、KR dual、Algorithm 1、K-Lipschitz 與 critic 曲線 |
| sources/papers/wgan-gp-1704.00028v3.pdf／-text.json | 1–6 頁 | 耦合與梯度條件、插值點 penalty、有限 λ、critic BN 與 Algorithm 1 |
| sources/papers/spectral-normalization-1802.05957v1.pdf／-text.json | 1–5、15 頁 | operator norm、層的組合、power iteration、卷積權重攤平的定義 |
| https://arxiv.org/abs/1606.00709 | 摘要 | f-GAN 統一不同 f-divergence 的定位，正文只作簡短銜接 |

## 畫面選取與逐圖檢視

完整清單及採捨理由：sources/notes/author-math-gan-frame-review-20261110.json。

兩支片共有 58 張候選畫面，8 張 contact sheets 逐張讀過。採用 40 張原片畫面均另開單張、以 1280×960 匯出尺寸檢視；影片原生為 960×720。基本篇採 22 張，理論篇採 18 張。理論片另外單看 1209、2600 秒，最後沿用同主題較完整畫面或以片尾文字解說。全部畫面依機制與完成的板書狀態取用。

既有 GAN 正文的 10 張舊原幀也重新打開檢視：DQNNMiAP5lw 的 2096、3708、4008、4215、4479、4795、5260、5358、5530 秒，以及 8zomhgKrsmQ 的 3415 秒。保留舊篇獨有的結構化輸出、VAE/FID、離散 argmax 與一維判別示例；這輪對舊影片的新增閱讀範圍是這些既有引用及上下文，舊來源的全片完成證據維持原作者紀錄。

4 張實算圖的 PNG 全部實際打開：logit-gradients、shift-training、distance-and-penalty、transport-plans。圖軸、圖例、13 個 shift checkpoints、固定 noise、JS 在零點的值、每支搬運箭頭 1/2 質量都對回保存的數值。

## 可執行內容與校閱

共用 helper experiments/math_gan_examples.py 實際主程序 e7df14a9b0f745b9b1b6de583632a001，exit 0，262 bytes 全部讀完。20 組結果、61 checks、兩組各 13 checkpoints 全讀。原實跑 helper SHA 16e838fdddf1dd89890fcf087b3c4920131a784e3733ce3c8d1785f60e362911，原 results SHA bc6d148089a16414e4a46e33a0658116fbcc482446f910dfe5c91dfa15d69bc6。

後續既有作者移除 helper 的 hash 輸出與 results 頂層 script_sha256；目前 helper b94f6020c2095eb60a52b6ae1cc0d30aba82786f8acd1f6a8525d2bb5ba5a001，results fc5038532271a3c1ca38930e2dd10acbbae8737cb4369053e998c34d58afe97c。learning_methods 已逐欄比較：20 組數值、61 checks 與 summary 完全相同。主實驗沒有重跑。

稿內 4 段程式另外按原文執行。程序 6508f07027e5441bbd86ed7b2c08688c，exit 0，cursor 2015 已讀完。兩篇的手算更新、3000 步平移生成器、GP 的 14／16 梯度、JS 恆等式、搬運計畫與 replay 混合都對上正文。GAN 169 式／114 引用、Wasserstein 224 式／78 引用通過 HTML 與 KaTeX 檢查。報告分別為 author-math-gan-render-check.json 與 author-math-gan-wasserstein-render-check.json。

GAN 全文與共用數值的獨立 peer：sources/notes/learning-methods-cross-gan-20261110.md；26 節、18 題、全部 helper/results、309 個獨立核算、4 張實算圖與 8 張原幀，決定 PASS。Wasserstein 全文與 20 題由 root 覆核，指定措辭、選項及原文頁碼修訂已納入 980d946d… 草稿；正式 peer 路徑在整合交接補齊。

## 程序來源

- 原片與字幕取得：2ea8c864ce364fc0a61ee477162b61b7，exit 0，cursor 3332。
- 原片抽幀：88f38f3afee04e44a116252c0f4ddcdd，exit 0，cursor 430。
- 片尾 ASR：dc48c92fd16f4bb3a1a7f134fd620346，exit 0，cursor 832。先前 d57d… 因執行環境沒有 faster_whisper 在轉錄前結束，未產生轉錄結果。
- 原論文取得：c2cc6b7e029a4471af428292a9d6d948，exit 0，cursor 1721。
- 共用主實驗與稿內 gate 見上節。所有列出的成功程序輸出都已讀至結束。
