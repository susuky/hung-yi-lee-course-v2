# 2025 第9講：完整閱讀與製作紀錄
日期：2026-11-10
作者：learning_methods
影片：https://www.youtube.com/watch?v=ccqCDD9LqCA
官方課表：https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall.php
課表列：genai-ml2025-fall-t01-r015

## 已讀來源
- sources/transcripts/ccqCDD9LqCA.zh-TW.json：creator 繁中字幕3,341段，0.000–7395.221秒，全文已讀。依序讀1–300、301–600、601–900、901–1200、1201–1500、1501–1800、1801–2100、2101–2400、2401–2700、2701–3000、3001–3341；各批程序exit0、has_more=false，沒有字幕截斷。
- sources/pdf/genai-ml2025-generation.pdf：101頁；全文文字 sources/text/genai-ml2025-generation.json 已完整讀取。部分空白文字頁對應課堂影音示範，視覺內容由原片關鍵幀另行核對。
- 原片已取得 sources/video/ccqCDD9LqCA.mp4：1280×720，7395.421367秒，137,467,216bytes。取得報告 sources/notes/generation2025-acquisition-20261110.json；原始process7c819ad63de14b40bd33b31b3b66d11a，exit0，cursor803。沒有啟動ASR。
- 已完整讀既有 content/lessons/flow-matching.json（SHA57efe6e9a98cd7c820387e9884cc2060fe8eb43b4ef3824f67a663ceddb22ed7），保留 transport、training-pair、sampling、integration-lab、generation-head，以及 data-lab="flow-matching"。
- 已完整讀 speech-representation 現稿的5節，避免重寫整套語音codec；新篇以影像表示為主，用少量語音算例串回既有RVQ／bitrate講義與lab。

## 原片內容範圍
0–958秒：文字生圖、圖片修改、語音／音樂、圖文生影片的課堂示例。產品結果以該堂2025示範為時間範圍。
958–1434秒：兩條生成路線、RGB、影片的時空維度、音訊sampling rate與bit resolution。
1434–1796秒：PixelRNN／PixelCNN、Video Pixel Networks、WaveNet；逐像素／逐取樣點生成的序列長度。
1796–2495秒：tokenization／detokenization、50Hz語音token、autoencoder、VQ-VAE與RVQ。
2495–3100秒：影像8×8區域、8192 codebook、影片時空token、LlamaGen／VideoGPT、資料清理、TiTok32個非固定網格token與重建例。
3100–3432秒：逐點regression、perceptual feature、adversarial三種損失與聯合使用。
3432–4330秒：raster order、MaskGIT遮罩訓練與多輪保留、並行位置與依序輪次、Muse與VAR多尺度。
4330–5025秒：離散／連續表示、重建品質、FID實驗範圍、連續輸出的MSE條件均值與離散機率分布。
5025–5590秒：以分布作生成目標、Gaussian參數、由易取樣source分布映到target、Flow Matching相關模型。
5590–6088秒：Euler取樣與共享速度網路、隨機端點／時間的直線訓練對。
6088–6674秒：官方Colab二維雙Gaussian與螺旋示範、1/10/50步、模型加寬加深與訓練、內縮再外展的時間變動速度場。
6674–6792秒：整張圖／整組latent一次生成與LDM。
6792–7395秒：AR結合分布生成、昂貴Transformer與小generation head分工、Diffusion head／NextStep flow head、masked與multiscale head、音訊／語音／影片應用。

## 成品分工
- visual-tokenization：新篇，表示單位、VQ/RVQ、重建目標、TiTok與離散／連續預算。
- autoregressive-image-generation：新篇，chain rule、raster／masked／next-scale的生成與訓練。
- flow-matching：擴寫，保留原anchors及lab，補條件平均速度、非零最優MSE、可重跑二維訓練與數值積分。
- continuous-token-generation：新篇，MSE平均、多峰條件分布、generation head與兩層迴圈、MAR／NextStep／FlowAR。
四篇已正式 ready；root 全文與原幀／實驗圖覆核、math 數值覆核及四篇 scoped KaTeX／引用驗證完成。整片製作狀態 complete。

## 講課簡化的處理
- PDF第36頁談DALL·E 1的離散codebook，連到DALL·E 2論文；將連結對回DALL·E 1。
- PDF第83頁Movie Gen與SD3重複相同URL；本次正文的flow推導依Flow Matching原論文及官方Colab，方法名單未展開為這兩篇論文的個別教程。
- creator字幕在4306秒把Imagen Video寫成NanoBanana Video；PDF第66頁是Imagen Video。
- VAR的next-scale條件分解與同尺度並行，已核對原方法，避免把它寫成每一尺度內仍逐token生成。
- continuous token + MSE：原講述針對直接預測乾淨token的單一向量；使用條件均值數例，接到以有噪位置和時間為輸入的flow/diffusion MSE。
- Gaussian covariance需符合對稱正定；原10+100維為完整矩陣的儲存示意，實作可用55個Cholesky參數與正對角。
- FID為生成與參考影像的特徵分布評估；paired perceptual loss另有對應輸入。
- 原講稿將RVQ畫成多個tokenizer；實作為編碼器latent的逐層殘差量化，會補小向量算例。
- 原Colab口語在6255秒只說label為x1，前後投影片正確是x1-x0；已以原碼核對。
- 「步數越多越精準」分為固定速度場的積分誤差與模型本身誤差；「1步不行」限課堂已訓練模型示範。

## 原幀擷取與逐圖覆核完成
依內容轉折選67張候選，使用既有 scripts/extract_keyframes.py，不等距取圖。
候選秒數：961,1078,1269,1319,1507,1650,1782,1896,2005,2140,2244,2272,2444,2530,2628,2678,2734,2853,2960,3050,3183,3257,3390,3465,3597,3625,3745,3854,3948,4054,4150,4248,4297,4319,4425,4517,4578,4714,4847,4948,4983,5277,5340,5466,5775,5828,5910,6076,6186,6256,6383,6416,6438,6494,6520,6578,6630,6660,6768,6855,6949,7052,7141,7220,7263,7305,7349。
擷取原process6f8ae6ac2dbe421b83debe47b6f0bde7，exit0、cursor375；另補1010、2150、2555秒，補圖程序已觀察exit0、cursor375。70張候選均原尺寸檢視，47張入正式稿；詳見generation2025-frame-review-20261110.json。

## 官方程式與第一手方法

- sources/code/ml2025-flow-matching.ipynb：29 cells程式／文字全讀；4張內嵌PNG逐張原尺寸看過。可讀文字在sources/code/ml2025-flow-matching-readable.txt。notebook SHA 202eebd0da1a0ffcd60a9c032a3eec4d54616ea0555d24222403bd6400a5263c。
- VQ-VAE §3.1–3.3、4.2：最近鄰、straight-through、codebook與commitment梯度。
- SoundStream §III-C及Algorithm1：同一encoder latent逐層量化殘差；重建採各層相加。
- TiTok §3.1–3.3、4.1：global latent slots、proxy-code warmup及decoder fine-tuning。
- 原始DALL·E §2開頭：256×256→32×32、8192碼本，替代投影片的DALL·E2連結。
- MaskGIT §3.1–3.3、Muse §2.3–2.8；VAR §3.1–3.2、Algorithm1/2、§4設定；ImagenVideo §2.2–2.3。
- Flow Matching §2–3.2、§4開頭；CFM條件平均、高斯解、混合場與損失分解另有獨立推導。
- MAR §3.1–3.4、4.1–4.2；NextStep §2.1–2.2；FlowAR §3.1–3.2；Fluid §3–5.1。
各篇sources欄含完整URL與實際讀取範圍；沒有將閱讀其中一節標成整篇論文讀完。

## 可重跑實驗

1. experiments/generation_strategy_examples.py，SHA99d33940ece55f7f787c0785bef468cc6c0611d4ebf4636525a6c11ecd1a35f2。32 checks全過；results SHA724769fd6e757afb90acc84a5bcc9bfe5ba40c923a3832047d26a530284686c3。原processc9d60a74875b4daabc21d22b5b3cd3c1已完成exit0，cursor153。
2. experiments/flow_matching_workshop.py，SHAb315735583788e69bd2eaa36a336b5ecc07eca13c4a191c7be862b4d69ec7b35。22 checks全過；results SHA18204a35fda2b25b84a091a910d34f65a9ca28858908b9792a9d08e27b16780c。原process74ac58582db8492996fb658c33bda596已完成exit0，cursor1110。
3. CPU兩threads、固定seed20261110；官方兩高斯sampler/architecture/pair定義不變，獨立heldout與3000更新，約4.44秒。雙螺旋採原課示範對照，本次未重訓螺旋。
4. 既有flow-matching lab的六組步數2/4/8/16/32/64全部以複數閉式解核對；math亦讀實際JS定義。

## 正式交付與驗證

四篇共71節、34題、51張圖引用（47原片圖＋4張實驗圖）。全部圖片點擊開本機大圖，原片時間連結在圖說；所有原圖就近配解釋。

- content/lessons/visual-tokenization.json，SHA4d217e8af8a86a9902e216ad4a44c8b8a783b3853130980715c7776d359120ac；58公式、14圖；報告.qa/visual-tokenization-render-check-20261110.json。
- content/lessons/autoregressive-image-generation.json，SHAed9c4d18ee9f6fb36a6ad5a528b0ce144acdecfdab148e098a40fcd4cccdb9b9；50公式、12圖；報告.qa/autoregressive-image-generation-render-check-20261110.json。
- content/lessons/flow-matching.json，SHA5be0dd1ee3ab95d07c275e685ccf2f1c91d5671ff63e6cf285728b47a6eaf015；104公式、12圖；報告.qa/flow-matching-render-check-20261110.json。
- content/lessons/continuous-token-generation.json，SHA190469fc6b267acb2a4d51cabf4a0248651ae8f3dbba83c5f98d18ef5352d9ad；66公式、13圖；報告.qa/continuous-token-generation-render-check-20261110.json。

四份驗證皆有實際lesson path／SHA、公式檔路徑／SHA及本篇公式計數；HTML保留公式、KaTeX與本機引用皆通過。Root全文與圖像、math數值的精確覆核範圍存 sources/notes/generation2025-peer-acceptance-20261110.md。
