# HW6 GAN 作業：來源閱讀與製作紀錄

- 講義：gan-workshop
- 作者分工：official_catalog
- 官方課表：ml2021-spring-t01-r009
- 閱讀與實跑日期：2026-11-10
- 最終合稿：.qa/catalog-gan-workshop-merge-draft-20261110.json
- 最終合稿 SHA：e80241f3aca7eecd64413152d9241aad01c6b050fc818a039c0a18c4b12fa097
- 最終合稿為 32 節、21 題、33 圖；root 全文／圖像 peer 與 math 數值 peer 均已通過。正式稿與 active production 由 root 整合。

## 1. 官方來源與本次範圍

官方 2021 課表 https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php 的 HW6 列同時連到 PDF、Notebook、中文及英文 TA 影片。本篇完整使用中文 RbFjXqL3Hio；英文 9tlvdue-9dA 保留為未讀替代來源。

- 中文影片：https://www.youtube.com/watch?v=RbFjXqL3Hio
- 官方 PDF：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/hw/HW06/HW06.pdf
- 官方 Notebook：https://colab.research.google.com/github/ga642381/ML2021-Spring/blob/main/HW06/HW06.ipynb
- Notebook raw：https://raw.githubusercontent.com/ga642381/ML2021-Spring/main/HW06/HW06.ipynb

PDF 30/30 頁文字、Notebook 32/32 cells（529 行文字來源）、所有實質保存文字輸出都已讀完。Notebook 的 4 張內嵌圖片也已逐張原尺寸看過。

下載到的 Notebook 保存了一個 epoch、1,115 batches 的完整資料訓練輸出；影片顯示的是另一份不同顏色的格圖。正文把兩張圖的來源分開，沒有將影片評分或圖片接成 Notebook 同一個執行結果。

## 2. 全片轉錄與媒體

原影片下載後以 ffprobe 核對實際長度 1743.725714 秒（29:03.726），影像 H.264、352×288，音訊 AAC 44.1 kHz。重新使用帶 Node runtime 的 yt-dlp 查格式，最高可取得影像仍為 352×288，保留原生尺寸抽圖。

檔案：

- sources/video/RbFjXqL3Hio.mp4，40,057,847 bytes
- sources/audio/RbFjXqL3Hio.wav，16 kHz mono，55,799,302 bytes
- sources/transcripts/RbFjXqL3Hio.asr.json
- sources/transcripts/RbFjXqL3Hio-asr-reading.txt
- sources/notes/catalog-gan-workshop-format-probe.json

沒有公開作者字幕與自動字幕，因此使用 faster-whisper small/int8、CPU 2 threads，非 batch、無 initial prompt、condition_on_previous_text=False。全片單一程序 bd06877a36d54273b2378f0657bf413f，exit 0、輸出已讀到 cursor 1774；轉錄耗時 451.5 秒。

671/671 cues 已從頭到尾閱讀。第一段 0.91–4.51 秒，最後一段 1741.08–1743.08 秒，內容是詢問是否還有問題；片尾 1733 秒回到 Boss baseline 圖的說明已與原幀核對。全文閱讀涵蓋任務、資料、交件、FID/AFD、DCGAN/WGAN/GP/SN、完整 Colab、D/G 迴圈、推論、打包與評分示範。

ASR 原始 JSON 的 reviewed=false 是轉錄程序產生時的標記；保留原檔。本閱讀紀錄及交付 metadata 記錄本次人工全文閱讀，合併時由 root 使用 reviewed=true 的來源記錄。

## 3. 原幀與 PDF／Notebook 圖像

33 張候選原幀全數逐張原尺寸看過：

35, 62, 126, 190, 222, 270, 451, 550, 566, 617, 665, 713, 743, 771, 832, 949, 1020, 1082, 1105, 1128, 1179, 1238, 1300, 1360, 1397, 1448, 1476, 1495, 1542, 1564, 1590, 1669, 1733 秒。

合稿採用 23 張：

35, 62, 126, 190, 566, 617, 743, 771, 832, 1020, 1105, 1179, 1238, 1300, 1360, 1397, 1448, 1476, 1495, 1542, 1564, 1590, 1669 秒。

所有採用原幀都附原片時間碼連結與放大圖片連結；作者完整候選清單在 sources/notes/catalog-gan-workshop-frame-review-20261110.json；共用 sources/frames/RbFjXqL3Hio.json 由 root 合併。抽幀程序 035d5031f94546288ce02a3f1e9d43cb，exit 0、輸出已讀到 cursor 234。

2021 PDF 全 30 頁文字已讀；另逐張原尺寸檢視第 4、8、9、11、17、18、19、23、24 頁的渲染。正文採用第 17、23、24 頁，分別呈現 FID、DCGAN 與 WGAN/GP。

4 張 Notebook 原圖均已看過：

- cell 16/output 1：未還原範圍的暗色資料圖。
- cell 17/output 0：加一除二後的正確資料圖，正文採用。
- cell 24/output 3：官方保存一個 epoch 的生成格圖，正文採用。
- cell 29/output 0：推論產生集合的前 32 張格圖。

2021 影片 17:22 左右口述原資料版本 128×128；2022 保留 ZIP 的本次 384 張實際資料全部為 96×96。正文版本表清楚列出來源與實際讀取範圍。

## 4. 2021 下載失效後的官方資料鏈

2021 Notebook 主 Drive 檔與 10 個官方備援全部回傳 404，原結果分別保存在：

- sources/notes/catalog-gan-workshop-data-probe.json
- sources/notes/catalog-gan-workshop-mirror-probes.json

本次沿 2022 官方 PDF 第 26 頁的 Colab，找到 cell 3 的 Hugging Face 下載入口：

1. https://speech.ee.ntu.edu.tw/~hylee/ml/ml2022-course-data/Machine%20Learning%20HW6.pdf
2. https://colab.research.google.com/drive/10lHBPFoNhTiiPe-yZ7SwAV1wwrkGc4En?usp=sharing
3. https://huggingface.co/datasets/LeoFeng/MLHW_6
4. 固定 commit 81e35ae03e23e02427bb4ce8f2089af2049dd00a 的 faces.zip。

2022 PDF 共 26 頁，本次核對其資料入口；Colab 共 28 cells，本次讀取與資料恢復相關的 2、3、7、8、10、17（zero-based）cells。2022 整份作業／影片不列為本次完整閱讀。

保留檔：

- sources/pdf/ml2022-machine-learning-hw6.pdf
- sources/code/ml2022-hw06-data-recovery.ipynb
- sources/notes/catalog-gan-workshop-2022-hf-probe.json
- datasets/gan-workshop/archive-directory.json
- datasets/gan-workshop/manifest.json
- datasets/gan-workshop/faces/ 的 384 張原始 JPG

完整 ZIP 為 452,069,309 bytes，中央目錄共 71,315 entries，其中 71,314 個不重複 JPG。HTTP Range 實際讀取 8,580,546 bytes，包括完整目錄與 384 張圖所在的區段。每張選取圖都通過 ZIP CRC 與 Pillow 解碼，384 張皆為 96×96 RGB。

選取規則是 ZIP 實體順序前 384 張，再用 Python random.Random(2021) 打散，前 320 張訓練、64 張觀察。完整 ZIP 的其餘圖片只讀目錄，沒有逐張解碼。三組小訓練都使用同一個切分。

資料取得程序 f4343bc222da48359d530724aa824ae7，exit 0、輸出讀到 cursor 1359；總下載大小與三個 Range 已記在 manifest。

## 5. 逐行核對原 Notebook 的重點

Generator：100 維噪聲 → Linear/BN/ReLU → 512×4×4 → 三個 ConvTranspose/BN/ReLU blocks → 3×64×64/Tanh。完整 G 有 5,142,083 參數。Discriminator 的空間為 64→32→16→8→4→1，完整 D 有 4,316,545 參數。

原 weights_init 只改 Conv weight、BatchNorm scale/bias；Linear weight 與 Conv bias 使用模組建立時預設值。附檔用 AST 只取 cell 19 的類別和函式，與同 seed 的原版 state_dict 逐項比較，G/D 最大差皆為 0。

原 D 階段用 fake.detach；原 G 階段沒有凍結 D，會算出 D 參數梯度，但只呼叫 G optimizer.step。D 的梯度在下一輪 D 更新前清掉。原 WGAN 註解行直接寫 D(f_imgs)，正文將它改成實際程式時，沿用 detach/no_grad 的 D 階段邊界。

原 n_critic 條件從 steps=0 開始；改 5 時，G 在完成 D 第 1、6、11、16 次更新後執行。正文同時給完成五次一循環的 5、10、15、20 排程，明示各自計數。

原 full-data 保存輸出為一個 epoch，71,314/64 → 1,115 batches、尾批 18；最後 D/G loss=0.6534/1.6622。原始格圖與保存輸出完整保留，沒有改寫。

## 6. 第一手方法補讀

以下是本次實際全文讀取的指定頁段：

- DCGAN 1511.06434v2，第 3–4 頁：architecture、BN 位置、ReLU/Tanh/LeakyReLU、初始化、Adam；兩頁原尺寸渲染均已看過。
- WGAN-GP 1704.00028v3，第 4–5 頁：Algorithm 1、插值、λ=10、n_critic=5、Adam、逐例梯度與移除 critic BN；兩頁原尺寸渲染均已看過。
- Spectral Normalization 1802.05957v1，第 2–4 頁：定義、矩陣連乘界、power iteration；第 3 頁原尺寸渲染已看過。
- FID／TTUR 1706.08500v6，第 6–7 頁：Eq. 6、Gaussian moments、Inception coding layer、評估設定；第 6 頁原尺寸渲染已看過。
- PyTorch 2.15 BCEWithLogitsLoss 文件：logits、mean reduction、log-sum-exp。
- PyTorch 2.15 parametrizations.spectral_norm 文件：多維 weight 攤成矩陣、power iteration、train/eval 的估計更新。

檔案在 sources/papers/ 與 assets/slides/hw6-primary/。正文連到對應原 PDF 頁；GAN/WGAN 分布與距離主線由 math_lessons 的 gan／gan-wasserstein 接續。

## 7. 實際執行與結果閱讀

命令：

.qa\torch-env\Scripts\python.exe experiments\gan_workshop.py

- code：experiments/gan_workshop.py
- code SHA：1a4dfaee4faeb871396b0c3337d29e7312671b7f58e185efcb9ddff3605446fe
- 程式 436 行（包含 split 後末尾空行；read_file 顯示 435 行）
- results：experiments/output/gan-workshop/checks.json
- results SHA：e8f5f0212a078216e39e033090d1d161899be7cccfc05a18b7e7ef367f293ea3
- main process：41eebc32735d4032bf7c8571beae8ab4
- exit 0；輸出已讀到 cursor 1946
- Python 3.12.14、PyTorch 2.15.0 CPU、2 threads
- 整支實驗耗時 45.5931397 秒；62 checks 全部通過。

results 的所有頂層語意群組已讀完；720 筆 history 全數解析並核對 finite/range，另讀每 40 步與最終紀錄。全文讀取範圍包含架構、scalar loss、gradient/BN、GP/SN、moments、三組 protocol/arms、resume、submission、scope 與全部 checks。

三個主要訓練組各 240 次 D＋240 次 G、batch16、相同模型初始化／資料索引／噪聲，沒有 augmentation。BCE Adam 2e-4 β(.5,.999)；clip RMSprop 5e-5、範圍 ±.01；GP Adam 1e-4 β(0,.9)、λ10。三組都使用 no-BN critic，G 保留 BN。各組使用固定最終步，64 張真圖觀察集沒有用於選模。

額外探針包括 source 初始化、四張圖的 BN/梯度比較、線性 GP、SN 重疊卷積、resume 的三個下一步分支和 1000 張推論。正文主訓練計數只指三組 240/240。

獨立 BN 探針的實際條件已補入正文：seed303、dim8、四張真圖、先用 SGD lr=.001 更新 D，再複製同一狀態比較 original／freeze D parameters／freeze D and eval。

重點數值已寫進正文：D BCE 的 2B 分母；freeze D 與原 G 梯度逐項差 0；D.eval 改變 G 梯度；GP [3,4] → norm5、penalty16、λ10 導數(48,64)；BatchNorm Jacobian 跨樣本項；SN 攤平 norm1、空間卷積 norm√1.5；同 moments 的不同點集；兩 Adam/RNG 續接下一步精確相等。

## 8. 實算圖與封裝

下列 5 張實算圖全部逐張原尺寸看過，正文全數採用：

- assets/experiments/gan-workshop/real-training-and-monitor.webp
- assets/experiments/gan-workshop/training-contact-sheet.webp
- assets/experiments/gan-workshop/training-curves.webp
- assets/experiments/gan-workshop/gaussian-moment-example.webp
- assets/experiments/gan-workshop/submission-first-32.webp

三組 240 次更新的輸出主要為白色條塊、格紋或黃白團塊，尚無清楚五官。正文照實描述；GP 組 pixel diversity 最低 0.00238321、最近訓練圖 MSE 最低 0.11340068，與相似色塊的外觀一起解讀。

主程式生成 1,000 張 RGB 64×64 JPG，seed6010、chunk64、quality90，images.tgz 為 1,387,799 bytes。所有圖片 header、尺寸、模式、檔名和壓縮檔 root entries 都已核對。chunk1/8 最大差 3.5762786865e-7，第一張 JPG roundtrip normalized MSE=.00518802879。平台 FID/AFD 沒有在本次主實跑計算，正文使用來源公式與獨立一維手算。

## 9. 頁面程式與渲染

21 段 Python 依正文順序、共用一個工作階段全部實際執行。shell 命令標為 powershell。另用頁面的 save_jpg_archive 函式實際產生／打包／讀回 3 張 JPG，名稱 1.jpg、2.jpg、3.jpg、共 5098 bytes；這個探針在自己的暫存輸出，沒有改主程式的一千張圖或 checkpoint。

snippet process 611fe33c11094975a5ef592d9e991b51，exit 0、輸出讀到 cursor 433。恢復的下一步 D/G loss 分別 .4400486350059509／1.221818208694458，和主實跑完全對上。

合稿前 d5764906 的 gates：

- .qa/catalog-gan-workshop-snippet-check-20261110.json：21 段、writer、續訓 PASS。
- .qa/catalog-gan-workshop-katex-check-20261110.json：158 式，KaTeX strict／throwOnError PASS。
- .qa/catalog-gan-workshop-reference-html-audit-20261110.json：158 式經 HTML parser 完整保留、75 href、28 圖與所有 source local paths、related/prerequisites PASS。
- KaTeX process 298d397755e94e1285b0e9c35104e897，exit0、drained119。
- HTML/reference process adfafb16f6a8445f887d695cf3287f54，exit0、drained246。

題目 12 題，正解位置 2,0,3,1,3,2,0,2,1,3,1,0；每個位置各 3 題。這組 12 題已由 root 與 math 核對；合稿的 21 題對照記錄見下一節。

## 10. 交接狀態

root 擁有 shared catalog/index/routes/app/build 與桌機／手機 UI，本文作者只修改 gan-workshop 葉節、自身來源與記錄。既有其他作者的 gan-workshop-final-working／分段 JSON／20261111 閱讀檔保留原樣。

最終 e802 合稿交由 root 轉 ready 並綁定正式 render/reference gate。Active owner 為 sources/production/gan-workshop-20261111.json；本作者只在 handoff 交更新 patch，保留另一份 catalog-gan-workshop.json 的空 videos/items。


## 11. 合稿、最終 gates 與交叉覆核

合稿以作者 d576 的完整推導及實算條件為主，保留既有正式稿的 26 個 anchors。原 18 題的題目、正解文字、解析、順序與答案位置保持相同；其中兩個錯誤選項改為常見的 GP graph 與 Adam state 誤解。另加入已覆核的 BN 計數、GP 參數導數與卷積 SN 三題，共 21 題。逐節對應、21 題內容與保留檢查見 .qa/catalog-gan-workshop-merge-comparison-20261110.json。

最終合稿採用 23 張原幀、3 頁 PDF、2 張 Notebook 圖、5 張實算圖，共 33 圖。所有原幀均曾逐張原尺寸檢視；合稿新增採用 126／617／1020／1360／1564 秒，沿用同批完整候選閱讀。

22 段 Python 在 a50bccc485318281fa8452212636e253eef8098e274aa4735328240c8defd0c2 版依順序於同一工作階段實際執行，save_for_resume 新增片段也實際保存並以 weights_only 讀回模型、兩個 optimizer、RNG、步數與設定。3 張 JPG writer/tgz 探針通過，主訓練與一千張圖保持原樣。Process 36edc449f623495fa1a5930b4f02d6bf，exit 0，輸出讀到 cursor 562。

root 最後兩個文字回饋已採用：three-small-runs 標題改為「先把三組訓練設定排在一起」；FID 引文改為「這個距離的乘積寫法見原論文第 6 頁 Eq. 6」。修訂前後 Python blocks 逐字相同，最後 e802 只重跑渲染與引用 gate。

- .qa/catalog-gan-workshop-merge-katex-check-20261110.json：160 式 PASS；process 36c8fd93ca1941009723a6b4d047bdb5，exit 0、drained 119。
- .qa/catalog-gan-workshop-merge-reference-html-audit-20261110.json：160 式 HTML 保留、91 href、33 圖、source paths、related/prerequisites PASS；process 2a573e1808114d5285d3f20199112f7a，exit 0、drained 246。
- .qa/catalog-gan-workshop-merge-snippet-check-20261110.json：22 段串接、checkpoint、writer PASS；SHA 98fd2310537554973c99098cb3ecc177dbfa18d1b9e0796059570ca6a1c6e6b8。

數值互審：sources/notes/math-cross-gan-workshop-20261110.md，SHA 11ebd1125f34cbe770d073db70a0087dade6e2449d466905f90c26dc68d4b719。作者已全文讀完這份 66 行紀錄。math 實讀全部 helper、結果所有語義群組、完整 720 列 history、指定正文與 12 題，87 個獨立核算通過；手寫保存 Adam moments／RNG 的第 241 步，重現 keep/fresh loss 與 state 差異；實際解碼 tgz 全部 1,000 張 RGB64×64 JPG。獨立結果為 .qa/math-gan-workshop-independent-review-20261110.json（8b53ec967c40a836000090a96ccd27e01387b4c0ab7ea8faf0f02b9879431347）。主訓練未重跑，沒有未結項目。

root 已全文讀 d576 的 32 節／12 題與合稿的 16 個實質變動區塊／21 題，其餘 16 節 HTML 逐字相同。最終 e802 兩處純文字差異也已核對。來源覆核包含原 Notebook 529 行、2021 PDF30頁、FID論文6–7頁，以及 12 張原幀、3 頁 PDF、2 張 Notebook 圖、5 張實算圖。正式 peer 檔案與 ready SHA 由 root 最後整合。

最終整合檔：sources/notes/catalog-gan-workshop-integration.json。其中 production_patch 僅更新既有 gan-workshop-20261111.json 的 RbFjXqL3Hio 與 ml2021-spring-t01-r009；原影片／ASR／主實驗程式與結果均保持原檔。

## 12. 正式整合收訖

root 已將 e802 合稿轉為 ready，正文與21題保持相同。正式 content/lessons/gan-workshop.json SHA 為 1ac0f7c04f911086503f68a55dd7e2a1e4358d13ba23f5d170a9e83b1790dfbf；原024a版另存 .qa/root-gan-workshop-before-merge-024a9ff0.json。

root peer：sources/notes/root-gan-workshop-peer-20261110.json，SHA c5e0c997effceb69214994b08ed3ae505a8b079488becaa545cc098902e980cb。本作者已全文讀完270行，覆核範圍與上述紀錄一致。正式 gate .qa/gan-workshop-render-check-20261110.json 綁定 ready 版，160式／33圖／124個含重複href及src引用全部通過；process31787ecdee994ce082b1d4b75ed1bae2 exit0，輸出讀到cursor553。URL路徑與PDF的#page片段分開處理後，先前12筆檔案誤報已消除。

本文與來源紀錄至此完成交接；網站桌機／手機閱讀檢查由root接續，active production仍由root單一整合。
