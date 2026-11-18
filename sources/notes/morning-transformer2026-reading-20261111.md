# 2026 HW4：Training Transformer 閱讀與實跑紀錄

日期：2026-11-11  
課程：ml2026-spring  
官方課表項目：ml2026-spring-t02-r010  
影片：QrqdoGf35Iw（41:21.493）  
擬整合講義：training-transformer-workshop

## 這次完成的內容

依 2026 HW4 官方課表、25 頁投影片與完整 Colab 程式，寫成一篇可從資料切片一路跟到輸出檔的講義。正文 28 節、24 題含解析、17 個來源，使用 28 張原片幀和 4 張由實際資料及實跑輸出製成的圖。

全文已讀影片 ASR 的 899 段，8.24–2477.81 秒；原片長 2481.493 秒。影片沒有可取用的創作者或自動字幕，使用 faster-whisper small、CPU int8、2 threads、beam 5、VAD、unbatched、中文音訊辨識；沒有 initial prompt，condition_on_previous_text=False。原始 ASR 保存在 sources/transcripts/QrqdoGf35Iw.asr-unbatched.json。段落閱讀順序涵蓋 0–119、120–399、400–679、680–799、800–898，最後的提問邀請與 TA 時段也已讀。

## 官方來源的實際閱讀範圍

|來源|閱讀範圍與內容|
|---|---|
|官方課表|HW4 Training Transformer 的影片、PDF 與作業入口，對應上述課表 ID|
|hw4.pdf|25 頁全文、所有可讀文字與連結；四張 PDF 接觸表全部檢視|
|官方 Colab|40 cells 完整閱讀；477 行可讀來源；原 ipynb 另存並保留嵌入圖|
|影片|41:21.493 全片音訊轉錄通讀；任務、資料、FID/PDR、評分、調參、規則、notebook 與結尾資訊|
|Pokemon dataset|完整 train 632×400、dev 80×400、test 80×240|
|Colormap|完整 167 筆 RGB；對照顏色編號並用於所有重畫圖片|
|技術文件|Transformers 4.57.3 的 GPT-2、Conv1D、Llama、Mistral；PyTorch 2.15 的 CE、AdamW、eval、no_grad|

官方程式下載網址：
https://colab.research.google.com/drive/1G9CgvnhqQ5AwHc6nbVzVGCoe-xUXdSWB?usp=sharing

Kaggle 入口取自官方 PDF 第 2 頁；程式全文閱讀與實跑以同頁的 Colab 為準。2026 notebook 使用名稱含 ml2025-hw4 的兩個 Hugging Face repository，已按 notebook 實際連結下載完整資料。

## 原幀與實驗圖

先抽取 63 張候選幀，以 8 張接觸表看完整片；再補 12、300、1060 秒，共 66 張。33 張原尺寸幀已逐張實看：

12、200、280、300、320、360、400、480、560、680、720、880、960、1060、1080、1120、1240、1320、1400、1520、1680、1760、1800、1960、2000、2040、2120、2160、2240、2280、2320、2360、2400 秒。

正文選用 28 張：
280、300、320、400、480、560、680、720、880、1060、1080、1120、1240、1320、1400、1520、1680、1760、1800、1960、2000、2120、2160、2240、2280、2320、2360、2400 秒。

四張實驗圖均已實際開圖檢視：pixel-order、training-curves、completion-comparison、all-dev-completions。比較圖固定 dev_0～dev_5；完整圖保留 dev_0～dev_79，依原順序呈現。原幀清單、時間與正文圖說另存 sources/frames/morning-transformer2026-QrqdoGf35Iw.json。

## 寫作時核對的細節

- train 是 399 格對 399 格；dev 是 240 格對 160 格；test 原始檔只有 240 格。
- token 0 是白色，參與 CE；固定長度接龍的 pad/eos 都設 None。
- GPT-2 的 attention_mask 全 1 表示輸入都有資料；時間方向仍由 causal mask 處理。
- 原 Dataset 已移位，使用外部 CE。GPT-2 內建 labels loss 自行移位；講義放入兩種寫法的實際等價結果。
- GPT-2 列印的 Conv1D 是線性投影；c_attn 的 192 維是 Q、K、V 各 64 維。
- 原 notebook 留有 n_ctx=128；目前實跑的 Transformers 4.57.3 以 n_positions=400 控制此模型位置表，完整 400 格輸入已實跑。
- eval 改變 dropout 等模組；no_grad 停止建立梯度計算圖；step 更新權重。
- 原 sample code 用 training batch 平均 loss 選 checkpoint；本文另記所有 token 的加權平均。
- 原 pixel_to_image 會 append 白色到傳入 list；已實測 240→400，正文提供複本與新 list 兩種寫法。
- FID 的 Σ 為共變異矩陣；一維例子使用標準差差的平方。FID 與 PDR 是平台評分項目。
- Llama、Mistral 的 EOS 預設值可能與顏色 2 衝突；小設定明確給 eos_token_id=None、num_key_value_heads=2。
- ASR 中模型名稱、baseline、JudgeBoi、FID 等詞以原畫面、PDF 和程式校正，保留原始 ASR 檔。
- 2026 的截止、成績公布、每日 5 次與清明連假 TA 公告按原年份寫入。最後沒有新增技術問答。

## 完整實跑

腳本：experiments/morning-transformer2026-examples.py  
繪圖：experiments/morning-transformer2026-plots.py  
結果：experiments/output/morning-transformer2026/results.json

環境為 torch 2.15.0+cpu、Transformers 4.57.3、2 CPU threads。seed 0，官方全部 632 train、80 dev、80 test。GPT-2 有 136,384 個參數，hidden 64、2 heads、2 layers；AdamW lr 0.001、weight decay 0.1、batch size 16。50 epochs 共 2,000 次更新。從開始訓練到產出測試檔為 881.905 秒。

最低 training loss 在 epoch 50：batch 平均 1.4742436707，token 加權 1.4754886929；dev CE 1.5630476643。後 160 格給真實前文時答對 7472/12800（58.375%）；自由生成答對 4237/12800（33.1015625%）；答案為非白色的位置答對 849/7552（11.242055%）。

白色為訓練答案最多的顏色：94731/252168（37.566622%）。全白接龍在 dev 答對 5248/12800（41%），非白色答案答對 0/7552。另算兩個具體基準：逐格複製前一個真實顏色，6361/12800（49.6953125%）；自由延續前綴最後一色，3787/12800（29.5859375%）。

遮罩實驗改動索引 240 之後的 token，前 240 格 logits 最大差為 0，後段最大差 1.0827045441。手動移位 CE 與內建完整 labels loss 都是 4.670202255249023；重複移位為 4.729740142822266。Llama、Mistral 小設定各 152,768 個參數，均已跑過 240 格 forward 與接 2 格的生成。

輸出 reconstructed_results.txt 為 80 行、每行 400 個整數，順序與 test 相同，前 240 格全部保留。全部 dev 生成圖、checkpoint 和逐 epoch 數字已保存。正式平台 FID/PDR 留由 JudgeBoi 評分；本地記錄的是 CE、逐像素結果與生成圖片。

## 程式與整合

正文 18 段帶 data-example 的 Python 程式，已由 .qa/morning-transformer2026-check-20261111.py 擷取原文並全部執行通過；結果另存同名 JSON。實際重新下載官方資料，跑完資料切分、模型參數、遮罩、一次更新、labels、生成、替代架構、預覽與完整 test 寫檔。80 行預測與完整訓練腳本的輸出逐項相同，前 240 格全部保留。輸出放在本篇專用 QA 資料夾。核對使用官方 datasets 3.3.2，套件放在本篇專用 .qa/morning-transformer2026-python-deps。

正式頁面、全域 catalog、production、app.js 與 build 由主代理整合。本篇交付隔離 draft、production candidate、來源閱讀紀錄與完整 manifest。
