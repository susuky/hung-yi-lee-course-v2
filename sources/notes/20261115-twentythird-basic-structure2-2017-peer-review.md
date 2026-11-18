# CNN 與 Pooling：完整互審

狀態：**passed**  
互審者：/root/resume_transfer_peer_rl18

## 已讀範圍

完整讀過 83 段原片 ASR、53 頁官稿、53 張 PPT 與 17 則實質講者備註、44 頁助教教材、4 篇論文共 33 頁、3 份官方 API 正文及課程表。本文 66 節、40 題互動題、24 題開放演練與全部題解，以及 Notebook 40 格／20 程式格的程式與文字輸出均已逐項閱讀。

## 原尺寸圖像

57 張正文圖（32 張原片、5 張官稿／論文圖、20 張實算圖）與 13 張 Notebook 圖全部逐張檢視。另看過 46 張相關來源原頁，並將 Józefowicz Table 1 放大至 4 倍核對；可見值為 0.29292。正文圖說與來源、數值相符。

## 獨立數值

使用另寫的 NumPy float64 前向與反向計算，核對 28 個模型的 181 個保存 checkpoint、624 組 logits、112 組首步梯度、112 組首步 SGD 參數，另做 112 個座標的中央差分。2,999 組檢查／673,026 個值全部通過。

重算範圍包含各模型的全部保存前向、split CE／準確率、依 validation CE 選出的 checkpoint、參數量、首步梯度與 SGD 更新；28 次首步更新獨立重算。作者主訓練與新 seed Notebook 共 13,200 次更新保留原輸出。數值詳細結果見同 base 的 -peer-numerical.json。

## 來源重點

- Stack 的控制器循環項依原論文式 (6)；玩具任務 R=0、Counting 去掉 Stay，Table 2 同時包含已見與更長測試長度。二進位加法輸出順序及 PTB 118／115 的條件均對回原文。
- 官稿 L2 Pooling 的 1/k 位於根號外；與 RMS、向量 L2 norm 的比例和梯度已核。TF SAME、VALID 的尺寸公式、stride、通道順序與歷史 TA 程式亦已對照。
- Maxout 的兩個單位逼近敘述保留 compact domain 與可增加 affine branches 的條件。圖中的負值輸出符合定義。
- CLDNN 的 16 kHz、400／560／40、161×40、pool→ReLU→log、filterbank 三面板、各層配置及 WER 表格均與原文一致。
- 平移、位置、有限四組詞彙 pattern 的三個實驗，保留所有 seed、validation 選模規則及實際結果。新 seed 73 的七個模型與圖均與保存權重吻合。

## 已完成修訂

1. 五個表格新增直接的 table-scroll 父層、tabindex=0、region 與標籤，並同步五份 part 檔。
2. 手設 Maxout 算例圖標題改為 **Three affine branches**，同步製圖程式並只重繪該圖；新圖已原尺寸檢視。

最新 KaTeX：146 式，0 error、0 warning。最後結構、圖片尺寸、連結與表格檢查見 -peer-final-qa.json。主代理接續正式整合與桌機／手機版面檢查。
