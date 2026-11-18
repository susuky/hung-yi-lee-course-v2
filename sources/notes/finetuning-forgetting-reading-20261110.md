# 後訓練與遺忘：來源閱讀與作者覆核

- 講義：`finetuning-forgetting`，正式 ready，32 節、16 題。
- 正式稿：`content/lessons/finetuning-forgetting.json`，SHA256 `19b6509bd8bfab07e032adb67f44b20fcb694bc6612ed83a012b5e3f2b8c6c32`。
- root 全文、圖片與數值 peer 通過。由最終草稿 56372bb7e09964e52caf26baf31be284b55a866f4dd65a6b7d21713175dcd46e 正式化時只改 status。
- 保留原 8 個 anchors：two-skills、objective、lora、replay、synthetic、self-output、loss-mask、run，以及 forgetting 互動。
- 所有採用原片圖均可點本機原圖放大，圖說另有原片時間連結。

## 課程完整範圍

官方 2025 春課表：https://speech.ee.ntu.edu.tw/~hylee/ml/2025-spring.php

影片：https://www.youtube.com/watch?v=Z6b5-77EfGk

完整閱讀作者繁中字幕 1,834 段，0.000–4531.500 秒。原媒體 4531.800 秒、1280×720，26,009,834 bytes。字幕 SHA256：bdd43e1d921cd97e46cb05bb0121016ffdcbbe3793de90f6433579ed1bcc182b。

官方投影片 post_training.pdf 全 61 頁文字逐頁閱讀。PDF SHA256：f59f002e2567c5419b1b96b672a65e23a3f2614eea383da75906070f07accd96。逐頁圖已存 assets/slides/ml2025-post-training/page-001.webp 至 page-061.webp。

分段閱讀 checkpoint 保存實際 cue 起訖、PDF 範圍、原 process/cursor：
sources/notes/finetuning-forgetting-reading-checkpoint-20261110.json。

## 原片圖與實算圖

41 張候選原片圖已逐張以 1280×720 原尺寸開啟，採用 32 張。兩張傳回內容因工具輸出截斷而未顯示時，已重新由 store 顯示後才記為看過。5 張 contact sheets 沒有用作讀圖依據。

逐圖理由、採用段落與 SHA：
sources/notes/finetuning-forgetting-frame-review-20261110.json。

三張實算圖 weighted-objective、replay-rank-training、token-mask-gradients 皆已原尺寸檢視。replay 圖最後僅調整左圖 y 軸範圍，並重新查看新版；讀者可看清舊 loss 先上升、之後隨 replay 下降的曲線。root 亦獨立查看三張最新版圖。

## 原論文範圍與採用版本

| 論文 | 實讀範圍 | 主要核對 |
|---|---|---|
| LoRA 2405.09673v2 | 第 1–10 頁／共 39 頁 | rank 16/64/256、alpha=2r、matched-learning、任務差異 |
| LAMOL 1909.03329v2 | 第 1–8 頁／共 15 頁 | QA/LM loss、lambda=.25、gamma相對新資料量、Tables2–4；Table4 74.3 為任務專屬生成符號、gamma=.2 |
| SDFT 2402.13669v1 | 第 1–5 頁／共 15 頁 | 改寫/驗證/fallback、Table1與LoRA設定 |
| Selective Self-Rehearsal 2409.04787v1 | 第 1–7 頁／共 14 頁 | 新問題自答選擇、Table6相對百分比 |
| Teacher-language 2402.11192v4 | 第 1–9 頁／共 21 頁 | 教師資料、正確子集、minimum-change、Table5 |
| Scaling 2401.05605v1 | 第 1–7 頁／共 17 頁 | 相對base argmax的CE、rsLoRA與實驗條件 |
| DeSTA2 2409.20007v1 | 全 5 頁 | 實際audio+transcription輸入、凍結參數、48tasks、TablesI/III/IV |
| STM 2501.14315v1 | 第 1–10 頁／共 28 頁 | 固定reference、threshold、Table2、Figure3 |

LoRA v1 第 1–10 頁及 teacher-language v1 第 1–5 頁也曾讀作版本比對；正文實驗採與課堂圖一致的 LoRA v2、teacher-language v4。各原始 PDF、全文抽取、SHA 與精確 URL 收在 acquisition.primary_papers。

## 來源數字的處理

1. SDFT Table1：MagiCoder 後 OpenFunctions 3.6→8.0，差為 +4.4 pp；原箭頭印 +5.4。正文採欄位重算並在 3389 秒圖說標明。
2. SSR Table6：第一列為原分數，其後為相對百分比。44.7×(1−.31)=30.843；44.7×(1−.058)=42.1074。
3. LAMOL：課堂完整表 2378 秒與論文 Table2 的 GPT-2 SQuAD 為72.3，Other為75.5。採完整表原幀。五任務74.3/74.5/76.6在Table4，其中74.3使用任務專屬生成符號、gamma=.2；方法為§§3.1–3.3，top-k20設定見§4。
4. Scaling：課堂圖橫軸由左向右遞減；forgetting loss 是相對base預測的交叉熵，base自身通常亦大於零。ARC名稱使用AI2 Reasoning Challenge。§3.1 ARC對照為6400筆OpenOrca、200更新；§§3.2–4主曲線為260步，分析排除前50暖身。
5. STM v1 Eq1排版缺負對數；正文採正確CE定義。Table3與Table2有多處數字不合，正文正式表採Table2。Figure3右下圖標BIRD，而圖說與§5.1列MBPP；在4408秒圖說說明。
6. STM固定初始reference；保留target token的mean與空mask跳過更新是本篇明定實作，未歸給未核對的官方程式。
7. DeSTA2實際選48語音分類任務；benchmark介紹55與phase2不同範圍。caption-only 56.78與後續任務內微調74.45分列；student實際亦有Whisper轉錄文字。
8. DeSTA2 TableV的2.8秒音訊/2秒計算差異已讀；正文使用資料流與評估表，未採該語速作成功例。

## 實跑與數值覆核

主程式：experiments/finetuning_forgetting_examples.py。

原實跑 SHA：ffef20667e67410e8ee3b326585bf8909452cdab95765f7f32a31b539e344d80。
現行 SHA：5df9e2f96fb1338fd694d85f82bcf8121f482935bb0866b760431e414a26b506。

差異只有 docstring 範圍與 replay 圖 y 軸，數值/訓練程式不變。原 process 995ed64306c14d44a31f19a0e6029a1e，exit0，cursor815，輸出讀完。重畫圖的 process cfcc6dfccc324914b1fb3e861024df5c，exit0，cursor204。

結果：experiments/output/finetuning-forgetting/results.json，2018行，SHA ed4f7e84119bada078c926da86b2c1d34a1ad9a886328ebc437083cdfbd278e8。所有語義群組、六組8×8 delta、奇異值、21筆trace逐組讀完，27 checks全過。

六組實驗固定400步×64筆。new-only新曝光25600；replay新19200、舊6400。64個等權Rademacher組合訓練，4096個獨立Gaussian組合評估。rank1的0.5與new-only舊loss0.625為母體／等權組合解析值；.483與.628449為有限heldout的實值。

Math peer：
sources/notes/math-cross-finetuning-forgetting-20261110.md，SHA39dd189bfe62486a55645e0953079e9e005a84d2713fb2f4abe09376263cd58f。

獨立證據：.qa/math-finetuning-independent-review.json，82項通過，包含保存權重的loss/SVD重算、LoRA兩步梯度、token前文梯度與分母。未重跑訓練。

## 渲染與連結

.qa/finetuning-forgetting-render-check-20261110.json 已用專案內KaTeX實際渲染170式，32節、16題、35圖、127個內文引用；HTML解析前後公式相同，無缺檔／缺lesson／KaTeX錯誤。正式路徑與SHA已更新；process 61a4a6774c55420283210708778b1566，exit0、cursor580，輸出讀完。

## 最終交叉校閱

sources/notes/root-finetuning-forgetting-peer-20261110.md，SHA 8841719fe5e932da9ac623429983c713c748ce30b458eabde242685ac392e9b4。root 完整核32節16題、全部數值群組與八篇原論文指定方法/表格，另實看原幀652/1446/1680/2378/4120/4408與三張實算圖。修正Scaling的200/260步範圍，以及LAMOL Table4與方法章節定位後通過。
