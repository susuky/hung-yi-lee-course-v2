# HW3 語音分離：獨立互審

結果：**通過**。審閱者：root，2026-11-14。

## 課文、來源與圖文

完整讀完41節正文、44題與所有題解，22段全片ASR及兩次局部補讀的27、23段。官方19頁PDF、19張PPTX與9頁實質notes均已讀；PIT、早期TasNet及Conv-TasNet共22頁原文已核對。原作業10個程式檔、479行實驗腳本，以及Notebook全部42格與輸出皆已讀。

18張採用原幀、9張實算圖已逐張原尺寸檢視，另核目前官方第16頁。830秒原片要求兩組都用PIT，現存官方PDF要求3-1關閉、3-2開啟；正文保留版本差異。資料頁可見ID與舊超連結目標、原fork的channelwise LN與論文cumulative LN、ReLU mask、residual架構、語句尾端補零、評分時重新配對及匯出head順序均有正確說明。

來源與閱讀路徑保存在同前綴peer-reading.json；採用原片為O5-L-rFakL0，官方課程為https://speech.ee.ntu.edu.tw/~hylee/dlhlp/2020-spring.php。

## 獨立數值

809項、12,754,800個值全部通過。檢查沒有匯入作者實驗模組，也沒有重新訓練。

- 用獨立NumPy投影式重算六組全部144句的四個來源分數、最佳排列、混音baseline、逐句與平均SI-SNRi；與原evaluate.log的四捨五入值一致。
- 六個保存checkpoint重新forward全部144句，與保存的估計波形一致；每組最佳epoch與驗證loss argmin、optimizer step及30輪訓練紀錄一致。
- 同形PIT開關模型的初始參數逐項相同；保存模型的參數均實際更新。
- 四點PIT例的固定與最佳配對loss、有限差分梯度均通過；gLN與channelwise LN的前綴實驗獨立重算通過。
- 參數量以層結構手算，34122、45514、38668相符；Decoder另以矩陣乘法與逐窗overlap-add重建，16113點例子的13點零尾端相符。
- 資料切分、原句與說話者交集、96/16/24句、總長和卷積感受野均核對。
- Bonus以normal equations重算兩個混音增益與各分一半殘差，對應保存的波形與1.389272→1.800320 dB改善量。

完整結果：sources/notes/20261114-tenth-separation-hw3-2020-peer-numerics.json。

## 修改後驗收

頻譜圖07補上共用−70至0dB色條，正文圖說、圖片寬高、report.json與Notebook內嵌PNG同步；原始數據及模型保持原實跑。21個音訊控制項補上名稱。重跑提示明寫N96替換既有N比較設定。490秒圖說改為上游專案頁面，與實際畫面吻合。

Notebook保留execution_count 1–21，0個錯誤輸出。最新格式檢查：12條KaTeX、27張圖、68個本地引用、15張表及5個pre通過。正式整合後接桌機與手機頁面檢查。
