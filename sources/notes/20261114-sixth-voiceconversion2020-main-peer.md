# Voice Conversion 主課獨立互審

- 審查者：final_links_images
- 日期：2026-11-14
- 結論：**通過，可整合。**
- 草稿：sources/notes/20261114-sixth-voiceconversion2020-main-lesson.json
- 範圍：38 節正文、40 題與題解、26 張原片幀、6 張實算圖、5 段音訊、Notebook、實驗程式、論文與官方教材。
- 本次只新增 peer 報告、獨立數值程式與數值記錄；正文與 Notebook 的修正由作者 fresh-read 後寫入。

## 已讀來源

1. Jj6blc8UijY 的完整 93 段 ASR，00:00–44:35.31；原片 44:37.10。主課至官方投影片第 25 頁，片尾邀請提問後結束，沒有後接的問答段落。
2. 官方 sources/text/dlhlp2020-voice-conversion-v3.json 第 1–25 頁全文，與該片內容逐段對照。
3. sources/text/vc2020-one-shot2019.json 第 1–5 頁全文；核對 §2 的 unit-variance posterior、IN/AdaIN、§3 的 dropout/權重/訓練設定與 §4 的 speaker probe、unseen-speaker 切分。
4. sources/text/vc2020-disentangled2018.json 第 1–5 頁全文；核對第一階段的分類器負號與交替更新、第二階段 residual generator/discriminator 的角色。
5. sources/code/dlhlp2020-jjery2243542-adaptive_voice_conversion 的 README.md、model.py 全 395 行、solver.py 全 119 行、config.yaml、inference.py。
6. experiments/voice_conversion_2020.py 全 263 行；notebooks/20261114-voice-conversion2020.ipynb 全 16 格，包括 10 個已執行程式格及保存的輸出類型；experiments/output/voice-conversion-2020/results.json 完整數值。

官方課表已確認為 DLHLP 2020 的 3/25 Voice Conversion 1。兩篇論文的原始 arXiv 頁面亦已核對標題與版本。

## 獨立數值

參考程式：.qa/20261114-sixth-vc-main-peer.py  
記錄：sources/notes/20261114-sixth-voiceconversion2020-main-peer-numerics.json  
程序：30d4d24144184d708ab0997cbb808c56，exit 0，輸出已讀完。

**54 項計算通過。** 手算使用 Fraction；模型部分沒有呼叫作者的 model/forward，而是另寫 NumPy float64 的零補邊卷積、tanh、線性層、時間方向 normalization，讀取兩份已保存權重，並使用公開 seed 733 重建測試輸入。模型量與 JSON 的差異符合 float64／float32 運算差異；包含手算與參考值的最大絕對差為 2.29×10⁻⁷。

| 項目 | 獨立計算 |
|---|---:|
| [1,3,5,7] 的平均／母體變異數 | 4／5 |
| IN 後四個值 | −1.3416407865、−0.4472135955、0.4472135955、1.3416407865 |
| γ=2、β=10 的平均／變異數 | 10／4 |
| 複製來源的理論轉換 MSE | 2.0725 |
| Raw AE 來源重建 MSE | 8.4806143×10⁻⁷ |
| Raw AE 轉換 MSE | 2.0724960581 |
| IN/AdaIN 來源重建 MSE | 0.0006678693 |
| IN/AdaIN 轉換 MSE | 0.0004444933 |
| 每模型可學習參數 | 820 |

同時核對：正仿射不變性在 ε=0 時成立、負尺度翻號、含 ε 的輸出變異數 v/(v+ε)、時間順序保留、IN 後立即平均近零、六項模型指標、五個 α 的平均與標準差。參數數量分成 208、196、216、200；兩個模型的學習層、初始化與訓練輸入相同。資料生成式明確讓風格落在通道均值與正尺度上，正文已交代這個設計條件。

原論文 unit-covariance Gaussian 對標準常態的 KL 為 ½‖μ‖²；目前 solver 實際使用 0.5 * mean(exp(log_sigma)+mu²−1−log_sigma)，並以 20,000 次更新將 KL 權重拉到 1。正文對 posterior、dropout、pre-activation normalization 與 KL annealing 的比較符合目前保存的原始碼。

## 圖片與音訊

26 張原片幀逐張原尺寸檢視，均為 960×720：

15、210、470、660、790、920、1080、1210、1280、1350、1425、1490、1550、1615、1690、1830、1970、2080、2120、2240、2300、2420、2480、2540、2600、2650 秒。

六張實算圖全部原尺寸檢視，圖中趨勢、數值、圖例與正文相符。兩個模型的重建訓練曲線使用對數軸；轉換圖保留 copy-input、raw AE 與 IN/AdaIN 三組結果。四通道圖可辨識來源、真值與兩模型；插值圖的線性平均來自固定內容與線性 γ／β 輸出；合成音圖涵蓋完整 2.4 秒 F0 控制軌跡。

音訊核對方式：
- 四段 WAV 全部讀取 38,400 個 PCM sample，各為 16 kHz／單聲道／2.4 秒；峰值與 0.75 的差落在一個量化單位內，首尾樣本符合包絡。
- 原課 430–462 秒 MP3 以 FFmpeg 全段解碼，exit 0、無錯誤訊息；完整 ASR 的 433.81–460.24 秒含正常聲音與 Lombard 的兩個播放介紹，對應該片段。
- 本次沒有新增主觀聽感評分；正文的四段自製聲音特徵由合成器公式與 F0 曲線支撐。

## 作者已完成並經 fresh-read 確認的修正

1. 原論文 .746 組明列「內容 encoder 移除 IN、speaker encoder 加入 IN」，與 Table 1 三組設定一致。
2. Speaker probe 改為固定架構、訓練設定與資料切分，各種表示各自訓練分類器。
3. 210 秒 alt／圖說對齊該動畫實際出現的聲音身分與 personalized TTS；未把稍後才出現的 singing bullet 寫成當時可見內容。
4. 1350 秒刪除錯誤的「左邊」指向；1425 秒 alt 只描述已出現的兩個 encoder；1690 秒圖明列 B→B 重建，正文再解釋 A 內容配 B ID 的轉換。
5. 2650 秒圖與課堂描述改為未見說話者；已見／未見的並列對照另歸於原論文圖 3。
6. 口音轉換補上保留同一說話者音色、改變發音模式；資料增強補足乾淨→有噪與有噪→乾淨兩個方向。
7. 三表補 caption、thead/th 與可鍵盤捲動容器；pre 加 tabindex=0；AdaIN 長式拆行。
8. 40 題選項順序打散，fresh-read 每一題的正解文字均保持正確。
9. Notebook 末格直接指定將第 6 格改成 results = vc.run(steps=300)，再重跑後續結果與顯示格。

## 本地結構與數學排版

- 38 節、40 題；32 張圖片 width/height 全與檔案一致。
- 43 個不同本地引用全部存在。
- 首圖 eager，其餘圖片 lazy。
- 三張表都有 caption；三個捲動容器均有 role=region、tabindex=0、aria-label、overflow-x:auto。
- 1 個 pre 具 tabindex=0。
- 現有 KaTeX helper 檢查 110 條公式，0 errors。程序 63cb3b295625460099d2accc3f31394f，exit 0。
- 桌機／手機實際頁面與音訊控制列由 root 在整合後驗收。
