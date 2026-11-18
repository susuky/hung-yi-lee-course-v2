# Speech Separation 2020 主課互審

結論：通過，可與 HW3 一起整合。

## 閱讀與原圖

66 節、66 題、41 格 Notebook 已全文讀完。兩支影片的 110＋87 段字幕完整讀取，包含 one-and-rest 的現場問答。官方 SP(v3) 全 43 頁、16 頁非空 notes，以及六篇原論文共 52 頁均已讀完。

正文採用的 50 張原片幀與 10 張實算圖全部逐張以原尺寸檢視。SNR／SI-SDR 的原圖符號、IBM 色塊、Deep Clustering 的同群／異群目標、PIT 訓練切換、Conv-TasNet 的 hop 與視窗、2020 年版 Wavesplit 表格均與正文相符。

## 獨立計算

數值報告通過 2,690 項、6,091,438 個值。互審程式未呼叫作者的實驗函式，從原始 WAV、固定資料與保存權重重建結果：

- 以獨立 NumPy FFT／重疊相加重算 FSDD 的 IBM、IRM、PSM、來源波形及 SI-SDR 改善量。
- 逐步重算兩來源 PIT、固定 MSE、Deep Clustering 的 affinity／梯度／240 次 Adam。
- 重新產生全部 576 組合成資料，以純 NumPy 實作 encoder、gLN、PReLU、dilated depthwise blocks、sigmoid masks 與 decoder，核對保存模型的全部輸出。最大波形差 1.06×10⁻⁷，分數最大差 2.51×10⁻⁶ dB。
- 核對所有分組分數、配對、33 個起點裁切、感受野、mask 和與重建量，以及 14 段實驗音訊的實際 PCM 樣本。

測試集平均改善 14.48654 dB、改變基頻範圍後 4.84361 dB；96 筆一般測試皆改善，OOD 為 89 筆改善、7 筆退步。正文保留這些結果和資料條件。

## 音訊與檔案

另從 PowerPoint 的投影片順序、shape 位置與 relationships 核對 9 段原課音訊。第 14 頁的混音／藍色參考／紅色參考／藍色 IBM 輸出，以及第 33 頁的中文混音／TasNet 左右／Deep Clustering 左右均對上；9 段完整解碼無錯誤。各檔原長度保留，對應圖說正確。

86 條 KaTeX 全部可渲染。60 張圖片的尺寸、alt、圖說、首圖載入設定，16 個可鍵盤捲動表格，2 個可聚焦程式區塊、23 個音訊名稱及 98 個本地來源／素材引用均通過。Notebook 20 個程式格依序執行，無錯誤。HW3 路由指向同批已通過互審的草稿，由 root 一起整合。

## 已完成的修正

作者補入 31:03 的來源殘留問答，將視聽架構改成「各人臉與音訊先串接，再經共同融合網路」，並讓 LAB_X 同步控制模型、設定記錄及感受野。三處都已 fresh-read 驗收；預設權重與實際訓練結果維持原值。

## 記錄

- 數值：sources/notes/20261114-tenth-separation-2020-peer-numerics.json
- 閱讀與原幀：sources/notes/20261114-tenth-separation-2020-peer-reading.json
- 格式與引用：sources/notes/20261114-tenth-separation-2020-peer-format.json
- 原課音訊映射與完整解碼：sources/notes/20261114-tenth-separation-2020-peer-audio.json
- 獨立計算程式：.qa/20261114-tenth-separation-peer-independent.py

目前沒有待修項目。正式整合與桌機／手機頁面檢視由 root 接續。
