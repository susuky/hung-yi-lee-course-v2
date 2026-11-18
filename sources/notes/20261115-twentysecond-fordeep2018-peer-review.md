# ForDeep 2018 完整互審

**通過。** 78 節、24 道互動題、48 道開放題、78 張正文圖與 44 格 Notebook 已完整互審。

## 閱讀與原尺寸圖像

已讀原片全部 144 段轉錄、35 頁官方 PDF、35 張 PPT 與 17 則講者備註、7 份原論文與附錄共 177 頁。另完整核讀 BatchNorm1d／SELU／AlphaDropout 官方 API 與 SNN README。HW1-1 的 32 頁、HW1-3 的 30 頁及 30 張 PPT 沿用此前本代理完整閱讀紀錄。

49 張採用原片圖、25 張計算圖、4 張論文頁及 21 張 Notebook PNG 均逐張原尺寸檢視。另讀 22 張關鍵論文原頁與 5 張 Keras 示範完整原幀。逐項紀錄見 20261115-twentysecond-fordeep2018-peer-native-review.json。

## 獨立數值

56,675 組核對、148,757,591 個值通過。涵蓋 27 組主模型、7 組機制實驗與 6 組 Notebook 新模型：獨立 forward/backward、首個完整 Adam step、各 epoch 與 split 預測、activation/gradient 統計、Highway lesion、BN 固定權重診斷與校正。

主模型保存 20,304 次更新，Notebook 新模型保存 768 次更新；逐更新紀錄均已讀取。獨立重播範圍詳列於 numerical report，包含起始／第一步及各保存狀態。45 處 float64 與 float32 累加差異以獨立 primitive float32 重播確認，對應輸出最大差為 0。

BN、AlphaDropout 的低準確率、SELU 小尺度初始化的不穩定及 Highway gate bias 的差距均保留。主模型與 Notebook 權重、程式碼、數值輸出未改動。

## 已同步的關鍵修訂

- **Grid LSTM priority：指定方向最後更新。** 原論文 PDF 第 5 頁先算其他方向，再把這些新 hidden 併入指定方向的輸入。正文、MC21 題解、Notebook 第 22 格已一致。共同舊 hidden 輸入的雙方向算例也已明寫。
- Grid 方程補出時間方向 output gate。課堂採 h=o⊙tanh(c)，原文第 3 頁式 (1) 印作 tanh(o⊙c)；兩式數值對照保留。
- SELU 定義改引第 3 頁，Gaussian moments 第 4 頁，Grid 各方向記憶與 priority 第 5 頁。
- 原片比喻是紙杯電話線，相鄰話筒要接在同一高度；修正原先拉繩敘述與兩張 alt。
- BN 原表第 7 頁的 Max accuracy 是最高 single-crop validation accuracy，正文與兩張圖說一致修正。
- BN 同桌實驗圖補明第三柱使用固定 running statistics。noisy BN 圖說改成實際的訓練準確率與 activation 分布。Leaky ReLU／PReLU 改稱負半邊的斜率。
- Highway Jacobian 圖的 alt 改為兩種 bias 下三項分解與總和；有限差分核對保留於數值內容。

全部修訂已同步 draft、7 個分段、selected-assets／分段 assets；Notebook 第 6、22 格文字及 text export 同步。其餘 Notebook 程式與輸出保留。

## 最後檢查

正文 331 式與 Notebook markdown 60 式經 KaTeX 核對，0 error、0 warning。78 圖尺寸與 alt、全部 91 個不同本地 href、分段及題庫同步檢查通過。Notebook 44 格／21 程式格／21 PNG／0 error。

下一步由 root 接入正式講義並檢查桌機及手機版。
