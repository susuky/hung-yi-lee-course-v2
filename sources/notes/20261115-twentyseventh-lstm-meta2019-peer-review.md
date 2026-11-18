# LSTM learned optimizer 2019：完整獨立互審

狀態：**passed**。審閱者：/root/resume_transfer_peer_rl18。

## 覆蓋範圍

- 全文 83 節：77 內容節、6 題組；24 互動題、48 開放題與全部解答。
- 三段原片 68 段完整 ASR、第三段 27 段 accepted 補辨識。
- Meta2 v4 全 30 PDF、30 PPT、15 則實質 notes；本課使用第 1–15 頁。
- Andrychowicz v2 17 頁、Ravi 原文 11 頁、Ravi 作者講稿 17 頁全文；作者 Torch7 原碼 20 檔 1,386 行。
- HW13 跨年延伸 12 PDF、12 PPT 全文。
- 71 正文圖、16 Notebook PNG、26 張關鍵來源原頁逐張原尺寸檢視。
- Notebook 45 格／22 程式格已執行，16 圖，零錯誤；本輪沒有重訓。

Ravi 原文使用官方 PDF 的完整網頁抽字。取得紀錄保留本地 PDF 403 狀態；原頁圖像檢視使用已取得的作者講稿與 Andrychowicz／官稿。

## 獨立數值

24 模型、12,000 outer Adam、720,000 task-inner 更新；58,765 組、104,583,208 值核對完成，未解決差異為 0。完整 NumPy 前向／手寫反傳、Adam、選模、基線、機制與長程回饋的計算順序差異，詳見同 base 的 -peer-numerical.json。

保留第 54 步開始超過 1e−6 的長程浮點回饋差異、原始 Torch 結果，以及 seed73 Gate 的尾端失敗：完整平均 3.2767、中位數 0.3340、最差任務 367.537、占總損失 87.63%。沒有刪除任務或改動保存模型。

## 內容修訂

- §2：原片 Init φ 對應本文 θ₀，本文 φ 保留給更新器權重。
- §26：修正維度轉移段作者碼路徑，補 model/lstm/。
- §32：作者組裝程式改連 meta-learner-lstm.lua。
- §33：gate 計算與前一步 preactivation 直接連 lstm-helper.lua，並保留組裝檔。
- §37：原片左右分別是 1-shot forget/input；作者投影片左右才是 1-shot/5-shot input gate。
- §47：ECDF 圖說明列相同 128 任務乘三個 seed 的 384 配對。
- §58：訓練固定風格；測試包含新風格與 128×128，對回 Andrychowicz p8 Figure8/9。
- §62：線代延伸改連已正式完成的 vectors-matrices-products-2016。
- §69：補明普通 SGD 梯度位於 row space，null-space 分量維持初值；LSTM 增量／逐座標縮放可改動。
- §73：改為『右圖保留到第 50 步，能看見誤差快速放大後，長時間維持在高位。』，對齊實際尾端曲線。
- §metadata：Metric 正式 ready，將 metric-meta-learning-2019 從 pending_related 移入 related。
作者完成的相關修圖也已讀取最新版本：以零為中心的轉移色階、長程圖標題與座標、避開數據的圖例，以及 Notebook 對數軸。

## 最後檢查

196 式 KaTeX：零錯誤、零 warning。157 個本地連結及 71 個圖片引用均存在，圖片尺寸／alt／載入方式正確。6 個講義路由、17 個可聚焦捲動表格、9 個分段稿與定稿同步；24 題答位每個位置各 6 題。Metric 講義完成後，延伸欄位已移入 related。

完整記錄：-peer-reading.json、-peer-native-review.json、-peer-content-qa.json、-peer-math-qa.json、-peer-numerical.json。網站整合與手機／桌機 UI 由 root 接續。
