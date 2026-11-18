# Activation functions：root 交叉審閱

- 審閱日期：2026-11-10。
- 正式稿：content/lessons/activation-functions.json。
- 正式稿 SHA-256：7d503269acff8d989108412bc04a756ffc8530a0c7bf1ca6ff389a639535c06f。
- root 完整讀取 24 節與 16 題；正式稿和已讀草稿的差異逐項核對，包含圖說的數學定界符、j^\ast、snippet 語言 class 與 ready 狀態。
- 程式 experiments/math_activation_examples.py 共 348 行已完整讀取；SHA-256：4dd91bf1ddf62d50215964301cad181c1657905680a084ce7c32a55e0e92b7f7。
- results.json 共 1780 行、16 組計算、83 項核對已完整讀取；SHA-256：42e8e6cf13001e73d448897941268dd03491afdc0991387a25a4b10b1289a316。
- 已核對十層 sigmoid 梯度鏈、完整 ReLU 反向與有限差分、kink 的實作約定、200 步 inactive-unit 訓練、PReLU 斜率更新、Maxout 上包絡、SGD、原片前向數字與本文補上的相容權重、He 初始化二階矩，以及 BCE/MSE 輸出梯度。
- Maxout 兩個外側分支的隱藏交點已從 -.2 修正為 +.2；該點外側值皆為 -1.4，中間分支為 .2，確實不形成輸出折角。
- root 實際檢視 activation-curves.png、maxout-envelope.png、inactive-unit-training.png 三張實算圖，以及原片 frame-001655.webp、frame-001948.webp。
- 原始來源另由作者完整讀取：影片 xki61j7z-30 的 1807 段公開字幕（00:00–86:02.8）與 52 頁課程 PDF；作者逐張檢視候選關鍵幀。
- root 另讀 He et al. 1502.01852v1 §2.1–2.2 與式 2/3/7–15，以及 Goodfellow et al. Maxout Networks §2–4；PReLU 梯度、二階矩、Maxout 定義與模型平均條件相符。
- 作者 render 紀錄 sources/notes/author-math-activation-functions-render-check.json 已實讀：302 個 KaTeX 公式、61 個本機引用、兩段實跑 snippet、HTML 保留與控制字元檢查通過，無 issues。
- 內容交叉審閱：通過。手機與桌面瀏覽器檢查由 root 維護於後續 browser review。


## 瀏覽器後修訂

練習第5題的題幹與解析移除純文字欄位內的 code 標籤，保留 max(dim=-1)、amax 與全部數學。root 將正式稿與前一版逐欄比較，只有這兩個字串改動；正文、選項、正解與數值不變。手機正文24節／18圖已驗證全部載入、0數學錯誤、0整頁橫向溢位；修後練習另作實際點擊驗證。
