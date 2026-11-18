# Attention 2018 全篇互審

**狀態：passed。** 85 節、24 道互動題與 48 道開放題及解答已讀完。正式整合以目前的 20261115-twentysecond-attention2018-lesson.json 為準，9 份 parts、3 份開放題來源與互動題來源均已同步。

## 數值

獨立核算合計 **19,997 組、36,325,999 個值、49 個保存模型**。45 個主模型與 Notebook 新 seed73 的4個模型全部納入。獨立 NumPy 前向、顯式反向與 Adam 首步，覆蓋全部保存 checkpoint、選定／最後模型的測試輸出、RNG 與資料重編碼。

原 float64 檢查有29組極小梯度的 Adam 精度旗標。獨立 functional float32 重播38個 Memory 模型後，保存梯度逐值相同，NumPy Adam 更新最大差 **5.99e-8**；原精度旗標保留於模型報告。六種機制、bAbI資料與案例另核205組21,449值，最大差 **1.94e-6**。

Task2 epoch8與epoch80的accuracy／CE不同走向、Task16 white減gray為−0.146760、Stack seed29長度32的7,579/8,192逐位答對與4/256整串答對，均與保存權重一致。Notebook四組新訓練的2,070次更新與主97,020次更新完整保留；互審沒有新增訓練。

## 閱讀與圖片

全片76段ASR、22頁官方PDF、22張PPT、11則speaker notes、HW2-1共35頁已完整讀取。本人逐頁讀完9份原文115頁；Transfer獨立讀完FusionNet20頁與R-NET11頁，其報告與fresh修訂已讀，合計11份146頁。

62張正文圖、15張Notebook PNG、22張官方原頁、28張另外選出的論文關鍵原頁，全部真正逐張原尺寸開圖。Transfer另核11張FusionNet／R-NET原頁。兩張重畫熱圖已重新開圖。各次讀取的路徑與WebCodex job存於peer-native-review.json。

## 已同步的修正

- ReasoNet先問停止門，繼續才做attention與state update；正文與第19題分列停止步號期望2.12、額外讀取次數期望1.12。
- 成本例按每個停止決策步計費；若按額外讀取計費，目標多出常數0.05，梯度相同。
- SQuAD編碼器每向128維、控制器256維；圖任務為抽邊後去除重複。
- MemN2N位置／時間／訓練設定引p5；BiDAF配對式p3、Q2C式p4；Spatial max／softmax引pp6–7。
- R-NET self-matching的額外input gate與起點摘要→GRU→終點流程補入正文與練習26。May2017原始11頁技術報告此次已成功取得。
- 原片500秒alt改為配對分數；740秒圖說對準已出現的黑色Hopping箭頭。
- Stack混合圖前三欄明列候選值與混合權重；NTM寫入、Stack混合兩張熱圖的數字改成有足夠對比的顏色，數值不變。
- 開放題9／19／20／24、正文、全部parts與來源題庫同步。Notebook僅改第18格說明，15張已執行輸出保留；兩張重畫熱圖未被Notebook引用。

## 最終檢查

424組KaTeX：0錯誤、0警告；132個本機引用全部存在。79段parts與主稿相同，48個開放題及24個互動題來源相同。62張selected圖的alt與尺寸對上正文。Notebook39格／19程式格全部有執行紀錄、15PNG、0錯誤。

Root接續正式整合與桌機／手機實測。
