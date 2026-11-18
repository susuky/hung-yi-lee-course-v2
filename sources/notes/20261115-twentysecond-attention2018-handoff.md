# Attention 2018 作者交接
已完成 **85 節、24 道互動題、48 道開放練習、62 張正文圖**。圖為33張原片、26張實算、3張論文原頁；全部已逐張原尺寸檢視。來源讀取：完整35分40秒原片76段ASR、22頁PDF、22張PPT及11則notes、11份原文共146頁。R-NET採官方11頁技術報告的完整網頁擷取，另外10份保存PDF。

## 固定成品
- draft：sources/notes/20261115-twentysecond-attention2018-lesson.json
- reading：sources/notes/20261115-twentysecond-attention2018-reading.json
- selected/native：sources/notes/20261115-twentysecond-attention2018-selected-assets.json、20261115-twentysecond-attention2018-native-review.json
- Notebook：notebooks/20261115-attention2018.ipynb（39格／19程式格／15PNG，0 errors）
- 作者檢查：sources/notes/20261115-twentysecond-attention2018-author-checks.json（418式KaTeX零錯誤零warning、129本地連結存在）

## 實驗
45組主訓練，共97,020次更新；Notebook另做4組seed73，共2,070次。36組bAbI完整保留同一讀取次數的負結果與全部seed。Stack用RNN48、Stack48、RNN58各3seed，保留長度外推成功與失敗。原始批次、權重、第一步梯度、逐epoch指標、test logits與attention皆保存。

## 主要來源修正
MemN2N採內積；NTM採cosine。Spatial貓圖Figure4為one-hop evidence／attention兩支線，Figure5才是兩hop；96%對應紅方塊相對貓位置的合成任務。NTM多head先全部erase再全部add。參數共享只保持參數數量，計算深度仍改變。兩個長曲線圖已加seed線型，Notebook只重新執行相關載入與顯示格，沒有增加訓練。

Gated代理接完整互審；根代理接正式整合與桌機／手機檢查。作者接續Learning2learn完整互審。


## 獨立全篇互審已通過

報告：sources/notes/20261115-twentysecond-attention2018-peer-review.json／.md。19,997組、36,325,999值、49模型全部通過；62正文圖＋15Notebook圖已逐張核對。來源、ReasoNet步序、圖說及兩張熱圖修正已同步。424式零錯、132本機引用有效。Root接正式整合與桌機／手機實測。
