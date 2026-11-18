# Network Compression 2019 全篇互審

全篇互審通過。已讀84節、24題互動題與48題開放題解，逐張檢視93張正文圖與17張Notebook輸出圖。原來的主訓練、追加實驗與新種子輸出均保留。

## 來源與圖文

六支原片的131段完整ASR與52段補轉錄都已通讀。官稿34頁PDF、34張PPT與17則實質備註，連同2019 HW8的31頁／31張、報告題目、官方說明、FAQ、sample與檔案大小程式，全數核對。

16篇原論文共214頁採兩人分工：本代理完整閱讀7篇115頁，另看32張關鍵原頁；root完整閱讀9篇99頁、36張原頁，並獨立核對相關28節正文。兩份來源報告與root正文報告均納入通過紀錄。

正文採63張原影片影格、27張實算圖與3張原作業圖。圖說已修到實際畫面：紅箭頭是負梯度；570秒畫的是主幹下方兩個分類器；690秒只顯示depthwise的18，pointwise的8由相鄰圖與正文推算；出口圖左側是百分比、右側是累積路徑MAC。最後修訂的色階、標題與刻度均重新開圖確認。

## 獨立數值

- 作者保存44組真實資料模型，共63,920次更新。
- 覆核724個保存停點、680個保存完整前後權重／梯度／Adam狀態的更新。
- 合計27,687組、1,852,602,030個數值比較，未解差異0。
- 未保存中間全權重的更新，依各輪停點、首批完整更新與保存量測核對；完整覆核範圍記在數值報告。
- 116個float32／float64差異已用保存計算路徑與獨立64位元計算逐項定位，另1個二次式乘法次序差異以精確算式確認；原輸出未改。

涵蓋標準／depthwise CNN、通道實體切片、共同mask與初始化／排列、T=1與T=4蒸餾、凍結主幹提早退出、24份量化實檔讀回、12份稀疏格式、SVD分類器、原機制與Notebook新種子實驗。

## 保留的實驗結論與來源條件

T=4沒有提高三個種子的平均準確率；單張CPU上的depthwise較慢；小模型int4讀回可能大幅掉分；rank10兩因子表示增加參數；validation選出的早退規則在test上有更大的準確率差距。每個結果都附原資料、選模方式與計算範圍。

Lottery的50,000步明列附錄G全連接LeNet；structured-sparsity速度旁列原始錯誤率；Shallow mimic標準化屬另試的設定；原蒸餾未見數字3實驗保留test選擇bias+3.5的步驟。Adaptive、MobileNet、SqueezeNet與MSD的頁碼、比較對象和實際架構條件已按root原文複核修好。

## 最後檢查

9份parts、題庫與selected素材記錄一致。141個本機連結、47個來源檔、93張圖片尺寸與載入設定、23張可鍵盤捲動表格均通過。HTML解析後133式經KaTeX檢查，錯誤0、警告0。Notebook共41格／20個程式格、17張PNG、0錯誤；顯示刷新新增訓練0次。

## 紀錄入口

- reading：sources/notes/20261116-twentyninth-compression2019-peer-reading.json
- primary_reading：sources/notes/20261116-twentyninth-compression2019-peer-primary-reading.json
- native：sources/notes/20261116-twentyninth-compression2019-peer-native-review.json
- numerical：sources/notes/20261116-twentyninth-compression2019-peer-numerical.json
- structure：sources/notes/20261116-twentyninth-compression2019-peer-structural-qa.json
- katex：sources/notes/20261116-twentyninth-compression2019-peer-katex.json
- edits：sources/notes/20261116-twentyninth-compression2019-peer-body-edit-log.json
- root_source：sources/notes/20261116-twentyninth-compression2019-root-source-peer.json
- root_body：sources/notes/20261116-twentyninth-compression2019-root-body-peer.json

正式網站接入與桌機／手機畫面由root接續。
