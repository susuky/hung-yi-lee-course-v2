# 第 165 批獨立審閱

狀態：passed；作者 continue109_author，審閱 continue106_author_resume。

## 來源與正文

完整讀取英文影片 662 cues、43 頁 PDF 的全文與每頁原圖、雙語官方 Notebook 各 117 格（各 59 格程式）、原講義 74 節與 90 題、33 格本地跟做本全部來源及文字輸出。540 秒採用原幀已原尺寸核對。

三處增補準確指出英文操作入口、cell 53 的 query／key 下半部標示，以及 cell 63 helper 定義與呼叫都要取消註解的步驟。原片的類別、FFN 1024、兩側四層與呼叫箭頭均與圖說一致。2021 課表原六連結、既有 row/material owner 保留，新的 Part 2 由第 167 批處理。

## 獨立計算

98 項通過：雙語 59 個 code cells 的可執行 AST 一致；執行原 helper，核對 13 個 Transformer 設定及 head 維度；直接執行原 AttentionLayer，以獨立逐分量矩陣乘法、softmax 與加權 context 核對兩個原小例及第三組多步、多 batch、異寬特徵與不同 padding mask。第三組輸出最大差 3.12e−9、權重最大差 4.01e−9。

## 候選與保留

232 項 fresh 比對通過。74 節、90 題及 101 張舊圖完整保留；新增一張原幀後為 102 圖，來源卡 28→29。三段中的本地下載與 SPA 內鏈均接到實際檔案或 section。新增文字沒有 KaTeX 公式。

沒有待修項目。原片/字幕未重取，訓練未重跑，正式內容未修改。詳見同批 peer-source-reading、peer-numeric、peer-candidate-review JSON。
