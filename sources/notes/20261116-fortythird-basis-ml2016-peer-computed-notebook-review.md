# PCA 與 NMF 圖像及 Notebook 獨立互審

狀態：**passed**。

已完整讀完 Notebook 的39格、19格程式、全部文字輸出與16張原尺寸PNG，並逐張核讀19張正文圖（18張計算圖、1張資料示例）。製圖程式、圖說與alt亦已全文對照。Notebook原執行沒有錯誤輸出，全部19格程式通過語法編譯。

## 圖面與圖說

面積平均的灰階與權重、PCA投影殘差與共同色階、非負錐的刪欄範圍、相依字典的係數族、乘法更新、驗證曲線、測試比較、Gram與尺度介入都與保存數字一致。32個成分圖、重建圖和最近鄰示例的排列及標籤清楚。

圖11的個別seed小點出現在右邊正確率面板，圖說已改成「右圖小點為各seed」。圖08左面板圖例已置中上方，原始圓點與query叉號完整可見。Notebook第11格的圖軸依生成向量與目標自動決定，改成(3,-2)也完整顯示。

## 可改參數的實際操作

另在獨立直譯器執行原Notebook的自訂格，26項檢查全數通過：K=2、三種刪欄、遠端目標、T=1.5、正係數疊圖、三步新圖編碼、換測試圖片、統一成分縮放、全黑與手改直條圖片。執行沿用原格程式，沒有執行字典訓練格21或保存格37，原Notebook輸出與模型檔保留。

新seed73的NMF係數／Gram結果為235／234張正確（共300張）。第31格預設query是6，原係數最近鄰選6，縮放後係數與Gram都選0；這個實例與總表一起保留。

## 獨立數值與來源

完整數值報告核過816個陣列、20,300,742個保存值、1,564組與31,595,724個比較值。SpaSM24頁及兩篇Lee／Seung共11頁的來源核讀另有完整紀錄。正文與原講者幀的全文互審由root另行收束。

- [20261116-fortythird-basis-ml2016-peer-numerical.json](20261116-fortythird-basis-ml2016-peer-numerical.json)
- [20261116-fortythird-basis-ml2016-peer-notebook-controls.json](20261116-fortythird-basis-ml2016-peer-notebook-controls.json)
- [20261116-fortythird-basis-ml2016-peer-spasm.json](20261116-fortythird-basis-ml2016-peer-spasm.json)
- [20261116-fortythird-basis-ml2016-peer-nmf-sources.json](20261116-fortythird-basis-ml2016-peer-nmf-sources.json)

全部35張採用圖的逐張路徑與尺寸、39格Notebook及26個操作結果，見同名JSON。
