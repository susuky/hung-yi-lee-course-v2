# 對角化 2016 作者交接

正文已固定為 **70節、60題、56張圖**。64節主文接6組完整詳解，題庫另有24題互動選擇題。Notebook共有43格、21格程式與19張實際輸出圖。

## 入口

- 正文：sources/notes/20261116-fortyeighth-diagonalization2016-lesson.json
- 分稿：sources/notes/20261116-fortyeighth-diagonalization2016-part01.json 至 sources/notes/20261116-fortyeighth-diagonalization2016-part07.json
- Notebook：notebooks/20261116-diagonalization2016.ipynb
- 來源閱讀：sources/notes/20261116-fortyeighth-diagonalization2016-reading.json
- 原尺寸圖像：sources/notes/20261116-fortyeighth-diagonalization2016-native-review.json
- 完整交叉審讀：sources/notes/20261116-fortyeighth-diagonalization2016-peer-review.json
- 獨立數值：sources/notes/20261116-fortyeighth-diagonalization2016-peer-numerical.json
- 計算圖與Notebook：sources/notes/20261116-fortyeighth-diagonalization2016-peer-computed-notebook-review.json

## 內容與實算

完整保留原課非零平方為零矩陣、三階特徵基底與Study／Facebook轉移例。正文補齊第一相依前綴、各特徵空間整組基底的獨立性、幾何與代數重數界、數域條件，再推矩陣冪、一般總量與第23步混合門檻。Speyer的正雙隨機反例依原始回答引用，兩步到均勻分布的推導已逐項保存。

主seed48與Notebook seed73及自訂題共1,620陣列、49,177保存值；獨立審查7,814組、119,467比較值通過。完整138份消去含733次列操作，自訂題另重播3個指定步驟。新增訓練0。

q54的兩個差值已明列計算次序：原保存欄位先轉float64再相減約2.7000624e−13；精確分數相減另約2.7478020e−13。第100次方兩路圖與Notebook均顯示原始保存結果。

## 最後檢查

797式KaTeX零錯零警告；63個本機引用存在；7份分稿與正文一致；56張圖不重複、只有首圖eager。作者逐張看完32原幀、24實算圖及19張Notebook圖。獨立審查亦看完全部計算圖與Notebook，並實際操作61個控制情境。

本批以目前fresh JSON及已執行Notebook為準。正式網站、共用目錄與瀏覽器檢查由root接續。
