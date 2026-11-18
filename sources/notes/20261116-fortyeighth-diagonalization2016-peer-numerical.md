# 對角化 2016：完整獨立數值互審

狀態：**passed**。

原主實算、Notebook seed73 與46個自訂陣列全部通過，共 1,620 陣列、49,177 保存值；獨立核算 7,814 組、119,467 比較值。138份完整消去共733次列操作逐步核對，另核自訂選定步驟。兩批各12個新矩陣全部重新求特徵空間。

核算使用獨立 SymPy 及 NumPy；每個保存陣列都有數學對應。精確矩陣、實際存入的浮點輸入、兩條浮點運算路徑均分別核對。原主程序執行0次，訓練更新0次。

## 主要結果

原課三階矩陣的座標與輸出完整吻合。同一特徵空間內換基底保留純量作用，欄排序必須同步重排特徵值。Study／FB由全Study出發，第23步首次TV<0.01；自訂alpha=2/5、beta=1/5的預設例第5步達標。Speyer正值雙隨機矩陣雖缺少一個特徵方向，第二次作用已將所有機率起點送到均勻分布。q=54時以實際存入矩陣為基準，直接第100次冪的右上角100與浮點對角路徑0都保留原值。

## 分報告

- 20261116-fortyeighth-diagonalization2016-peer-numerical-main.json
- 20261116-fortyeighth-diagonalization2016-peer-numerical-notebook-seed73.json
- 20261116-fortyeighth-diagonalization2016-peer-numerical-notebook-custom.json

61個實際Notebook控制案例、24張主圖與19張Notebook圖，另見 computed-notebook-review。完整逐項數值見各分報告JSON。

## 輸入捨入欄位的實際定義

原 input_rounding_max_error 欄位先把理想與存入矩陣的兩個精確冪次各自轉成 float64，再計算最大差。q=54、k=100 時，這個保存值約為 2.700062395889e−13；直接用分數相減，右上元素的差為 Σ(j=0..99)(1+2^-54)^j−100，約為 2.74780198594726742e-13。兩個量在報告中分列；原數據保持。
