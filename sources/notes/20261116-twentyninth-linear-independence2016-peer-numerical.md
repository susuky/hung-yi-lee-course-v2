# 線性獨立與解的個數：獨立數值互審
狀態：passed。639 組檢查、48,747 個數值，無未解差異。

獨立程式用行列式子矩陣判 rank、Cramer 法求座標與解析核方向核算，未匯入作者實作。主資料的 12 個原矩陣、64 個欄子集、15 個系統及 729 個 2×3 整數矩陣全部吻合。

Notebook 的 94 個主陣列與完整 JSON 重算結果逐項等於已審主資料。seed73 的 12 個新 3×4 矩陣、300 組解、24 個新增測量系統、12 個矛盾系統及三個量測陣列也全部通過。全部保存陣列共 198 個、48,420 值；檢查總值另含獨立乘法與核方向檢查。

最短解解析式是 t=−1/3、x=(2/3,2/3,4/3)、平方長度 8/3。圖上 241 點是曲線取樣。主資料浮點乘法的最大差 1.4210854715202004e-14；新整數例子與 Notebook 重算逐項差 0。

主實算與 Notebook 均為 0 訓練更新。作者原資料保持不變。

## 分段報告
- sources/notes/20261116-twentyninth-linear-independence2016-peer-numerical-main.json
- sources/notes/20261116-twentyninth-linear-independence2016-peer-numerical-notebook.json
- sources/notes/20261116-twentyninth-linear-independence2016-peer-numerical-notebook-followup.json
