# PCA 與 NMF 獨立數值互審

狀態：**passed**。主模型、seed 73 Notebook、小矩陣機制與 Notebook 自訂算例全部核對通過。

| 範圍 | 保存陣列 | 保存值 | 比較組數 | 比較值 |
|---|---:|---:|---:|---:|
| 主模型與資料 | 541 | 17,838,625 | 1,110 | 28,014,547 |
| Notebook 新模型與資料 | 184 | 2,430,061 | 324 | 3,549,050 |
| 主機制算例 | 52 | 3,295 | 82 | 3,341 |
| Notebook 自訂算例 | 39 | 28,761 | 48 | 28,786 |
| 合計 | 816 | 20,300,742 | 1,564 | 31,595,724 |

## 方法與實際覆蓋

從原 MNIST 陣列重新取出種子決定的切分，使用整數區間重疊公式核對 28→16 面積平均。PCA 以協方差特徵值、特徵方程與正交條件核對完整分解，再重算投影、重建、變異比例及最近鄰。

NMF 按原論文的 V=WH 方向重新寫乘法更新，以保存檔中的 C、D 轉置做對照。11 個字典的 135 個保存停點、33 次完整首三步更新、全部固定字典編碼、dev 選模與 test 結果均通過。固定字典編碼連同自訂圖片共重算 5,050 次係數更新。原字典訓練的 3,100 次交替更新保持原檔；完整純量 loss 軌跡核對長度、有效值與統計，在每個已保存 C/D 的位置另外重算 loss。

最近鄰使用逐分量平方差的 scipy.spatial.distance.cdist，與原程式的範數／內積算法獨立。小算例以 SymPy 有理數和根式計算，差分則逐項內積後以 math.fsum 加總。最大差 1.11450793039e-10 出現在有限差分，14 個座標均與解析梯度相符。

## 核對後保留的結果

| 評估 | 原像素 | PCA 座標 | NMF 座標 | NMF Gram |
|---|---:|---:|---:|---:|
| 主實驗，1,000 張 | 920 | 927 | 898 | 918 |
| Notebook seed 73，300 張 | 259 | 256 | 235 | 234 |

主實驗正尺度介入後，係數最近鄰改變 705 張、預測類別改變 230 張，正確數為 770；Notebook 分別為 211 張、95 張、202 張。兩組 Gram 最近鄰與預測皆保持。重建最大差皆為 2.22×10⁻¹⁶。

## 報告與執行

- [20261116-fortythird-basis-ml2016-peer-main-numerical.json](20261116-fortythird-basis-ml2016-peer-main-numerical.json)
- [20261116-fortythird-basis-ml2016-peer-notebook-model-numerical.json](20261116-fortythird-basis-ml2016-peer-notebook-model-numerical.json)
- [20261116-fortythird-basis-ml2016-peer-mechanisms-numerical.json](20261116-fortythird-basis-ml2016-peer-mechanisms-numerical.json)
- [20261116-fortythird-basis-ml2016-peer-notebook-examples-numerical.json](20261116-fortythird-basis-ml2016-peer-notebook-examples-numerical.json)

三個獨立程序均已觀察到實際 exit 0。數值互審未匯入作者模組、未重新估計字典，也未修改保存的模型與輸出。
