# 反矩陣 2016：完整數值互審

狀態：**passed**。934 個陣列、40,980 個保存值，4,236 組獨立檢查，共44,354個數值／判準比較。全部最大差0；212次列運算逐步通過，未解決差異0。

| 固定資料 | 陣列 | 保存值 | 列運算 |
| --- | ---: | ---: | ---: |
| 主實算 seed34 | 457 | 20,304 | 103 |
| Notebook seed73 | 457 | 20,304 | 100 |
| Notebook自訂需求／兩個系統 | 20 | 372 | 9 |

完整讀完Notebook45格與所有文字輸出；22程式格已依序實際執行，21張PNG另做原尺寸檢查。原執行由作者確認process3327a98ca5b243a2b6f9beb76c6f8040實際exit0。

## 重算內容

以Fraction餘因子法獨立求逆，以不同主元策略核RREF，另把每一步列運算轉成E，逐步檢查左右增廣塊與P。兩個種子的十二新例均重建其輸入與全部保存狀態。原課矩形右逆、25組右逆、最短解、投影、反序、原3×3六步操作、多右側與625個2×2枚舉全部通過。

兩組物料級數各61項，精確誤差、殘差、幾何界及telescoping關係逐項通過。投入係數變動的精確解與一階估計分別核算。

真實float32/64儲存值先轉回Fraction再檢查。float64 q52的b已捨入成(2,2)，精確已表示解為(2,0)，兩種API都正確返回此解；float32 q24與float64 q54開始的本次相應案例為奇異系統。

Notebook自訂需求(30,40,50)對應總產量(70.5,121,92.5)。自訂相依矩陣的第一個右側相容，第二個右側留下0=1；左零空間向量(-2,1,0)也直接檢查出相同條件。

## 可讀記錄

- sources/notes/20261116-thirtyfourth-matrix-inverse2016-peer-main-numerical.json
- sources/notes/20261116-thirtyfourth-matrix-inverse2016-peer-notebook-main-numerical.json
- sources/notes/20261116-thirtyfourth-matrix-inverse2016-peer-notebook-custom-numerical.json
- .qa/20261116-thirtyfourth-matrix-inverse2016-peer-numerical.py
- .qa/20261116-thirtyfourth-matrix-inverse2016-peer-notebook-custom.py

本輪僅讀取保存的作者資料，沒有重跑作者實算或Notebook。作者模型／資料輸出均未修改。完整正文與圖像互審接續記錄。
