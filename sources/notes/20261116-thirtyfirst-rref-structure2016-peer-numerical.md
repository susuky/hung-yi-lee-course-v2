# RREF 結構：獨立數值互審

狀態：passed。4,074 組檢查、425,936 個核對值，無未解差異。

## 方法與範圍

以獨立 SymPy 有理數 RREF、rank、nullspace、線性方程求解與初等矩陣，重算固定主實驗及 Notebook seed73。原作者模組未匯入，原實算與 Notebook 未重跑。

- 兩份結果合計 62 個矩陣案例、560 個已保存列運算；逐步核 E A 與 R。
- 850 個主／Notebook 陣列共 40,327 值全部核對；另核 Notebook fresh-family 的 5 個陣列、71 值與 custom-system。
- 每份完整枚舉 64 個欄子集，20 個三欄子集裡有 14 組基底；375 個整數右側目標的有解性與圖上分類對應。
- 兩個種子各 12 個新系統與 300 個解族位置，合計 24 個新系統、600 個位置；Notebook 另外 7 個自由參數位置全部核對。

## 原來源兩個版本

PDF 第7頁、PPT 原生第7頁與原片第二項皆為 −3，與精確 E b 一致。先前 +3 的來源描述是判讀紀錄錯誤；重新查看原 peer render 與 fresh PDF render 已更正。+3 留作自設錯符號反例。原矩陣 a15=1 時 rank=3、nullity=2；印刷第26頁改成5時 rank=4、nullity=1。把舊 x5=1 解帶入新版，殘差為 (4,0,0,0)，來源差異已獨立確認。

## 明細

- 20261116-thirtyfirst-rref-structure2016-peer-numerical-main.json：2,014 組／212,377 值。
- 20261116-thirtyfirst-rref-structure2016-peer-numerical-notebook.json：2,060 組／213,559 值。

本篇無模型訓練；本次互審只讀保存資料並獨立計算。
