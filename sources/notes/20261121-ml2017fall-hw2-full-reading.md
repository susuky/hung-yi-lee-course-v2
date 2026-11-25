# HW2 來源閱讀路線

## 原始作業與 TA

1. 2017官頁保存版全文：sources/html/ml2017-fall-hw2-page-2017.html。版本為2017/10/27加入Answer連結後的頁面。後續頁面比對保留在同批來源記錄。
2. 作業PDF：sources/pdf/ml2017-fall-hw2-slides.pdf，19頁全部正文及原頁。PPTX全部19頁文字／外連與notes；notes皆空白。
3. TA PDF：sources/pdf/ml2017-fall-hw2-ta.pdf，21頁全部正文、程式截圖及原頁。PPTX全部21頁文字／外連與notes；notes皆空白。
4. Report：sources/pdf/ml2017-fall-hw2-report.pdf，1頁全文與原圖；五題、學號／系級／姓名、Report.pdf與最多兩頁。
5. 官方master的logistic.py與generative.py全文，官頁兩份HTML全部15個code blocks。HTML generative的共用函式需沿logistic範例一起讀。
6. 原課表保存頁的comment列：2017/10/13 HW2、10/20手把手排程。

## 原題指定補充

- goo.gl/XBM3aE → Feature scaling。normalization.html／txt保存本次取得的全文主文；讀取動機、min-max、mean/range、z-score、robust與unit-vector方法。
- goo.gl/SSWGhf → 官方ML_2017 Regression.pdf。讀PDF34–36頁文字，第35頁原圖。原式為平方誤差總和＋λ∑w²；新增分類實驗使用mean BCE＋λ/2∑w²。
- TA第15頁的鳥哥Shell原網址目前回404。官方CentOS7對應章頁首更新2017/03/29。全文讀12.1及12.1.1–3、12.2.2、12.3.2–3含shift、12.6；涵蓋執行權限、shebang、路徑、subshell/source、引號、位置參數與bash -n/-x。其他迴圈／控制流程章節不列為已讀。
- UCI adult.names全文：1994 Census來源、原欄位、訓練／測試分割與fnlwgt定義。

## 本篇直接處理的原碼細節

- master logistic sum-gradient；HTML／TA mean-gradient。
- logistic切片把前10%當train，generative前10%當validation。
- 原normalize合併全部train/test特徵；新實驗保存指定training的μ與s。
- 原sigmoid在exp之後clip；新實驗使用穩定sigmoid與logit BCE。
- range(1,1000)跑999輪；epoch950開頭保存的是949輪完成狀態。
- 完整one-hot造成共變異數零方向，提供pinv與ridge兩個可計算分支。
- TA13的單欄後驗乘積會重複先驗；正文在使用處推導條件likelihood乘積與除回π^(T−1)。
- 官頁FAQ允許保存weight以供infer；Report檔名依HW2大小寫。
- 官頁Announcement以10/20描述sample code與早鳥期限，投影片13給精確10/19 23:59；兩者逐處保留。
- correct_answer檔於2017/10/27 10:52:14台灣時間加入，晚於Kaggle截止、早於GitHub截止。

## 本次新增實作與證據

16組小算例包含完整輸入與中間量。九模型固定同一split；全部原始106欄重建、首步梯度、305個logistic保存checkpoint、Gaussian線性系統、14組逐筆預測、三個CSV與65組排列均已獨立重算。

作者另把三支六參數shell在含空白路徑跑原順序與全量重排，六次exit0。Notebook預設使用保存模型重算，不在Run All內重訓。

完整source-reading與coverage JSON列出逐頁映射；各獨立peer報告明列實際重算／原圖讀取範圍。
