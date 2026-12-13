# 2015 秋季 RBM：三個算例

開啟專案根目錄下的 Notebook，選 **Run All**：

- [預設版](../../../../notebooks/20261123-rbm-fall-2015-examples.ipynb)：三個詞、8 條主題路徑；RBM 使用原算例參數。
- [改參數版](../../../../notebooks/20261123-rbm-fall-2015-examples-custom.ipynb)：四個詞、16 條主題路徑；RBM 改用非對稱權重與偏置。

兩本都保留 F01 的六個點。F02、F03 的參數集中在開頭的參數格，修改後再執行整本；將 case 改成自己的名稱，就會另存一個結果資料夾。

## 每本會得到什麼

F01 逐點列出分數、功能間隔、幾何距離及凸包證書，圖中並排顯示原分界線與加入假標記後的分界線。

F02 列出全部主題路徑的逐詞因子、joint、posterior，再算每個位置的後驗與預期主題詞數。分數保留精確有理數。

F03 列出 64 個聯合狀態的分數分解、權重和機率，再加總成 16 個可見狀態。只觀察到 x1=1 時，會保留八個可見狀態，按 x2 分組求條件機率，也並列觀察到 x3=x4=0 後的答案。

每版共 19 張完整表格、3 張圖。輸出在本資料夾的 results/default 或 results/custom：

- results.json：完整精度數值。
- inputs.json：這次使用的參數。
- tables-and-plots.html：可直接打開的全部表格與圖。
- boundary.png、topic-paths.png、visible-and-partial.png：可單獨使用的圖。

## 用 Python 直接重算

在專案根目錄執行：

    python assets/labs/rbm2015/fall2015/notebook_tools.py --input assets/labs/rbm2015/fall2015/inputs/default.json
    python assets/labs/rbm2015/fall2015/notebook_tools.py --input assets/labs/rbm2015/fall2015/inputs/custom.json

使用專案既有、含 NumPy、Matplotlib、IPython 的 Python 環境即可。數值函式沿用上層的 fall2015_examples.py；notebook_tools.py 負責把同一份結果排成表格和圖。

F02 的 theta 兩項加總為 1，beta 每一列也加總為 1。詞彙編號為 0=gene、1=data、2=other。F03 的 W 為 2×4，b 長度為 2，c 長度為 4。

## 來源

[2015 秋季原課 PDF](../../../../sources/pdf/mlds2015-rbm-v2.pdf) 提出半監督學習、潛在因素與 RBM 的問題脈絡。這三組數字是講義補入的教學例；Notebook 從輸入、逐項計算到正規化完整展開。
