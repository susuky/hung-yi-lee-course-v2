# SVM^struct：六個函式、工作集合與完整訓練

開啟 lesson.html 閱讀完整圖解講義、手算與練習解答。要親手改參數，開啟 notebooks/20261121-svmstruct-2015.ipynb，選擇 Python 3 核心，從頭執行。

## 安裝與啟動

在解壓後的根目錄執行：

~~~text
python -m pip install -r requirements.txt
python -m jupyter lab notebooks/20261121-svmstruct-2015.ipynb
~~~

本次實際執行環境為 Python 3.12。Notebook 會重算六筆教學訓練與六筆測試，寫出新模型、預測與五張圖，再把 C 改成 0.3 重算並重畫分類區域。

預設新結果：notebook-runs/svmstruct2015-default。
改參數結果：notebook-runs/svmstruct2015-custom。

## 直接跑 Python

~~~text
python assets/labs/svmstruct-2015/svmstruct_lab.py
python assets/labs/svmstruct-2015/svmstruct_lab.py --C 0.3 --out notebook-runs/svmstruct-C03
~~~

可調參數為 --C、--epsilon、--new-constraints。預設 C=6、epsilon=1e-8、new-constraints=6。

## 官方 Windows 多類別程式

在 Windows 執行：

~~~text
python assets/labs/svmstruct-2015/run_official_windows.py --download
~~~

wrapper 從 Cornell 官方網址下載 SVMmulticlass，依序跑 k=1 與 k=6 的訓練和分類。它讀取包內轉好的 official-train.txt 與 official-test.txt。

官方工具使用 0/100 loss，本篇 Python 使用 0/1 loss。比較設定為 C100=100×C1、epsilon100=100×epsilon1；官方分數除以 100 後，可與 Python 分數逐項對照。Python 特徵座標 j 轉成 C 檔案的 j+1，包含 bias。

兩組已完成的官方模型、預測與完整 log 在 assets/labs/svmstruct-2015/official。

## 內容與檔案

- 六個 callbacks、完整 working-set loop、QP 矩陣：assets/labs/svmstruct-2015/svmstruct_lab.py。
- 預設輸入、模型與完整 trace：同目錄的 train.txt、test.txt、model.json、results.json。
- 40 節完整圖解講義、36 題與 10 題手算：lesson.html；原始結構資料在 sources/drafts/structured-svm-tool-2015.json。
- 原課 14 頁 PDF：sources/pdf/mlds2015-structured-svm-tool.pdf。
- 原課 21 張採用幀：assets/frames/legacy-mlds2015-fall-t01-r015-1。
- 本次完整來源閱讀與獨立數值紀錄：sources/notes 下的 svmstruct 相關 JSON。

## 原課與官方介面

- 原課：https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2015_2/Lecture/Structured%20SVM%20Tool.ecm.mp4/index.html
- 官方課表：https://speech.ee.ntu.edu.tw/~hylee/mlds/2015-fall.php
- Python 多類別範例：https://www.cs.cornell.edu/~tomf/svmpython2/multiclass_code.html
- Python callback 介面：https://www.cs.cornell.edu/~tomf/svmpython2/svmstruct_code.html
- SVMstruct：https://www.cs.cornell.edu/people/tj/svm_light/svm_struct.html
- SVMmulticlass：https://www.cs.cornell.edu/people/tj/svm_light/svm_multiclass.html
