# 2017 課程導讀：八個算例

解壓後在這個資料夾開啟終端：

~~~bash
python -m pip install -r requirements.txt
jupyter lab course-guide.ipynb
~~~

選擇 Python kernel，執行 Run All。八張圖與所有結果會寫到 outputs/。各格附有對應原投影片頁碼、完整推導與可以修改的問題。

也可以只跑程式：

~~~bash
python guide_lab.py
~~~

這八個算例用 NumPy 與 Matplotlib 計算，不需要下載資料或訓練模型。outputs/results.json 保留全部數值；圖在 outputs/plots/。Python 程式與 Notebook 共用同一組函式。

主題：one-hot、三點生成樹、joint distribution 與獨立模型、梯度下降、分類錯誤率與交叉熵、相同參數預算、2017 年雲端額度、原配分表。

三份原 PDF、Spring PPTX 與逐頁備註在 sources/；來源與讀取範圍見 SOURCES.md。Notebook 中的歷史雲端算例使用 2017 原頁數字。

也可以直接完整重跑 Notebook：

~~~bash
python run_notebook.py
~~~

結尾三個練習格可修改樹的機率（合計為 1）、learning rate 與各層寬度，結果另存 outputs/changes.json。
