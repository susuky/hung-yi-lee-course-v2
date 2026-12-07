# TensorFlow Introduction：2017 Spring 跟做
原29頁助教補充中的Graph、Session、scope、placeholder、summary，以及原連結1→10→1網路。

## 執行
使用Python 3.12，在解壓目錄依序執行：

    python -m pip install -r requirements.txt
    python run_notebook.py

也可在Jupyter或VS Code開companion.ipynb。執行會更新Notebook輸出。
完整計算命令：python dataflow.py
重畫圖命令：python plots.py

## 檔案
- companion.ipynb：完整說明與可執行格子。
- dataflow.py：原課例子、手算梯度、兩種bias初值實際訓練。
- plots.py：九張圖。
- outputs：數值、模型、曲線與TensorBoard事件。
- original：原29頁PDF、原連結程式。

## 結果
矩陣乘法[[12]]。var3共用後一起3→8，兩個var4分別77與4。
單步MSE由0.485變0.0557。
31參數網路、300筆、SGD0.1、1000更新：bias0.1最終MSE約0.00320748，bias0約0.00305011。

## TensorBoard
scalar-only、histogram-only均各自寫入成功。網路每50次記一次，包含第0次共21個scalar時點。
Windows中文路徑事件I/O先在系統暫存目錄執行，完工複製原事件檔回outputs。
同一Windows環境看TensorBoard，可把logs複製到英文路徑，切到該資料夾後執行：

    tensorboard --logdir .

## 來源與更正
https://docs.google.com/presentation/d/1zkmVGobdPfQgsjIw6gUqJsjB8wvv9uBdT7ZHdaCjZ7Q/edit
https://github.com/MorvanZhou/tutorials/blob/master/tensorflowTUT/tensorflow11_build_network.py
float32-only更正為多dtype；initializer在模型與optimizer建好後；ax.line改ax.plot；兩種summary可各用；bias0也已實際成功訓練。
