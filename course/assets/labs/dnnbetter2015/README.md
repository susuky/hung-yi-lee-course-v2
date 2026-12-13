# 2015 訓練技巧：講義與九組算例

開啟完整包的 lesson.html 可離線閱讀。Notebook 在 notebooks/20261121-dnnbetter2015.ipynb。

## 執行

在解壓後的資料夾中執行：

    python -m pip install -r requirements.txt
    python run_notebook.py

也可用 Jupyter 開啟 Notebook，選 Run All。第4格 CFG 是可修改的設定；改完重新 Run All，圖與表格跟著重算。

執行結果保存：

- notebooks/20261121-dnnbetter2015.executed.ipynb
- notebook-output/run-results.json
- notebook-output/selected-checkpoint.json
- notebook-output/figures/ 九張圖

程式只使用 NumPy 與 Matplotlib；執行 Notebook 另用 nbformat、nbclient、ipykernel。

## 內容

原課20筆資料、MAE與MSE、3個學習率、full/batch4/SGD、固定位置抽樣變異、對稱初值、fan-in尺度、驗證checkpoint、兩次指定隨機更新，以及BCE/L2/momentum。

固定 assets/labs/dnnbetter2015/results.json 保存原預設數字與所有更新。自己的設定與當次軌跡另存 notebook-output。

驗證例子的參數依 initial < validation_target < training_target 設定；desired_best_step 決定教學例子的 learning rate，last_step 決定實際跑到哪裡。

## 來源

李宏毅，2015/03/20，Tips for Training Neural Network，34:44。
官方PDF/PPTX 23頁與原錄影均收於完整包 sources/；原p7為平均未平方L2，本篇步幅與batch重算明定MSE。

指定閱讀：Michael A. Nielsen, Neural Networks and Deep Learning, Chapter3（書籍2015；現存頁更新2019-12-26），CC BY-NC3.0。原章網頁與逐段來源對照收於完整包。
