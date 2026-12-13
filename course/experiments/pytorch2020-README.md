# PyTorch 2020 跟做包

原課：2020 機器學習 PyTorch Tutorial，助教劉記良。
影片：https://www.youtube.com/watch?v=kQeezFrNoOg
官方課程目錄：https://speech.ee.ntu.edu.tw/~hylee/ml/2020-spring.php

## 執行

解壓縮後，在包含 experiments 資料夾的目錄開啟終端機。
本次實際環境為 Python 3.12、PyTorch 2.15.0 CPU。

    python -m pip install torch numpy matplotlib pillow tensorboard
    python experiments/ml2020_pytorch_follow_along.py

Notebook 版為 experiments/ml2020-pytorch-follow-along.ipynb。
要使用 Jupyter，可另安裝 jupyterlab ipykernel，再從上到下執行。

資料附在 experiments/data：
- ml2020-pytorch-digit.json：原課 Notebook 的784個像素。
- ml2020-pytorch-face.jpg：原課人臉資料集第一張照片。
- ml2020-pytorch-face-landmarks.json：照片對應68個點。
原始人臉資料：https://download.pytorch.org/tutorial/faces.zip

## 你會跑出什麼

Tensor與NumPy、view與broadcast、autograd、手動梯度下降、
手動／Module線性迴歸對照、Tanh→Tanh／ReLU→ReLU與momentum、
四組cross entropy、learning-rate scheduler、Gaussian blur、
卷積與pooling尺寸、Dataset／DataLoader／padding、人臉座標變換、
Embedding／LSTM／GRU、完整訓練驗證、最佳模型存取、CSV、
TensorBoard、原生AMP。

這份Notebook保存21個程式格的實際執行輸出。
本次AMP執行是CPU bfloat16，CUDA分支使用float16與GradScaler。
Word2Vec段落在講義列出Gensim寫法；Notebook六詞向量使用固定亂數表格示範shape。

## 輸出位置

- assets/figures/pytorch2020：7張圖
- experiments/outputs/pytorch2020/results.json：完整數值
- experiments/outputs/pytorch2020/predictions.csv：1000筆預測
- experiments/outputs/pytorch2020/best-model.pt：最佳模型狀態
- experiments/outputs/pytorch2020/loss.txt：逐epoch誤差
- experiments/outputs/pytorch2020/runs/training：TensorBoard event

從解壓縮根目錄執行：

    tensorboard --logdir experiments/outputs/pytorch2020/runs

原課範例中的導數、梯度清除、validation資料接線、epoch loss、
Gaussian bias與現行API已在講義說明並套用至跟做版。
