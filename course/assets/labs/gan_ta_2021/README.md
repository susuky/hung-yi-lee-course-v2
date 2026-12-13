# GAN TA：八組可改參數算例

這份實作對應 2021 GAN Survey 的 DiffAugment、Consistency Regularization 與 TransGAN。
每組都有完整輸入與輸出；default／custom 兩種設定均已執行。

## 命令列

核心程式只用 Python 標準函式庫：

    python gan_ta.py --input data/input-default.json --output data/output-default.json
    python gan_ta.py --input data/input-custom.json --output data/output-custom.json

改 data 裡的輸入 JSON 後，用相同命令重算。

## Notebook 與圖表

    python -m pip install numpy matplotlib jupyter
    jupyter notebook gan-ta-default.ipynb

也可以開啟 gan-ta-custom.ipynb。修改設定格的 config，再依序執行後面的格子。
圖表由目前的 results 重畫，完整參數與每一項中間值都保留在輸出中。

## 八組內容

- G01：生成器經過 T 的鏈式法則、SGD 與更新後 loss。
- G02：Cutout、補零平移、指定 upstream 的向量反向傳播。
- G03：亮度、飽和度、對比的前向與梯度，對照作者原函式。
- G04：hinge loss 加 CR 的一次 D 更新，含 bias 與 loss 重算。
- G05：PixelShuffle、token、channel、注意力矩陣與 patch 形狀。
- G06：論文表列 FID 的絕對差、相對降幅與資料張數。
- G07：局部／全域注意力遮罩、softmax 與輸出加權值。
- G08：共用純量參數的對抗與超解析梯度加總。

G01、G04、G08 使用教學用小模型。G05 的 channel 必須能在每次 PixelShuffle 時整除 4，
最終影像邊長也必須能被 patch grid 整除。G03 的實際數字保留運算結果，
圖上的色塊以 [0,1] 顯示。

原論文：
- https://arxiv.org/abs/2006.10738v1
- https://arxiv.org/abs/1910.12027v1
- https://arxiv.org/abs/2102.07074v1
- https://github.com/mit-han-lab/data-efficient-gans
