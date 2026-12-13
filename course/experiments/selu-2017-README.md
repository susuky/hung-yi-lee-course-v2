# SELU：從兩個常數到 51 層 MNIST

先安裝 Python 3.12 與 requirements.txt 的套件，再從解壓目錄執行：

python experiments/selu_2017_mechanics.py

或開啟 experiments/selu-2017-follow-along.ipynb，依序執行全部儲存格。
Notebook 已保留 16 個 code cells 的執行結果及八張圖片。

資料：包內 experiments/data/selu2017/mnist-10k.npz，含原始 MNIST 訓練集的前 10,000 筆與測試集完整 10,000 筆，像素 uint8。原始 MNIST 由 Yann LeCun、Corinna Cortes、Christopher Burges 提供；本次輸入從 Keras 官方公開快取 https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz 取得。

完整實測：experiments/output/selu-2017/results.json。Notebook 重跑另輸出 experiments/output/selu-2017-notebook。
八張圖：assets/experiments/selu-2017。

設定：seed 20171120、隱藏層51×100、batch1000、3 epochs、Adam lr0.001/betas0.9,0.999/eps1e-7。每組30 updates，共用常態權重基底和每個epoch資料順序；輸出層共用LeCun尺度。所有初始化採未截斷常態，bias=0。診斷統計與梯度範數轉float64計算，訓練使用float32。

固定點、輸入假設、Dropout、50層傳遞可單獨執行：
python experiments/selu_2017_mechanics.py --skip-mnist --output experiments/output/selu-quick --plots assets/experiments/selu-quick

課堂原片：https://www.youtube.com/watch?v=1WPjVpwJ88I
2017投影片：https://www.csie.ntu.edu.tw/~yvchen/f106-adl/doc/171116+171120_Tip.pdf，第18–30頁。
SNN論文：https://arxiv.org/abs/1706.02515
Swish論文：https://arxiv.org/abs/1710.05941
RReLU論文：https://arxiv.org/abs/1505.00853

課堂五次操作的測試結果：11.35%、16.40%、11.35%、62.95%、11.35%。
本次六組實測：11.35%、11.35%、11.35%、76.65%、11.35%、34.11%。
逐層圖請分別閱讀合併變異數與固定神經元沿樣本的變異數；後者圖上的10^-50底線表示精確零值，原始JSON保留0。
