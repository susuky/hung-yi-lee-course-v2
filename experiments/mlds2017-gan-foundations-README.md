# GAN 長講跟做

對應李宏毅 MLDS 2017 Spring，2017-04-21「Generative Adversarial Network」。

## 開始

解壓縮後，在這個資料夾開啟終端機：

    python -m pip install numpy torch matplotlib pillow jupyter nbformat nbclient
    jupyter notebook mlds2017-gan-foundations-follow-along.ipynb

Notebook 已保存完整執行輸出；15 格程式全部完成，包含 12 張圖。從第一格依序執行即可重算數學例子、載入訓練結果、從 DCGAN 權重重新生成 64 張圖，並用包內真實 MNIST batch 走一次 D/G 更新。

實際執行環境：Python 3.12.14、PyTorch 2.15.0+cpu、NumPy 2.5.4。數值積分使用 NumPy 2.0 起提供的 trapezoid。

## 九組數學例子

- VAE 的 log variance、標準差、reparameterization 與 Gaussian KL。
- MLE、forward KL、最佳判別器 D*、JS 與兩種 BCE 平均尺度。
- minimax / non-saturating 對 logit 的梯度。
- 固定當前最佳判別器時，non-saturating 與 KL(q‖p)−2JS 的局部梯度。
- max 上緣的小步與大步。
- Gaussian input noise 的重疊與 JS；另列標籤翻轉的最佳後驗。
- 單一 Gaussian 擬合雙峰：forward KL 解析最佳解、reverse KL 明列網格搜尋。
- 固定 D 參數時，梯度穿過 D 回到 G 的純量例子。
- 相同條件下兩個合理影像的平方誤差平均解。

執行：

    python mlds2017_gan_foundations.py --out mechanics-rerun

## 五次實際訓練

所有模型使用 MNIST 訓練集 seed 20170421 的固定排列前 8,000 張圖，batch size 64。類別標籤只供記錄資料組成，訓練只使用影像與真假目標。

1. upsampling G，minimax，900 次更新。
2. 同架構與初始化，non-saturating，900 次。
3. 同架構與初始化，least-squares (a=0,b=1,c=1)，900 次。
4. 同 upsampling 架構改兩方 lr=0.0002、兩方 train mode，non-saturating，1,800 次。
5. DCGAN 風格轉置卷積架構，non-saturating，2,400 次。

前三組的 G/D Adam lr=0.001/0.0001、β=(0.5,0.999)；D 更新時 G 採 eval，G 更新時 D 採 eval。第四組同時改學習率與 forward 模式。完整設定寫在各 results.json 與程式中。

第五組 G 100×1×1 → 128×7×7 → 64×14×14 → 1×28×28，D 反向縮小。G 759,680、D 138,624 個參數。真圖 pixel/127.5−1，G tanh；標準 Gaussian noise。兩方 Adam lr=0.0002、β=(0.5,0.999)。CPU 約 333.44 秒完成 2,400 次更新。第一步 G 梯度 L2=16.2721，G 更新前後 D 權重最大差=0。

這五次的原始結果、進度圖、完整樣本格與曲線都放在相應資料夾。前四組保留了重複輪廓、灰色紋理或破碎筆畫；DCGAN 的 64 張固定樣本包含多種可辨識數字，也保留模糊樣本。

## 重新訓練

先下載原始完整 MNIST：

    python download_mnist.py

接著選擇一組：

    python mlds2017_dcgan_mnist.py --data data/mnist.npz --out dcgan-rerun --steps 2400
    python mlds2017_gan_mnist.py --data data/mnist.npz --out upsample-rerun --steps 900
    python mlds2017_gan_mnist.py --data data/mnist.npz --out alternate-rerun --modes balanced --steps 1800

固定樣本的 z 在各結果資料夾內；完整 DCGAN 權重也包含在包內。Notebook 使用 64 張已選出的真圖做單步示範，完整訓練由上述指令讀取原始資料。

## 如何讀訓練圖

先看 progress，同一欄保留相同 z。再看 final，觀察整批的形狀與變化。最後對照 curves：兩方目標隨對手更新而改變，minimax、non-saturating、least-squares 的數值定義也不同。每次改一個因素，保留固定 z 與資料配置。

D 的可學習權重與 BatchNorm running statistics 在程式中分別處理。G step 關閉 D 參數 requires_grad，仍保留 D 對輸入的導數；D 維持 train mode 時，其 running statistics 仍會更新。Notebook 的單步輸出會把兩類變化分開印出。

## 原始來源

- 完整課程影片：https://www.youtube.com/watch?v=0CKeqXl5IY0
- 官方課表：https://speech.ee.ntu.edu.tw/~hylee/mlds/2017-spring.php
- GAN v11：https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2017/Lecture/GAN%20(v11).pdf
- GAN：https://arxiv.org/abs/1406.2661
- DCGAN：https://arxiv.org/abs/1511.06434
- Principled GAN：https://arxiv.org/abs/1701.04862
- VAE：https://arxiv.org/abs/1312.6114
- LSGAN：https://arxiv.org/abs/1611.04076
- 課程附 Keras Notebook：https://github.com/osh/KerasGAN/blob/master/MNIST_CNN_GAN_v2.ipynb
- Keras 1.2.2 BatchNorm：https://github.com/keras-team/keras/blob/1.2.2/keras/layers/normalization.py
- MNIST：https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
