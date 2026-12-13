# Hyperparameter：從隨機搜尋到會挑模型的 RNN

這個資料夾可以直接解壓後執行。隨附真實的 1,797 張 8×8 手寫數字、固定切分、48 次子網路訓練記錄、選出的模型與九張圖。

## 執行

在這個資料夾開啟 PowerShell：
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

逐格操作：啟動 JupyterLab 後開啟 hyperparameter-2017-follow-along.ipynb。Notebook 會把重跑結果放進 notebook-results，重畫圖片放進 notebook-figures。附上的 Notebook 已完整執行，直接閱讀也能看見結果。

只重畫隨附記錄：
```powershell
.\.venv\Scripts\python.exe run.py --plots-only
```

## 會跑哪些東西

1. 算出「抽中前 10／前 100 名」超過 90% 的最小次數。
2. 在同一個 25 次預算下，畫 grid 和 random 覆蓋了多少個有效座標。
3. 真正執行 GP posterior → EI → 測量 → 更新，共六次選點；函數明確是教學用合成函數。
4. 手算 PowerSign 六個梯度，再跑五種更新規則的 Rosenbrock。四個 learning rate，Adam 再展開六個 epsilon，總共 40 次；六次發散記錄也保留。
5. 在真實數字圖片上，用 autoregressive LSTM controller 選寬度、層數、activation；每次選擇都重新訓練子網路。

## NAS 的資料與預算

scikit-learn 隨附的 UCI Optical Recognition of Handwritten Digits 原始 test subset 共 1,797 張，在本實作重新分成 train 1,000、dev 397、test 400。像素除以 16，切分種子 20171122、20171123；原始說明在 data/digits-split.txt。這組資料是 8×8 圖片。

搜尋空間：寬度 16/32/64 × 深度 1/2 × activation ReLU/tanh/SiLU，共 18 種。controller 為一層 32-unit LSTMCell、16 維 embedding、三個分類頭，Adam 0.01。回饋用 dev accuracy 的三次方；baseline 是係數 0.9 的 EMA，計算當次 advantage 時只使用過去回饋。

每個 child 用 Adam 0.003、batch 100、12 epochs，共 120 次更新。48 個 child 合計 5,760 次更新，實際走到 16 種架構。相同架構仍實際重訓，固定初始化與 batch 順序讓同架構結果可對照。

第 12 次的 64×2、tanh 在第 12 epoch 得到 dev 377/397，是本次搜尋選出的架構；儲存該 child 後測試得 386/400（96.5%）。選擇規則以最後一個 epoch 的 dev 正確數為準，同分保留較早的 trial。搜尋後 controller 最大機率則是 64×1、ReLU，約 10.556%；講義會解釋這兩個數字各自回答什麼。

先前 24-trial 試跑保留在 results/initial-24-trials。那次 baseline 尚未超過任何當次 reward；為展示負 advantage，把教學預算延長為 48 trials，出現八次負 advantage。兩次都選到同一個 child，test 結果各自保存。

## 改一項看看

- --trials 72：增加 controller 真正測量的次數。
- --child-epochs 6：降低每次 child 的訓練預算，觀察架構排名。
- --controller-lr 0 --output fixed-policy-results --figures fixed-policy-figures：固定初始化時的抽樣分布，仍會逐一訓練 child，可和學習中的 policy 比較。
- mechanics.bo_run(xi=.1)：讓 EI 的改善門檻提高。
- mechanics.bo_run(length=.08)：縮短 GP kernel 的相關長度。
- mechanics.grid_random(side=7)：兩種方法都改成 49 次測量。

## 看記錄

results/mechanics.json 保存概率、grid/random、每步 GP/EI 陣列、PowerSign 與全部 40 次最佳化條件。
results/rosenbrock-traces.npz 保存每次有限步的座標和 loss。
results/nas.json 保存 48 次 token、條件機率、reward、baseline、controller gradient norm、child 各 epoch 指標及選中模型的每筆測試預測。
results/selected-child.pt 是選中的 child；results/controller.pt 是搜尋結束的 controller。
results/runtime.json 記錄本次執行環境。所有數值與圖片都由這些實際計算生成。

## 原始來源

- [2017 原課影片](https://www.youtube.com/watch?v=kyX29rUntjM)
- [Advanced Tips pp.31–39](https://www.csie.ntu.edu.tw/~yvchen/f106-adl/doc/171116+171120_Tip.pdf)
- [Neural Architecture Search with Reinforcement Learning](https://arxiv.org/abs/1611.01578)
- [Searching for Activation Functions](https://arxiv.org/abs/1710.05941)
- [Neural Optimizer Search with Reinforcement Learning](https://arxiv.org/abs/1709.07417)
- [Practical Bayesian Optimization of Machine Learning Algorithms](https://arxiv.org/abs/1206.2944)
- [digits 資料來源與說明](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

NAS 與 Rosenbrock 的小規模實作使用上面明列的資料、搜尋空間和預算；原論文的 CIFAR-10、PTB、ImageNet 等實驗數字列在講義的原論文段落。
