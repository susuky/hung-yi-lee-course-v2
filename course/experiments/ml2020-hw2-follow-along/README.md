# ML2020 HW2：分類跟做包

執行 `ml2020_hw2_follow_along.ipynb`，或先安裝 `requirements.txt` 後執行：

```bash
python ml2020_hw2_follow_along.py demo --output-dir outputs/ml2020-hw2
bash hw2_logistic.sh demo_data/train.csv demo_data/test_no_label.csv demo_data/X_train demo_data/Y_train demo_data/X_test outputs/logistic.csv
bash hw2_generative.sh demo_data/train.csv demo_data/test_no_label.csv demo_data/X_train demo_data/Y_train demo_data/X_test outputs/generative.csv
bash hw2_best.sh demo_data/train.csv demo_data/test_no_label.csv demo_data/X_train demo_data/Y_train demo_data/X_test outputs/best.csv
```

從解壓後的本目錄執行。Windows 可在 Git Bash 跑三個 shell；Notebook 會依作業系統選擇本機 Bash。命令列也可直接呼叫 Python：

```bash
python ml2020_hw2_follow_along.py fit-predict --method logistic --features demo_data/X_train --labels demo_data/Y_train --test demo_data/X_test --output outputs/logistic.csv
```

## 這次實驗使用的資料

`demo_data` 是本講義自己產生的二元分類資料：360 筆訓練、120 筆驗證、2 個特徵，固定 seed=2020。兩個原始特徵的尺度約為 1 與 1000。`Y_demo_test` 保存這 120 筆的標籤，方便本機評分。`train.csv`／`test_no_label.csv` 是同一份練習資料的原始格式。

2020 原作業使用 Census Income (KDD)，處理後有 510 個特徵，提交 27,622 筆測試預測。把自己的作業 CSV 路徑傳入三支 shell，就能使用相同的六參數介面。參數順序為原始 train、原始 test、X_train、Y_train、X_test、輸出 CSV；本包用第 3–6 個參數。

## 可以跟著算的內容

- 四筆資料算 sigmoid、cross entropy 與一次梯度更新。
- 同一梯度用 sum／mean 時，步長如何跟著改變。
- 訓練資料估計 mean/std，套用到驗證資料。
- 八筆資料算兩個類別的平均值、共同 covariance、P(y=0|x) 與最後標籤。
- SVD 與 pseudo-inverse：完整 one-hot 欄位造成的線性相依。
- 原始尺度與標準化的 100 epoch 曲線。
- λ=0、0.01、0.1、1 的正則化比較。
- 在同一份切分上比較 Logistic Regression 與 Generative Model。
- 六參數 shell 實際產生三份 id,label CSV。
- 以有限差分核對包含 weight 與 bias 的 L2 梯度。

本包的 Logistic Regression 最小化 mean cross entropy + λ/2 × (||w||²+b²)，batch=32、100 epochs、學習率=0.4/√update_step，最後一個未滿 batch 也更新。保存的原 Colab 使用 sum gradient、batch=8、10 epochs、0.2/√step，且每個 epoch 取完整 batch。兩套設定均在講義逐項說明。

`hw2_best.sh` 使用這組示範資料中驗證 cross entropy 最低的 λ=0.01。正式作業可依同一份驗證集比較結果再選設定。

想比較 λ=0.05，可在同目錄的 <code>ml2020_hw2_follow_along.py</code> 中，找到 <code>demo</code> 裡的四個 λ，把其中一個換成 0.05。存檔後重跑「載入程式」格，接著重跑「同一切分跑三組比較」與後續輸出；載入格會 reload 模組，讓修改後的函式生效。選定新的 best λ 時，也把 <code>hw2_best.sh</code> 的 <code>--regularization</code> 改成同一數字。

## 輸出

`outputs/ml2020-hw2/results.json` 保存精確數值，`curves.json` 保存每個 epoch 的曲線。三張圖依序為標準化、正則化、決策邊界。`outputs/logistic.csv`、`generative.csv`、`best.csv` 是三支 shell 的預測。

所有圖的 cross entropy 均是未加正則項的平均資料損失，方便比較。權重 norm 圖只計算 w；訓練目標同時處罰 w 與 b。Generative 分數依原 Colab 定義為 P(y=0|x)，輸出使用 1-round(p0)。np.rint(0.5)=0，所以邊界上的類別選擇在 Notebook 有獨立例子。

## 原年度繳交規則

- 三支 shell 各須在五分鐘內完成；Logistic 與 Generative 的公式須自行實作。
- 依官方工具表使用允許套件；原投影片禁止取用外部開源演算法實作，例如 GitHub 的 decision tree 程式。
- 資料集禁止上傳 GitHub；GitHub 程式無法重現的 Kaggle 成績不計。
- public／private 的 simple、strong 四個 baseline 各 1 分，report 合計 6 分，一般滿分 10 分；學期從十五份作業取最高十份。
- 相對 1% 的重現容忍度依原例為 0.87×0.99=0.8613。
- 截止後新增或修改 GitHub 內容，要填遲交表單，助教才會重新下載。

## 原課程資料

- 影片：https://www.youtube.com/watch?v=0_dbrUYoVow
- 官方目錄：https://speech.ee.ntu.edu.tw/~hylee/ml/2020-spring.php
- 公開保存副本：https://github.com/Iallen520/lhy_DL_Hw
- `original-notebook-public-copy.ipynb` 保存該公開副本中的 25 格 Colab 與既有輸出，供對照原本寫法。
- 講義另外保存同一公開資料夾的 14 頁投影片，並逐頁與原片核對。

NumPy／Matplotlib 的實際執行版本可在已執行 Notebook 第一個程式格查看。
