# Interesting Facts 2017：跟著算、跟著跑

先開 `interesting-facts-2017-follow-along.ipynb`。已附執行輸出；從第一格開始跑會重新載入24組權重，計算86,256筆預測、15組CSR搜尋、梯度與蒸餾算例，再顯示11張實算圖。

## 資料與訓練

1,797張UCI/NIST的8×8手寫數字，由scikit-learn digits資料集取得；像素除以16，固定1000/397/400的train/dev/test分割。資料與split都在 `data/digits-split.npz`。詳細來源見 `data/digits-split.txt`。

24次實際訓練，每次200epochs、batch100、Adam learning rate0.003，合計48,000次更新。兩層256單元MLP有85,002參數；單層64單元學生有4,810參數。沒有dropout或weight decay。
五組資料變形，加上四組部分錯標籤；蒸餾有三位老師、每位四個學生目標。亂標籤與圖片變形在訓練開始前固定。

模型每輪用dev accuracy、同分時用dev hard-label CE選checkpoint。test用於最後評估。五組資料變形的主表報第200輪；部分錯標籤表同時列dev所選模型與第200輪；蒸餾表報dev所選模型。

random_labels組對train/dev/test各自固定抽出的隨機目標評分。部分錯標籤組只改train標籤，dev/test保留真值。Gaussian像素由train整體平均/標準差抽樣，未裁切；顯示圖片時各圖灰階顯示範圍依數值自動縮放。

## 執行

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

`reproduce.py` 重算已有權重、老師logits、CSR與數學例子。完整重訓：

```bash
python train.py --epochs 200 --group all
python mechanics.py
python reproduce.py
python plots.py
```

## 檔案

- `train.py`：24次訓練、checkpoint選擇、明確定義的CSR搜尋。
- `mechanics.py`：窄谷震盪、Hessian、梯度量測、有限樣本插值、soft target與temperature。
- `reproduce.py`：重新計算所有模型的實際預測及CSR半徑比較。
- `plots.py`：從保存的測量與權重繪圖。
- `results/<run>/result.json`：每輪曲線、final/selected逐筆預測與選擇epoch。
- `results/<run>/final.pt`、`best-dev.pt`：兩份實際權重。
- `results/<run>/csr-*.npz`：固定輸入、找到的鄰近輸入、預測類別與資料index。
- `results/reproduced.json`：最新一次重算結果。
- `figures/`：11張實算圖。

## 來源對照

影片：https://www.youtube.com/watch?v=1KElr75pHdQ

原2017投影片53–60頁：https://www.csie.ntu.edu.tw/~yvchen/f106-adl/doc/171116+171120_Tip.pdf

原書8.2.1–8.2.3：https://www.deeplearningbook.org/contents/optimization.html

四篇主要論文：1611.03530v2、1706.05394v2、1312.6184v7、1503.02531v1。Notebook末尾提供完整連結。

本包的24次訓練使用小型digits資料，表格逐項列出資料、模型、預算與評估方式。原文CIFAR-10、TIMIT圖在配套講義中逐圖解釋。
