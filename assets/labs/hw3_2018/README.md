# 2018 HW3：三組報告的 12 個可改參數實驗

開啟專案 notebooks/hw3-2018-experiments.ipynb 或 hw3-2018-experiments-custom.ipynb，從上到下執行。參數集中在開頭一格，後面保留每個例子的完整中間表與六張圖。Python 使用 NumPy、Matplotlib、IPython；Notebook 可在一般 Jupyter kernel 執行。

| 編號 | 做的事 | 可以改什麼 |
|---|---|---|
| A1 | pixel shuffle 全部座標對應 | C、H、W、倍率 r、起始整數 |
| A2 | domain 全配對、重建與分類損失 | domain 數、四格圖、機率與權重 |
| A3 | 來源抽樣機率與 batch 期望 | 圖片數、batch、來源機率 |
| A4 | 局部梯度懲罰及參數導數 | 擾動點、a、b、λ |
| B1 | two-hot、embedding 查表與投影 | 類別索引、類別數、projection |
| B2 | 三項配對 loss 和一次普通 GD | 預測、權重、學習率 |
| B3 | whitening／coloring 的全部矩陣 | 兩份特徵矩陣 |
| B4 | 四像素內容引導平滑 | 相鄰權重、Y、λ |
| C1 | 兩個 residual blocks 的全部導數 | 輸入、兩層 a/b |
| C2 | 像素正規化、噪音尺度與平方半徑 | 像素、固定方向、σ |
| C3 | 舊假圖重播與最優判別器 | 真／新／舊分布、混合比例 |
| C4 | 條件著色器的完整 GD 訓練 | 亮度、色彩偏移、學習率、步數 |

## B1 的固定輸入規則

索引從 0 開始。髮色數為 H，眼色數為 E，noise 維度為 N。

- z[k] = -1 + 2*k/(N-1)，k=0,...,N-1。
- E_h[i] = [i/10, (H-1-i)/10]。
- E_e[j] = [(j+1)/10, -j/10]。
- 取 hair_index、eye_index 的列，串接成四維，再左乘 projection。

這些是本實作明定的教學數列與查表。Notebook 同時列出兩張完整表、選中的列與全部串接座標。若要直接換自訂 embedding 表，可在 hw3_cases.py 的 b1 中替換這兩個固定表定義。

## 直接執行

在專案根目錄：

~~~bash
python assets/labs/hw3_2018/hw3_cases.py --output assets/labs/hw3_2018/results/default.json
python assets/labs/hw3_2018/hw3_cases.py --custom --output assets/labs/hw3_2018/results/custom.json
python assets/labs/hw3_2018/hw3_cases.py --input assets/labs/hw3_2018/inputs/custom.json --output assets/labs/hw3_2018/results/my-run.json
~~~

lab_views.py 將同一份計算結果轉成完整表格與圖。results/ 保留浮點完整精度；表格顯示 10 位有效數字。接近零的浮點殘差會照實顯示。

## 模型定義

A2 採題目明定的 BCE 教學目標；B2 對獨立 logits 做普通 GD。B4 使用未正規化能量 0.5*rᵀLr + lambda/2*||r-Y||²。C1 的 BN 設為 identity，ReLU 在 0 的導數取 0。C3 的 D loss 將真假兩個期望直接相加。C4 使用 RGB 亮度權重 (0.299,0.587,0.114)，對所有樣本與三通道取平均平方誤差，從零參數實際訓練。

這些定義也直接寫在每個 Notebook 的對應節。學生原報告的圖、實驗選擇與問答，請接三篇講義：

- hw3-srresnet-stargan-2018
- hw3-conditional-loss-photostyle-2018
- hw3-gray-colorizer-2018

原題與論文在專案 sources/pdf/、sources/papers/；Notebook 每節都有相對檔案連結。
