# HTC 2017 跟做包

這份跟做包重現手部 AP 與醫學影像命中率的原始判分行為，並附上 max pooling 與框選教學算例。

## 開始

使用 Python 3，在解壓後的資料夾安裝依賴並開啟 Notebook：

    python -m pip install -r requirements.txt
    jupyter notebook companion.ipynb

Notebook 依序走過原始計分、教學分數圖與公開 DenseNet 權重推論。
也可以執行：

    python scorer_walkthrough.py

結果寫入 outputs/results.json，圖表寫入 outputs/。

## 包含什麼

- original/judger_hand：課程的 judger_hand 0.3.0、六張樣本及標註。
- original/judger_medical：課程的 judger_medical 1.0、三張樣本及標註。
- scorer_walkthrough.py：載入原函式、提交控制案例、作圖。
- companion.ipynb：含執行結果與圖表的逐步跟做。
- outputs/：本次實際結果與十一張圖。

## 如何讀結果

第一個案例把樣本標註原樣提交，測量判分上限 1。後續只改類別、排序或框選，逐項觀察分數。
教學 score map 是明確指定的數值矩陣，用來計算梯度、連通區與 IoU。

原判分函式保留原樣；載入器移除 import 時的樣本初始化，改用可跨平台的相對路徑。
手部計分保留 xyxy 含端點像素面積、IoU > 0.5 和四個 AP 平均。
醫學計分保留 xywh 連續面積、IoU >= 0.25/0.5、逐圖平均和每張最多十框。

## 歷史模型推論

完整執行 Notebook 或重跑歷史模型，先安裝：

    python -m pip install -r requirements.txt
    python historical_checkpoint.py

historical/ 包含 Team XD 2017 公開權重、thresholds.npy、原始推論與訓練程式、報告與授權。
historical_checkpoint.py 在 CPU 載入既有權重，對官方三張1024×1024示範圖片執行分類、Grad-CAM與框選。
本次相容處理包含舊DenseNet參數命名、PIL讀圖與單一目標層的autograd；原resize設定已與scikit-image v0.13.1原碼核對。

outputs/historical-inference.json 保存每類機率、候選框、每個GT的同類最佳IoU與四組官方分數。
原合併框產生15/12/14框，超過每圖10框上限；另比較只用固定框、只用熱圖框及依類別機率取前10。
三張示範圖結果分別為：固定框0、熱圖框1/6、原合併格式錯誤、前10框1/6。
熱圖陣列保存在 outputs/*-cams.npz，方便固定模型後改框選。

- 公開模型與程式：https://github.com/thtang/CheXNet-with-localization
- 前處理原碼：https://github.com/scikit-image/scikit-image/blob/v0.13.1/skimage/transform/_warps.py
- 這次執行：Python 3.12、PyTorch 2.15.0+cpu、torchvision 0.29.2+cpu。

## 原始來源

- 課頁：https://www.csie.ntu.edu.tw/~yvchen/f106-adl/project.html
- 原評分套件下載入口：https://github.com/danielchyeh/Egocentric_Hand_Detection
- 各套件作者與版本資訊保留於 original/*/METADATA.txt。
