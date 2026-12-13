# ML2020 HW5：Explainable AI 跟做包

這份包沿用 2020 HW5 官方 Colab 的 CNN、公開助教 checkpoint 與四張原始 Food-11 範例，從資料載入一路跑到解釋圖。Python 與 Notebook 使用同一套函式；圖片與推論權重已附在包內。

## 執行

在解壓後的根目錄：

~~~bash
python -m pip install -r requirements.txt
python experiments/ml2020_hw5_explainable.py
~~~

圖檔和數值會出現在 <code>assets/experiments/ml2020-hw5</code>。若想逐格執行，再安裝 Jupyter 並開啟 <code>experiments/ml2020-hw5-explainable.ipynb</code>。Notebook 的輸出資料夾是 <code>assets/experiments/ml2020-hw5-notebook</code>。

~~~bash
python -m pip install jupyter
jupyter notebook experiments/ml2020-hw5-explainable.ipynb
~~~

CLI 參數：

~~~bash
python experiments/ml2020_hw5_explainable.py --output my-results --lime-samples 1000 --threads 4
~~~

- <code>--data</code>：四張範例照片所在目錄。
- <code>--checkpoint</code>：同一模型架構的權重路徑；支援原 checkpoint 的 model_state_dict 或單純 state_dict。
- <code>--output</code>：輸出圖與 results.json 的目錄。
- <code>--lime-samples</code>：每張圖的 LIME 擾動樣本數，預設 1000。
- <code>--threads</code>：CPU 計算執行緒，預設 4。

## 會跑出什麼

| 圖 | 內容 |
|---|---|
| 01 | 四張原圖、真實標籤與預測 |
| 02 | Cross entropy 的 RGB saliency，以及 class-logit 的單通道 saliency |
| 03 | cnn[15]、channel 0 的真實圖片 activation |
| 04 | 照片起點 100 步與噪聲起點 1000 步的輸入優化 |
| 05 | 兩種輸入優化的目標數值曲線 |
| 06 | SLIC superpixels 與實際區塊數 |
| 07 | 四張圖的機率版 LIME |
| 08 | 同一張湯圖的機率／logit LIME 對照 |
| 09 | CNN 回應、局部線性預測與加權 R² |
| 10 | 四張圖的 Grad-CAM |
| 11 | 同一張湯圖、兩個目標類別的 Grad-CAM |

PNG 供 Notebook 顯示，WebP 供講義使用，兩種格式保留相同的圖片尺寸。

## 保留下來的原設定與跟做調整

原 Colab 的 saliency 使用平均 cross entropy 梯度；程式同時加入 class-logit 梯度比較。Filter 的目標是 cnn[15] 的 channel 0，該模組是 ReLU，前面是 index 13 的卷積與 index 14 的 BatchNorm。

Colab 從四張真實照片開始，Adam lr=0.1、100 次更新、最大化 activation 總和；Python 教學從一張 torch.rand 圖開始，1000 次更新、最大化 activation 絕對值總和。兩者都保留，模型參數固定；為節省後段計算，優化時只執行到目標模組。像素更新後不裁切，顯示時才做 min–max 縮放。

LIME 使用官方原版本 0.1.1.37。原教學的 predict 回傳 logits；本包四圖先做 softmax 機率版，再替湯圖做原回應單位的比較。兩次湯圖使用相同 seed、分割與擾動序列。機率版圖的顯示係數門檻是 0.01，logit 版沿原教學 0.05。每圖最多顯示 11 個區塊。hide_color=None 會填該 superpixel 的平均 RGB。

目前 scikit-image 的 SLIC 明設 start_label=0，對上舊版 LIME 的區塊索引；n_segments=100 為近似目標。跟做中的四張圖實際區塊數依序為 50、64、46、61。

第四題以 Grad-CAM 示範，選 cnn[36] 的 512×8×8 activation，使用類別 logit 梯度計算權重，經 ReLU 後上採樣到 128×128。

## 換成自己的 HW3

修改 <code>experiments/ml2020_hw5_explainable.py</code> 後，先重跑Notebook 的 setup 格，再重跑模型與圖片載入格，以及用到這項修改的後續程式格。setup 會重新載入模組，讓剛修改的函式生效。


2020 HW5 正式要求使用自己 HW3 訓練的 CNN、checkpoint 與 Food Dataset。照原年度規則寫報告時，修改：

1. Classifier：自己的模型定義。
2. make_context：權重載入、前處理和選圖。
3. FILES / LABELS：報告使用的圖片與標籤。
4. filter_activation / gradient_ascent：自己的模組與 channel。
5. compute_gradcam：選定卷積區段。
6. predict 的回應單位、LIME 分割與抽樣設定。
7. 圖說與 report：記錄實際設定、觀察及引用。

原繳交介面是：

~~~bash
bash hw5.sh [Food dataset directory] [Output images directory]
~~~

該腳本須自行下載你的 checkpoint、畫出 report.pdf 中全部圖片、把圖存進第二個路徑，無使用者互動，並在原規定的 10 分鐘內完成。原資料由第一個路徑提供。各題細節、報告模板和補救算分見講義。

## 套件與來源

本次完整執行環境：Python 的版本、torch/numpy/lime/skimage 版本與耗時都寫在 results.json。開發環境的主要套件為 torch 2.15.0+cpu、numpy 2.5.4、Pillow 13.0.0、matplotlib 3.11.2、scikit-image 0.26.0、scikit-learn 1.9.1、scipy 1.18.1、lime 0.1.1.37。

- [2020 官方課程表](https://speech.ee.ntu.edu.tw/~hylee/ml/2020-spring.php)
- [HW5 原片](https://www.youtube.com/watch?v=HFyPZjB-Ex4)
- [原投影片](https://docs.google.com/presentation/d/1VClvgyilAvohextY0tM3gD7YemXGSUrzLV0E8RjDnMU/edit)
- [原 Colab](https://colab.research.google.com/drive/1FbuTOevZTUO3IEVJLwSfwCdGnrBf3Qwv)
- [官方連結的 Python 教學](https://github.com/leo19941227/MLHW4-Explainable)
- [Grad-CAM 原論文](https://arxiv.org/abs/1610.02391)

四張圖從官方 Python README 所連的 Food-11 ZIP 提取，依排序索引 83、4218、4707、8598 對應 0_173.jpg、3_626.jpg、4_179.jpg、9_1206.jpg。模型來源是原 Colab 的 Drive checkpoint 1CShZHsO8oAZwxQkMe7jRtEgSNb2w_OZu；包內 ta-model-state.pth 只保留其 model_state_dict，參數與 BatchNorm 狀態直接沿用，未重新訓練。
