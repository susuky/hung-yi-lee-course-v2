# 影像特徵與 CNN：2015 原課完整教材

先開啟解壓後的 **index.html**，選擇兩篇講義：

- **影像怎麼變成可學的特徵**：顏色矩、Fourier、Gabor、PHOG、SIFT、LeNet、AlexNet、LRN、dropout、轉移學習，以及四個模型的完整實訓。
- **CNN 架構怎麼改**：SPP、NIN、VGG、GoogLeNet、R-CNN、Deep Image、PANDA、DeepFace。

兩篇共 157 節、24 題完整計算、80 題選擇題。原課的 16 個 PDF 頁對應實際 61 張投影片；原稿、逐頁入口、24 張新增圖、原典、數值與 Notebook 都在本包。第 7 張所連結的 Rick Rashid 2012 語音翻譯展示，另附 9 分 4 秒原片、兩段 STT 與 4 張正文畫面。

## 直接執行 Notebook

在解壓後根目錄執行：

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_notebooks.py
~~~

這會執行並保存兩份 Notebook：

- assets/labs/dcnn2015/visual-features-cnn-2015.ipynb
- assets/labs/dcnn2015/image-classification-architectures-2015.ipynb

預設重算 19／13 組固定例子，讀取保存的訓練，載入最佳權重重跑前向，重算第一步 Adam 與輸入梯度。完整表格可展開，所有列與向量都保留。輸出 CSV、JSON 與 NPZ 在 assets/labs/dcnn2015/notebook-exports。

保存環境為 Python 3.12.14、NumPy 2.5.4、PyTorch 2.15.0+cpu、float64；原始實訓使用 CPU、2 threads。2015 原稿與原典的比賽／硬體條件，已在各節旁列明。

## 改自己的資料尺寸與模型

Notebook 的設定格集中列出：

- TRAINING_DIR：該輪 data、config、batches、first update、history、checkpoints、模型、分數和特徵圖的共同來源。
- COMPARISON_DIR：另一輪比較資料，各自讀自己的 config 和 splits。
- RUN_CUSTOM_TRAINING：設 True 後依 CUSTOM_CONFIG 執行，寫入 CUSTOM_TRAINING_DIR，再把 TRAINING_DIR 切到新結果。
- MODEL_NAME：選 cnn_gap 或 cnn_spp；SAMPLE_INDEX 選保存的前八筆 probes。
- CHECKPOINT_STEP：選任一已保存 step；None 使用該模型的最佳步數。

內附可直接跑的小設定使用 side20、channels=[3,5,4]、8 次更新、每 2 步評估、64 個前景像素。每層尺寸、表格欄數、圖的通道數與參數總數都從實際結果取得。

PHOG bins／levels、SIFT 主方向、卷積 kernel、SPP shape／levels、Inception 輸入比例、NMS／IoU 門檻、相機 variances 與人臉正規化 epsilon 也可直接改。固定算例與這些可調例子各自保存輸出。

## 重跑原始 800 步實訓

~~~powershell
.\.venv\Scripts\python.exe assets/labs/dcnn2015/train_shapes.py --out assets/labs/dcnn2015/my-baseline --config assets/labs/dcnn2015/training/config.json

.\.venv\Scripts\python.exe assets/labs/dcnn2015/train_shapes.py --out assets/labs/dcnn2015/my-intensity --config assets/labs/dcnn2015/training-intensity/config.json
~~~

每輪訓練 histogram、PHOG、GAP CNN、SPP CNN 四個分類器。選模使用原始 valid cross-entropy：step0、每20步與最後一步，取最小者；完全相等時保留較早的一份。

資料有 plus、cross、ring、square 四類。每組四張共用相同前景與背景亮度多重集合，形狀由位置排列決定。原始 test 是 24×24；contrast 與它逐張配對，使用 x′=.3+.3x；shift 和 larger 使用獨立種子，larger 為32×32、保留相同80個前景像素與形狀尺度。亮度增強在產生訓練資料時每組抽一次 gain／offset。

保存的最佳測試結果：

| 模型與訓練 | test accuracy | shift | contrast | larger |
|---|---:|---:|---:|---:|
| 原始 PHOG | 100% | 91.40625% | 100% | 80.859375% |
| 原始 GAP CNN | 100% | 88.28125% | 25% | 67.1875% |
| 亮度增強 GAP CNN | 99.21875% | 79.296875% | 98.828125% | 46.09375% |
| 原始 SPP CNN | 100% | 74.609375% | 89.453125% | 62.890625% |
| 亮度增強 SPP CNN | 100% | 79.296875% | 100% | 71.484375% |

Notebook 同時列出 CE、每類結果與 confusion，並用同一張 test／contrast 圖追每層回應。亮度增強改善了這組 contrast 表現；GAP 的 shift／larger 表現下降。SPP 的 larger 正確數增加，但部分錯誤樣本的正確類別機率更低，使 CE 升高。

## 檔案怎麼對應

| 檔案 | 內容 |
|---|---|
| vision_core.py | 卷積、pooling、SPP、Sobel、PHOG、Gabor、SIFT、LRN、IoU／AP |
| dcnn_examples.py、results.json | 32 組固定算例的全部輸入、中間值、梯度與輸出 |
| train_shapes.py | 資料生成、四個模型、完整 Adam 訓練與保存 |
| training、training-intensity | 兩輪實訓，每輪完整6 splits、800 batches、初始／最佳／最後模型 |
| checkpoints | 兩輪合計328份已評估權重 |
| *-first-update.npz | 每個參數的更新前、CE gradient、Adam m／v與更新後 |
| *-sample-features.npz | 每個非train split前8筆的各層maps、logits、labels與input gradient |
| notebook_tools.py | 完整表格、每項SIFT投票、實訓讀取與可視化 |
| sources、assets/slides、assets/papers | 原課、原典、原頁與保存網頁 |
| reports、authoring | 來源閱讀、推導檢查與教材生成程式 |

input_gradient 對應該批前八筆的 **mean CE**，因此包含1／批次大小。SIFT固定特徵分類頭例在兩個ReLU邊界採保存前向的 z>0 分支；對它做分支內差分時固定同一mask。

相關 cuDNN 視窗算例直接沿用先前完成的離線教材，放在 related/cudnn2015；兩篇內文的跨篇連結可以直接開啟相應段落。
