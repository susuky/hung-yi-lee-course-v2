# HW6：人臉 PCA、中文詞向量、圖片分群

完整講義為包根目錄的 lesson.html；可執行練習為 notebooks/20261121-ml2017fall-hw6.ipynb。保留解壓後的資料夾關係，Notebook 會往上找到 assets/ 與 sources/。

## 直接開始

使用 Python 3.12，在完整包根目錄執行：

    python -m pip install -r assets/labs/hw6-2017fall/requirements.txt
    python -m jupyterlab notebooks/20261121-ml2017fall-hw6.ipynb

從上到下 Run All，預設約半分鐘，會重新計算 16 組算例、從保存權重重新推論、重畫 t-SNE 與其他圖，並輸出 20,000 列配對 CSV。所有本次產物寫入 assets/labs/hw6-2017fall/notebook-output/。

在「這次要改什麼？」下面的程式格，可以改：
- FACE_ID、FACE_K：選 0–414 號原臉，保留 0–4 個保存方向。
- WORD_QUERY、WORD_MIN_COUNT：查完整 31,428 詞模型，改詞圖顯示子集。
- PERPLEXITY、TSNE_INIT、TSNE_SEED：實際重跑 t-SNE，圖題、座標、鄰域保留率一起更新。
- SGNS_ETA：同一小批次更新前後的 loss。
- CLUSTER_METHOD：pca、ae-best 或 ae-last，重新推論全部教學 heldout；本次 best 與 last 同為第 50 輪。
- PAIR_ROWS：換兩張 heldout 圖，查看 32 維表示到兩中心的距離、群號與來源。
- F1_PRED：改原稿十題的預測，重算 TP/FP/FN/TN 與 F1。

改設定後從設定格往下跑。若改 hw6_examples.py 的算例輸入，從「重算16組」往下跑；程式會 reload 模組。

## 包內資料

| 部分 | 資料與模型 |
|---|---|
| A | 原作業 415 張 600×600 RGB 人臉、完整 PCA 結果、六種保留維度重建與四主成分便攜模型 |
| B | 原作業 578,810 句、繁體詞典、全部斷詞結果、五輪 SGNS 模型與兩張向量表 |
| C | 公開 MNIST／Fashion-MNIST 的 120,000 張教學 pool、10,000 張 heldout、20,000 配對與 PCA／AE 模型 |
| 原題 | 34 頁現行官稿、2017 保存版 PPTX、原始七格 Notebook、Report、README 與 parser.py |
| 對照 | 16 組精算結果、保存訓練紀錄、第一步、權重、逐筆預測與獨立數值／內容閱讀報告 |

C 的教學 fit 固定為打散 pool 的前 110,000 張，末 10,000 張供重建 validation。來源與配對標籤只在評估時讀取。原 Kaggle 作業的 image.npy 為 140,000 張，原題規格與檔案介面完整列在講義；下方給它自己的 fit／predict 命令。

## 人臉原題介面

在完整包根目錄：

    python assets/labs/hw6-2017fall/pca_cli.py sources/data/ml2017-fall-hw6/faces/Aberdeen 414.jpg

或：

    bash assets/labs/hw6-2017fall/pca.sh sources/data/ml2017-fall-hw6/faces/Aberdeen 414.jpg

輸出在腳本所在目錄 assets/labs/hw6-2017fall/reconstruction.jpg。這支原題介面只使用 NumPy 與 scikit-image，依照片檔名的數字排序。原稿要求三分鐘內完成，重建值容許差在 ±1 以內。

重新產生全部保存 PCA 結果：

    python assets/labs/hw6-2017fall/faces_pca.py

完整計算會建立約 3.59 GB 的 float64 資料矩陣。Notebook 直接用四個保存方向與 scores 重建，方便逐張改參數觀察。

## 中文重新訓練

    python assets/labs/hw6-2017fall/train_words.py
    python assets/labs/hw6-2017fall/diagnose_words.py

第一次會建立 sentences-tokenized.txt；已有該檔時會使用已保存斷詞。要比較新的斷詞設定，將原 cache 移到自己的備份位置後再執行。訓練使用原語料、64 維 skip-gram、五個負樣本、五輪與單 worker。完整參數在 words/config.json；固定 1,024 組診斷另外比較初始／最終向量的同一個 loss。

## C：用自己的 image.npy 建模型

    python assets/labs/hw6-2017fall/cluster_pipeline.py fit --images image.npy --out official-model --epochs 50 --validation-count 10000

這個介面以最後 10,000 張作 reconstruction validation，PCA、AE 梯度與 KMeans 共同 fit 前面的資料。講義也逐行解釋原 TA Notebook 在 AE 訓練後將全部 140,000 個 code 交給 KMeans 的做法。

接著用剛才模型處理原配對：

    python assets/labs/hw6-2017fall/cluster_pipeline.py predict --method ae-last --model-dir official-model --images image.npy --pairs test_case.csv --output prediction.csv

輸出保留輸入 ID，Ans=1 代表兩張圖的預測群相同。predict 使用 fit 時保存的平均、方向、AE 與中心。

原作業的三路徑 shell 介面：

    HW6_MODEL_DIR=official-model bash assets/labs/hw6-2017fall/hw6.sh image.npy test_case.csv prediction.csv

HW6_MODEL_DIR 未設定時使用包內教學模型。教學資料可直接執行：

    bash assets/labs/hw6-2017fall/hw6.sh assets/labs/hw6-2017fall/teaching-data/visualization.npy assets/labs/hw6-2017fall/teaching-data/test_case.csv my-prediction.csv

重新訓練教學圖片時，把輸出設成自己的目錄：

    python assets/labs/hw6-2017fall/cluster_pipeline.py fit --images assets/labs/hw6-2017fall/teaching-data/images.npy --out my-model --epochs 50 --validation-count 10000

## 報告與圖

assets/downloads/hw6-2017fall-report-outline.md 保留原題 A4＋B3＋C3 共十題。Notebook 每次產生 report-notes.md，把當次設定、數字與圖放在一起。

重新畫保存的講義圖：

    python assets/labs/hw6-2017fall/plot_hw6.py
    python assets/labs/hw6-2017fall/plot_cluster.py

中文字型隨包提供，字型授權位於 fonts/LICENSE.txt。資料來源、版本差異與實讀範圍見 sources/notes/20261121-ml2017fall-hw6-full-reading.md。

## 本次實際環境

Python 3.12.14；NumPy 2.5.4；SciPy 1.18.1；scikit-learn 1.9.1；PyTorch 2.15.0 CPU；gensim 4.4.0；jieba 0.42.1；scikit-image 0.26.0；Matplotlib 3.11.2；adjustText 1.4。
