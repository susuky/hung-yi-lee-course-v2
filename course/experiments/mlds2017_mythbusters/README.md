# 2017 Spring Mythbusters 跟做包

從「batch size 設成 1 是否最好」開始，走完選題、實驗、寫報告與互評修改。

## 開始

在本資料夾執行：

    python -m pip install -r requirements.txt
    python run_notebook.py

或用 Jupyter 開啟 companion.ipynb，從第一格跑到最後一格。Notebook 會載入已完成的 18 個結果、重算所有模型的分數、重畫九張圖，再真的訓練一個小例子。程式以 CPU 執行；完整訓練使用兩個 CPU threads。

## 檔案

- batch_study.py：資料切分、成對初始化、固定預算訓練及有限梯度例子。
- plots.py：九張圖的繪圖程式。
- data/mnist-subset.npz：6,000 訓練、1,000 驗證、2,000 測試影像，含原始列索引。
- data/source.json：原始資料網址、切分方法與前處理。
- outputs/results.json：18 個預定結果，三個 seeds，所有分數與預算。
- outputs/traces.json：訓練與驗證的過程曲線。
- outputs/*.pt：15 個唯一模型。batch 32 的兩種預算在同一步相遇，因此共用模型。
- topic-catalog.md / .csv / .json：原題單 134 題的簡短導覽、起步比較和原附參考連結。
- report-template.md：可填寫的中文報告。
- sample-report.md：使用本次真實結果的完整示範。
- peer-review-template.md、rebuttal-example.md：互評與修改示範。
- original/mythbusters-2017.pdf：16 頁原作業說明。
- SOURCES.md：原網站與研究背景。

## 重跑完整對照

    python batch_study.py --full
    python plots.py

完整對照會更新 outputs 的模型與結果。三個 seeds 為 2017、2018、2019；batch 為 1、32、128；學習率固定 0.05，SGD、平均交叉熵，MLP 為 784→64 ReLU→10。兩種預算為 18,432 個樣本處理次數與 576 次更新。每次看見一張影像都計入樣本處理次數，包括重複看同一張影像。

若要從 Keras 原始 MNIST 檔重新切出同一子集：

    python batch_study.py --prepare-data path/to/mnist.npz

原資料位置在 data/source.json；下載包已有需要的子集。拆分種子 2718；訓練和驗證來自官方 training split 的不重疊列，測試來自官方 test split。

## 結果怎麼讀

固定樣本數的平均測試率依序為 91.05%、89.7333%、84.85%；固定更新數依序為 70.3833%、89.7333%、90.5667%。圖上的誤差棒是三個 seeds 的樣本標準差，灰線連接同一 seed 的設定。結果對應此處的網路、資料、學習率與預算；報告以這些條件組成一句可檢查的結論。

這是 2026-11-21 依 2017 原題製作的教學實驗。原課報告與本包的實跑結果在來源中分別列出。
