# 2016 Fall HW2：Spam Classification

從原作業 4,001 筆帶標籤資料開始，手寫 logistic regression 與 Gaussian Naive Bayes，產生 600 筆原格式預測和一頁 Report。

- 講義：ml2016-fall-hw2-spam-classification.html
- Notebook：notebooks/20261122-ml2016fall-hw2.ipynb
- 原題：sources/pdf/ml2016-hw2.pdf
- 一頁報告：assets/labs/ml2016fall-hw2/Report.pdf
- 核心程式：assets/labs/ml2016fall-hw2/spam_model.py

## 開啟與重跑

在解壓後的根目錄執行：

    python -m pip install -r requirements.txt
    python run_notebook.py

也可以啟動 JupyterLab，開啟 Notebook 後選 Run All：

    python -m jupyter lab

Notebook 會從目前工作目錄向上找到練習包根目錄，所以從根目錄或 notebooks/ 開啟都可以。使用目前 Python 的 kernel；模型計算需要 NumPy，圖表、表格、Notebook 與報告使用 requirements 中列出的工具。

本章附上的 Notebook 已包含全部輸出：39 格、19 程式格、9 張圖。預設完整訓練會跑七組設定，再以選定的兩種方法重訓全部 4,001 筆。主要可修改參數位於前段：

| 參數 | 影響 |
| --- | --- |
| STEPS、LEARNING_RATE | 所有 logistic 候選及最終 refit 的步數與步幅 |
| SEED、VALIDATION_FRACTION | 依完全相同的57欄特徵分組，再切 fitting/validation |
| SMALL_W、SMALL_B、SMALL_LAMBDA、SMALL_ETA | 四筆 logistic 小算例 |
| SMALL_NB_QUERIES、SMALL_NB_VARIANCE_FLOOR | 五筆 Gaussian NB 例子的查詢與變異數下限 |
| EXTREME_LOGITS、EXTREME_LABELS | 大正負 logit 的穩定 BCE |
| DECISION_THRESHOLD、FALSE_POSITIVE_COST、FALSE_NEGATIVE_COST | 後段門檻與錯誤成本分析 |
| STUDENT_ID、DISCUSSION_PARTNERS | 一頁 Report 的欄位 |

七組模型的選模與原提交都固定以 0.5 分類；DECISION_THRESHOLD 用於後段分析。Notebook 的計算圖、結果表與一頁 Report 都讀取同一輪訓練輸出。Report 底部另明列保存的原預設 shell 計時。

本次輸出寫入：

    runs/ml2016fall-hw2-notebook/
        run-results.json
        Report.pdf
        Report.html
        figures/
        training/

同名目錄會更新。比較兩輪前，將前一輪目錄另存。包內 assets/labs/ml2016fall-hw2/training/ 與 results.json 保留原文使用的預設結果。

## 原作業的 shell 介面

assets/labs/ml2016fall-hw2/submission/master/ 是 logistic，對應的 method2/ 是 Gaussian NB。各資料夾內都有 spam_model.py、train.sh、test.sh；Report.pdf 只放 master。

以下以 logistic 為例，從解壓根目錄進入方法目錄後執行：

    cd assets/labs/ml2016fall-hw2/submission/master

    ./train.sh ../../data/spam_train.csv model.npz
    ./test.sh model.npz ../../data/spam_test.csv prediction.csv

Python 預設使用 python3。若你的 Python 名稱或路徑不同，可以指定環境變數，例如：

    PYTHON=python ./train.sh ../../data/spam_train.csv model.npz

Windows 可在 Git Bash 使用同一介面，將 PYTHON 指向已安裝 NumPy 的 Python。原題要求 Python 或 C/C++，train.sh 600 秒內、test.sh 10 秒內。保存的原預設實測包含 Bash/Python 啟動與檔案讀寫：

| 方法 | train.sh | test.sh |
| --- | ---: | ---: |
| Logistic | 0.551 秒 | 0.248 秒 |
| Gaussian NB | 0.279 秒 | 0.280 秒 |

所有命令 exit code 0，模型參數與相同設定的 refit 一致，兩份 CSV 都有正確 header 及 600 個原 ID。完整計時與輸出讀回在 sources/notes/20261122-ml2016fall-hw2-full-cli-execution.json 和 -submission-readback.json。

原作業要在 Git 的 master 與 method2 分支放置不同方法。包內將兩套內容並排，方便直接執行；資料 CSV 放在各方法資料夾外。原規則要求 GitHub 提交程式與報告，資料檔留在本機。

## 資料與分組

以下資料與中間值路徑以 assets/labs/ml2016fall-hw2/ 為基準。

data/spam_train.csv 有 4,001 列，每列是 ID、57 個特徵、label，共 59 欄；spam_test.csv 有 600 列、58 欄。兩者都沒有 header。sampleSubmission.csv 才有 id,label。

原資料保存在公開課程作業鏡像：
https://github.com/GitYCC/NTU_HYLee_MachineLearning_Homework/tree/master/hw02/given

原題第4、5頁的範例列與保存 CSV 對得上。資料檔附 spambase.names，UCI 的原始說明也隨來源資料夾提供。第36詞特徵在作業 names 寫成 echnology；UCI 原 names 是 word_freq_technology，本章採後者名稱，原檔保持原樣。

4,001 筆含 3,646 組不同的57欄特徵。依實際數值把重複列放在同一個split。三對相同特徵但相反標籤的原ID保留：2353/3178、988/1326、2295/2838。預設 seed 2016 得到：

| split | rows | groups | label 0 | label 1 |
| --- | ---: | ---: | ---: | ---: |
| fitting | 3,233 | 2,917 | 1,984 | 1,249 |
| validation | 768 | 729 | 463 | 305 |

每個群先按多數標籤分層（平手歸正類），再隨機選取約20%的群作validation。group只用於切分；每筆原標籤繼續用於擬合與評估。

平均與population標準差只從fitting估計；log1p是逐值轉換；常數欄scale取1。選定設定後，最終模型再使用全部4,001筆重新估計前處理與模型。

## 預設實驗

全部 logistic 候選從零開始，以 full-batch gradient descent 跑 1,500 步、步幅0.1。L2是 lambda*||w||²/2，bias不正則化。Gaussian NB 使用MLE變異數，再取 max(variance, floor)。

| 設定 | validation accuracy | mean BCE |
| --- | ---: | ---: |
| Logistic standard，lambda=.001 | 92.1875% | .236625 |
| Logistic log1p，lambda=0 | 93.6198% | .193097 |
| Logistic log1p，lambda=.001 | 93.8802% | .192959 |
| Logistic log1p，lambda=.01 | 94.0104% | .198093 |
| Gaussian NB log1p，floor=.01 | 83.9844% | 8.753811 |
| Gaussian NB log1p，floor=.1 | 82.4219% | 4.446347 |
| Gaussian NB log1p，floor=1 | 90.6250% | .649623 |

選模優先比較最後一步的validation accuracy，相同時比低BCE，再以設定ID決定。選定的logistic為lambda=.01，Gaussian NB為floor=1。600筆原test供最後推論，輸出在 training/final-logistic/ 與 training/final-gnb/。

## 保存的中間值

- results.json：八組固定小算例。
- training/split.csv：每個原ID的group、split與label。
- training/split-summary.json：樣本、群、類別與三對矛盾標籤。
- 每個 logistic 設定的 trace.npz：1,501組完整參數、1,500組完整梯度與訓練歷程；first-update檔保存首步逐筆logit、p、residual及所有梯度。
- 每個設定的 model.npz、train/validation-predictions.npz：參數與逐筆推論。
- training/final-*/：全部4,001筆重訓後的模型、600筆預測與提交CSV。
- diagnostics.json：門檻成本、權重、ID 2006/140 的57項分數貢獻。
- conditional-correlation.json：固定類別內的特徵關係。
- Report.pdf / Report.html：一頁預設報告；make_report.py可依新實驗重建。
- reports/：來源、作者讀回、獨立審閱與可攜執行紀錄。

## 原作業文件

官方課程頁：
https://speech.ee.ntu.edu.tw/~tlkagk/courses_ML16.html

13頁原題：
https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2016/Lecture/hw2.pdf

UCI Spambase：
https://archive.ics.uci.edu/dataset/94/spambase
DOI: 10.24432/C53G6X

講義保留全部原題規則：每日5次Kaggle提交、300 public/300 private、2016/10/28兩個截止時間、master/method2、兩個shell介面、4/4/2配分、Report少於2頁及遲交辦法。
