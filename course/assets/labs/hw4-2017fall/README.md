# 同樣的詞、不同的句子：ML2017 Fall HW4

先開 lesson.html 閱讀完整圖解；從 notebooks/20261121-ml2017fall-hw4.ipynb 動手改句子。包內保留 2017 官稿、TA 完整程式、五組保存模型、原資料、逐筆預測、40 題選擇題與 16 題手算。

## 執行 Notebook

解壓整包後，保留目錄結構。在這個資料夾啟動 Jupyter，使用安裝好下列套件的 Python kernel：

    python -m pip install numpy scipy torch matplotlib nbformat nbclient ipykernel jupyterlab
    python -m jupyter lab

開 notebooks/20261121-ml2017fall-hw4.ipynb，Run All。這會重算 16 組小例、以保存 weights 對五模型的 validation/heldout 重新推論，重推第一輪 20,000 句 pseudo pool、256 句輸入變形，以及三筆實際 CLI 測試；預設執行不重訓。輸出寫到 assets/labs/hw4-2017fall/notebook-output/。

可改 TEXT、QUERY_TEXTS、PSEUDO_THRESHOLD、DECISION_THRESHOLD、DIAGNOSTIC_MODEL。小例輸入在 hw4_examples.py；改完從「重算16組小例」往下執行，該格會 reload。圖表都從當次輸出建立。

## 五個保存模型

資料從原有標籤檔取 training/validation/heldout = 20,000/4,000/4,000；無標籤池另取 20,000 句。相同文字先去重，標籤衝突組移除，詞表只 fit training。

| 模型 | best step | train accuracy | validation accuracy | heldout accuracy | heldout BCE |
| --- | --- | --- | --- | --- | --- |
| rnn-keep | 942 | 81.975% | 74.775% | 74.025% | 0.546946197 |
| rnn-drop | 785 | 80.910% | 74.400% | 72.750% | 0.556121695 |
| bow | 314 | 82.330% | 76.950% | 75.800% | 0.510673622 |
| rnn-semi | 550 | 85.225% | 75.400% | 73.450% | 0.613748524 |
| rnn-control | 400 | 85.470% | 75.675% | 73.400% | 0.581095228 |

各模型資料夾保留 initial、step1、best、last、first-update、每次學習曲線與逐筆推論。semi/control 另存三輪 teacher、pseudo 集合、batch 索引和 Adam 狀態。兩組都是從 keep best 接續 600 次更新，分別比較加入 pseudo 與只用真標籤。

原 TA 是 Keras 2.0.8 的大型 hard-sigmoid LSTM；保存實驗是 PyTorch 32/48/32 維的小型 sigmoid LSTM。兩者的預處理、mask、callback、loss 與 optimizer 規則在講義逐項展開。

## 用原題的兩參數介面

在解壓根目錄：

    python assets/labs/hw4-2017fall/hw4_cli.py test sources/datasets/ml2017-fall-hw4/testing_data.txt answer.csv

測試介面固定 p≥.5 為正面，使用 submission-model/selected.pt；保留輸入 ID 與列順序。隨包模型按「RNN 候選中 validation accuracy 最大」選 control step400。官方測試 200,000 筆完整結果另保存在 training/official-predictions.csv。

需要從兩個原訓練檔建立新模型：

    python assets/labs/hw4-2017fall/hw4_cli.py train training_label.txt training_nolabel.txt

這會在 submission-model/ 建立本篇切分，訓練三個基礎模型及 semi/control，再保存 selected.pt。assets/labs/hw4-2017fall/hw4_train.sh 和 hw4_test.sh 提供相同兩參數 shell 入口；可用 HW4_PYTHON 指定 Python。

若要改設定做對照，把整個實驗資料夾複製到新的 run，再調 sentiment_lab.py 的 CONFIG。逐步操作：

    cd assets/labs/hw4-2017fall
    python sentiment_lab.py prepare --data ../../../sources/datasets/ml2017-fall-hw4
    python sentiment_lab.py train --model rnn-keep
    python sentiment_lab.py train --model rnn-drop
    python sentiment_lab.py train --model bow
    python sentiment_lab.py extend --mode semi
    python sentiment_lab.py extend --mode control
    python sentiment_lab.py finish --data ../../../sources/datasets/ml2017-fall-hw4

## 五題 Report、來源與結果

- assets/downloads/hw4-2017fall-report-example.md：完整回答原題五個問題，含實際分數與比較條件。
- sources/notes/20261121-ml2017fall-hw4-full-reading.md：2017 保存版、25 頁官稿、16 區塊 TA 程式、Keras 2.0.8 原碼與資料來源。
- sources/pdf/、sources/pptx/、sources/code/ml2017-fall-hw4/：原始文件。
- sources/datasets/ml2017-fall-hw4/：三個完整文字資料檔。
- assets/labs/hw4-2017fall/results.json：16 組逐步小算例。
- assets/labs/hw4-2017fall/training/：全部實訓輸出。
- sources/notes/20261121-hw4fall-independent-*.json：獨立推導與保存模型核對紀錄。

原作業日期依 2017 保存頁與課表，Kaggle 截止 2017/12/7、GitHub/Report 截止 12/8，均為 GMT+8。這份教材的 CSV 可直接由本地介面產生。
