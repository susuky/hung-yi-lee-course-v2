# 2020 HW4：從推文到情緒分類

先打開 ml2020-hw4-rnn-follow-along.ipynb。它會讀取隨包附上的實測結果、模型與 129 句預測範例；依序執行可以看到詞 ID、tensor 形狀、BOW 計數、機率、曲線與輸出的 CSV。

## 先做預測

在這個資料夾開終端機：

```bash
python -m pip install -r requirements.txt
python ml2020_hw4_rnn.py test results/testing-demo.txt "demo output/predict.csv" --checkpoint model.pt
```

結果有 129 筆；最後一筆 ID 為 199999，保留來源編號。每批 128 句，所以最後一批只有一句，也會正常寫入。

要對完整 200,000 句測試集做預測：

```bash
python download_hw4_data.py --output-dir data
python ml2020_hw4_rnn.py test data/testing_data.txt predict.csv --checkpoint model.pt
```

三份資料來自官方 RNN Colab 的個別 Drive 下載連結，保留原始文字與標籤。正面為 1，負面為 0。CSV 表頭是小寫 id,label。

## 開啟 Notebook

在已安裝上述 requirements 的環境中執行：

~~~bash
python -m pip install jupyterlab
python -m jupyterlab ml2020-hw4-rnn-follow-along.ipynb
~~~

從第一格依序執行。Notebook 會先讀隨包模型與結果；最後一格的 RUN_TRAINING 設成 True 時，會下載資料並重做訓練。

## 重做六組比較

```bash
python ml2020_hw4_rnn.py experiment --data-dir data --output-dir new-results --train-n 6000 --valid-n 2000 --unlabeled-n 12000 --epochs 7
```

程式固定 seed=2020，先抽有標籤 6,000 句與 2,000 句驗證，再抽官方無標籤 12,000 句。詞向量只用這 18,000 句的文字訓練。切分的原檔行號會寫入 selection.json。四組基本模型使用相同驗證集，每組訓練七回合，再取驗證正確率最高的 checkpoint。

self-training 使用開放 embedding 更新的 LSTM 第五回合當 teacher。教師選出 p<0.2 或 p>0.8 的句子後，一支只繼續訓練人工標籤，一支加入 pseudo label；兩支各新增三回合、每回合 100 次更新。pseudo label 的 loss 權重是 0.3。

隨包保存的實跑結果：

| 設定 | 最高驗證正確率 | 正確句數／2000 |
| --- | ---: | ---: |
| LSTM，固定 embedding，讀補齊末格 | 70.60% | 1412 |
| LSTM，固定 embedding，讀最後真實詞 | 70.35% | 1407 |
| LSTM，開放 embedding 更新 | 73.90% | 1478 |
| BOW＋ReLU DNN | 73.40% | 1468 |
| 只用人工標籤繼續訓練 | 72.20% | 1444 |
| 加入 pseudo label | 72.20% | 1444 |

model.pt 使用 73.90% 的 teacher。續訓兩支的最佳點都在新增第 1 回合，完整三回合保存在各自 history。

## 訓練較大的模型

```bash
python ml2020_hw4_rnn.py train data/training_label.txt data/training_nolabel.txt --output my-model.pt --train-n 170000 --valid-n 20000 --unlabeled-n 30000 --max-len 40 --epochs 7
```

這組命令使用 170,000 句訓練、20,000 句驗證、30,000 句無標籤文字學 embedding，句長 40。這是程式可接受的設定範例；本次實測表格來自上面的 6,000 句比較。用 --help 可以列出可調參數。

助教要求的介面可用：

```bash
bash hw4_train.sh data/training_label.txt data/training_nolabel.txt
bash hw4_test.sh data/testing_data.txt predict.csv
```

兩個腳本接受指定的輸入與輸出路徑，模型放在腳本同一層。Windows 也可以直接用上面的 python 命令；若用 Git Bash，先以 PYTHON 環境變數指定目前安裝套件的 Python 執行檔。

## 看報告需要的結果

- results/results.json：設定、各組分數與報告兩句的機率。
- results/*-history.json：每個 epoch 的 loss、accuracy、更新次數。
- results/*-validation.json：原始資料行號、文字、label、機率與prediction。
- results/pseudo-labels.json：這輪入選的 6,782 筆句子與 teacher 分數。
- results/analysis.json：混淆矩陣、候選門檻的入選數、錯誤例子。
- figures/：文章使用的實驗圖。
- report-template.md：四題報告的填寫位置。

原 RNN Colab：https://colab.research.google.com/drive/16d1Xox0OW-VNuxDn1pvy2UXFIPfieCb9
原 BOW Colab：https://colab.research.google.com/drive/134vcAJGaJQpBnXeNBGBp42HStSZPIp1t
原投影片：https://docs.google.com/presentation/d/1W5-D0hqchrkVgQxwNLBDlydamCHx5yetzmwbUiksBAA/edit
原報告範本：https://docs.google.com/document/d/1xpUN-2jw0bCrjNkQbskjkYjBzc5MpQ3kgW2R26i2pAs/edit
