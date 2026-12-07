# 2017 春季 HW1：從題目 CSV 跑出答案

這個配套接上講義已完成的 LSTM 訓練。模型是三個 LSTM seeds 中驗證 token cross-entropy 最低的 lstm-s29，第 4 epoch：詞表 12,000、embedding 32、hidden 64、1,189,152 個參數，訓練 752 次更新。權重直接取自已保存的 selected checkpoint。

## 執行

```bash
python -m pip install -r requirements.txt
python infer.py data/testing_data.csv outputs/answers.csv
```

在 Bash 使用原題的兩個參數：

```bash
bash run.sh data/testing_data.csv outputs/answers.csv
```

第一個參數是測試題 CSV，第二個是輸出路徑。程式保留題號及 a–e 選項順序，輸出 id,answer。每題填入五個候選，逐詞計算 log probability，包含 EOS，再選完整句分數最高者。

要比較只算空格詞的 Method 1：

```bash
python infer.py data/testing_data.csv outputs/blank.csv --method blank --scores outputs/scores.npz
```

scores.npz 的 blank/full 各是 1040×5 的分數表。平手時 argmax 選最前面的選項；詞表外候選會對應相同的 UNK。

分詞與原實驗一致：轉小寫，保留指定標點，數字轉 <num>，句末加 EOS。prepare() 與 score_questions() 都在 infer.py，可逐行對照。

## 檔案

- weights.npz、vocabulary.json：推論使用的模型參數與詞表。
- training-record.json、data-description.json：原訓練與切分紀錄。
- data/testing_data.csv、data/answer_key.csv：1,040 題與公開答案；推論程式只讀測試 CSV。
- outputs/：這次實跑的答案與五候選分數。
- hw1-original.pdf：33 頁原投影片。
- report-template.md：依原五項配分安排的三頁中文報告模板。

當年助教環境是 TensorFlow r1.0；這份配套延續講義的 PyTorch CPU 實驗。全部小說訓練、三模型比較與重跑 Notebook 位於網站的 Language Modeling 2017 講義。

原資料來源：
https://github.com/pochih/Sentence-Completion
https://github.com/BenChris19/MicrosoftSentenceCompletionChallenge
