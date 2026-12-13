# HW2 三組報告：可改參數的小實驗

先開 `assets/notebooks/homework2-presentations-2018-default.ipynb`，每格都有已執行的輸出。`custom` 版改了句長、EOS 權重、抽樣機率、對話篩選與 attention 參數，可以直接對照。

## 九組實驗

1. 單一參考的 BLEU@1：逐詞 clipping、短句懲罰與四個候選句。
2. EOS：七個位置的機率、NLL、raw argmax、截句、WER 與 BLEU。
3. 完整 batch：有效標籤／PAD mask、token mean、sentence mean、gold EOS 加權，以及三種目標的全部 logits 梯度。
4. 共享 EOS logit 的實際訓練：三種目標各自的每一步更新、解析最適值與曲線。
5. 對話 window／stride：保留原句索引，列出所有配對、重疊與篩選理由。
6. Scheduled sampling：固定抽樣值，逐步列出實際選到的前詞。
7. 多跳 attention：query、score、softmax、context、回饋與輸出機率。
8. 特徵雜訊與一個輸入的兩個 caption：逐向量計算和完整機率目標。
9. 原報告 filter 表：原始數值與加減比較。

三場學生報告的模型、分數、生成例子都在講義各組段落。這裡的小模型明列輸入與運算，供你修改其中一個條件後重算。

## 直接計算

在本目錄執行：

```sh
python hw2_presentations_lab.py --config config-default.json --output my-results.json
python hw2_presentations_lab.py --config config-custom.json --output my-custom-results.json
```

計算模組只使用 Python 標準函式庫。`config-*.json` 是完整輸入；`results-*.json` 保存兩套原始結果。所有對數使用自然對數。Gold EOS 算進有效長度，PAD 依正解長度排除。

## 重跑 Notebook 與圖

```sh
python -m pip install -r requirements.txt
python run_notebooks.py
```

程式以本目錄為工作目錄，執行兩本 Notebook，將有輸出的版本存回 `assets/notebooks`。各本會另外存 `results-<setting>-notebook.json`、`eos-training-<setting>.png` 與 `attention-hops-<setting>.png`。

要改參數，可在 Notebook 第一個程式格修改讀入的 `config`，或先另存設定檔再改讀入檔名。訓練圖的點線是該目標的解析最適機率；左圖每條曲線使用自己的目標定義，右圖則共同畫 P(EOS)。

## 連回講義

- `homework2-presentations-2018`：52 節報告與實作說明、40 題練習、12 題完整詳解。
- `assets/readers/20261123-homework2-presentations-full-sources.html`：134 張原幀、35 個連續原片時段與兩份官方原作業。
