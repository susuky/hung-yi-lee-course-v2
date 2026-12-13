# RNN 語言模型：從一個空格算到大詞表

這份實作接李宏毅 2015/05/29 原課與指定延伸。解壓後先開 lesson.html，可讀完整講義、39張圖、53題選擇題與10題推算；原片、官稿、論文、轉錄和逐段索引也在包內。

## 執行 Notebook

在解壓目錄開啟終端機：

    python -m pip install -r requirements.txt
    jupyter lab notebooks/20261121-rnnlm2015.ipynb

也可一次執行並另存輸出：

    python run_notebook.py

Notebook 共54格、26格程式、9張圖。它使用NumPy與Matplotlib；LSTM以保存的權重手展四個gate，直接在CPU做推論。

## 每一段會算什麼

1. 原課very/was的空格、後文與共同前綴分數。
2. 五詞softmax、全部輸出列的梯度與一次更新。
3. NCE的來源posterior、noise correction、抽樣與碰撞。
4. Class head與conditional word head的機率、梯度、固定hidden更新。
5. 大詞表的儲存參數與一次計算量。
6. 二元樹的所有葉機率、目標路徑與節點梯度。
7. 不同history的normalizer反例、每bunch logZ variance與梯度。
8. 相同輸入下的state收縮、Jacobian與上界。
9. Primal–dual的梯度步、soft threshold與舊W列和的乘數更新。

接著讀取既有NCE完整軌跡，重算各模型的PPL與首步Adam；最後用原HW1選出的LSTM替新句子評分，逐詞列出score、logZ、log probability與OOV映射。

## 可以修改的參數

Notebook有「可改」的格子。可調noise分布/抽樣詞、class head學習率、樹機率與目標葉、variance權重與logits、循環權重倍率、primal/dual設定、保存軌跡的seed/context/step，以及英文句子與候選詞。圖表從當次結果產生。

成本算例採均分類假設，class_counts請使用不大於V且能整除V的類別數。句子評分採單一空格、每個候選一個token；未知詞會列出原詞與<unk>映射。

## 檔案

- notebooks/20261121-rnnlm2015.ipynb：已執行的完整Notebook。
- assets/labs/rnnlm2015/rnnlm_examples.py：九組預設算例。
- assets/labs/rnnlm2015/rnnlm_playground.py：可修改的計算與圖表。
- assets/labs/rnnlm2015/results.json：完整輸入、中間量、梯度與更新。
- assets/labs/rnnlm2015/frozen_inference.py：手展LSTM與逐詞評分。
- assets/labs/rnnlm2015/frozen-inference.json：6題、12候選、76token的完整輸出。
- assets/labs/rnnlm2015/frozen-lstm/：權重、12,000詞表、原訓練與資料紀錄。
- assets/labs/rnnlm2015/retained-nce/：三seed、三方法各2,400步的抽樣、權重、梯度與指標。
- experiments/language_model2017_mechanisms.py：保存NCE軌跡的原訓練程式。
- reports/：新算例、原典、內容與frozen推論的獨立覆核。
- sources/：原片、PDF、PPTX、轉錄與完整閱讀紀錄。

NCE三方法共保存21,600次更新。LSTM沿用原HW1依validation CE選出的lstm-s29第4個epoch（752次更新），此份新增的是固定權重的新句子推論。Notebook的輸出寫入notebook-output或環境變數RNNLM_OUTPUT_DIR指定的目錄。
