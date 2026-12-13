# 從詞的關係，走到整份文件重建

這組 Notebook 接續 2015 年 NLP 講義。從「哈密瓜／有／一種／哈／味」的共享詞表出發，依序算上位詞投影、Tree-LSTM、兩句話的相似度，再把兩句話壓成文件向量、逐詞重建。

## 開始跑

在完整包的根目錄執行：

    python -m pip install -r requirements.txt
    python run_notebooks.py structure
    python run_notebooks.py autoencoder

也可以啟動 JupyterLab，開啟下表的 Notebook，修改最前面的 CFG，然後 Run All。

| Notebook | 會算什麼 | 預設輸出 |
|---|---|---|
| notebooks/20261123-nlp-fall2015-structure.ipynb | 三個接龍視窗、投影與階層、Child-Sum 與二元樹、評分頭、兩棵樹的共享梯度 | runs/default/structure/ |
| notebooks/20261123-nlp-fall2015-structure-custom.ipynb | 改更新步長、投影門檻、樹種子與目標評分 | runs/custom/structure/ |
| notebooks/20261123-nlp-fall2015-autoencoder.ipynb | 平面與階層重建、句層 attention、四份文件的完整訓練 | runs/default/autoencoder/ |
| notebooks/20261123-nlp-fall2015-autoencoder-custom.ipynb | 改維度、種子、輸入方向、cell 輸出形式與更新步長 | runs/custom/autoencoder/ |

表中的 runs 都位於 assets/labs/nlp2015_fall/。兩種主題各輸出 6 張圖，以及完整 JSON、CSV 與 HTML 計算表。執行會更新相同 RUN_NAME 下的結果；想保留另一組設定，先改 RUN_NAME。

## 先看哪裡

詞與樹篇的每個算例會列出輸入、全部參數、各門值、梯度與一步更新。兩棵句法樹共用一組參數；程式會把左右分支的梯度相加，讓你看到共享到底發生在哪一格。

文件篇先跑二維的小算例，再用六維向量記住四份文件。預設平面模型訓練 2,000 步後能完整重建 4 份；階層模型在相同更新數下，平均損失約 0.19045，完整重建數為 0。往下看 generation-details，能追到第一個錯詞如何改變後面的機率。Notebook 同時列出「前文使用正確詞」與「前文使用模型自己選的詞」的全部候選機率。

自訂版使用五維、正向讀入、tanh 輸出、1,200 步。平面與階層模型最後各完整重建 1 份。這些結果會隨 CFG 改變；圖、參數表與生成句子都由當次計算產生。

## 原文記號與這裡的算例

- Tai 等人的 Tree-LSTM 使用 h = o ⊙ tanh(c)；Li 等人的文件自編碼器正文使用 h = o ⊙ c。output_activation 決定算例使用哪一式。
- reverse_input 改編碼端的讀入順序；解碼答案維持原文順序。
- Fu 等人的判斷式比較平方距離與 δ。δ = 0.09 對應半徑 0.3。
- attention 算例使用 Li 論文的句層狀態，非線性函數在這裡明列為 tanh。
- 正文中的完整表保留所有參數；圖表挑出讀懂運算流程最有用的部分。

## 程式與結果

- nlp_fall2015_math.py：詞、投影、階層、樹與評分頭。
- nlp_fall2015_autoencoder.py：平面與階層自編碼器、attention、完整訓練與生成。
- nlp_fall2015_views.py：用當次結果畫圖、匯出完整表。
- math-results.json、autoencoder-results.json：正文採用的預設算例。
- runs/*/*/results.json：每本 Notebook 當次的完整結果。
- runs/*/autoencoder/generation-details.json：每份文件的正確前文機率、實際生成詞與逐步機率。
- tables/：正文直接連結的完整數值表。

來源頁碼與影片時間都放在講義相應段落；NLP 秋季 51 頁原稿及全部 33 份講者備註另有逐頁索引。
