# Autoencoder 2017 補充算例

開啟 20261121-autoencoder-spring2017.ipynb，依序執行。
或從這個資料夾執行：
    python autoencoder_supplement.py --output output

環境：Python、NumPy、Matplotlib。
Notebook 另使用 IPython、Jupyter。
requirements.txt 列出所需套件。

四個例子：
1. 手設詞表示與 cosine
2. 兩個高斯背景的條件平均與平均平方誤差
3. 使用乾淨 batch 統計的重建正規化
4. 有標籤與無標籤樣本的共同成本及局部導數

results.json 保留預設輸入、中間值、所有結果。
01–04 PNG 是預設圖。
notebook-output/default 與 custom 保存 Notebook 實際重算的輸出。
notebook-output/custom/results.json 中 config 可直接交給 run_examples(config) 再畫圖。
source-papers 保存 Ladder 2015/11/24 v2，source-figures 保存作者公開講稿的兩張圖。
source-links.json 提供原片與原文網址、確切頁碼與版本。

四組都是小型固定算例；原講義的 MNIST 模型、重建和檢索實訓，位於網站原 Autoencoder Notebook。
