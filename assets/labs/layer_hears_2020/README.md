# What Does a Network Layer Hear? 離線講義

開啟 index.html，再選「閱讀講義」。

講義包含 23 節、22 張原片關鍵幀、2 頁論文圖表、4 段本機試聽、12 題附逐選項解析的練習。來源頁另收完整 5 頁論文、42 張候選影格與英文轉錄；原片 MP4 也在包內。圖片、公式、題目與音訊可離線使用。

## 三個計算例子

直接執行：

    python assets/labs/layer_hears_2020/calculations.py

也可在 Jupyter 開啟 notebooks/what-network-layer-hears-2020.ipynb；3 個程式碼 cell 已執行並保留輸出，計算只用 Python 內建功能。

- WER：用論文 Table 1 重算百分點差與相對錯誤下降。
- SNR：計算 20／10／0 dB 的功率比與 RMS 比。
- EER：調整明列的教學分數門檻，觀察 FAR、FRR。

paper-tables.json 保留論文 Table 1 與 Table 2 全部數值。

## 來源

- 原片：https://www.youtube.com/watch?v=6gtn7H-pWr8
- 主論文：https://arxiv.org/abs/1911.01102
- 作者更多試聽：https://yuanpj.github.io/Voice-in-ASR/

投影片把噪音條件寫成 −20／−10／0 dB；論文設定、Table 2 與 Figure 4 寫 20／10／0 dB。講義數表採論文標示，原圖保留投影片原貌。作者網站的其他句子試聽需要連線。
