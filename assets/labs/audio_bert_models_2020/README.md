# Audio BERT：共用一組參數，再看注意力保留了什麼

解壓縮後，開啟 index.html。

- audio-bert-models-2020.html：完整講義與 56 題。
- assets/readers/20261124-sat-conference-sources.html：Interspeech 短講的 54 張原幀、5 頁正式論文、2 頁補充資料、完整轉錄與章節對照。
- notebooks/20261114-audio-bert-models2020.ipynb：既有完整執行結果，41 格／20 段程式。
- experiments/audio_bert_models_2020.py 與 experiments/output/audio-bert-models-2020/：實驗程式、資料、兩個重建模型、21 個 probes 與保存的預測。
- sources/video/：Audio BERT 課堂與 Interspeech 短講兩支完整原片。
- sources/papers/、sources/pdf/、sources/code/：引用的原論文、官方課堂投影片與作者程式資料。

講義圖片可點開放大，選「原尺寸」可直接讀原圖。圖說的原片連結會開啟包內影片並定位時間。公式、圖表與練習題在離線環境可用。

要重新執行 Notebook，從這個資料夾或 notebooks 資料夾啟動 Jupyter，依序執行。原實驗依賴 NumPy、PyTorch、Matplotlib、IPython；保存的輸出可直接閱讀。
