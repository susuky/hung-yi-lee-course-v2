# RNN：循環記憶、對齊與整段解碼

解壓縮後保留目錄，在解壓目錄執行：

    python -m pip install numpy matplotlib jupyter
    jupyter notebook notebooks/20261121-ml2017-rnn-supplement.ipynb

選 Run All。Notebook 有 42 格、20 格程式；程式會重算 12 組數值，寫入 assets/labs/rnn-spring2017/results.json，並產生三張圖。

CTC 練習格可直接改 p 後重算；其餘輸入列在 assets/labs/rnn-spring2017/rnn_supplement.py 對應函式。改完從「產生這次的 12 組結果」往下執行。

也可以直接執行：

    python assets/labs/rnn-spring2017/rnn_supplement.py

前半堂有另一份完整 Notebook：

    jupyter notebook notebooks/20261114-rnn-english2016.ipynb

這份用 Python 標準函式庫，含 8 組權重共用、狀態邊界、雙向、九步 LSTM 與參數量例子。其原始程式為 experiments/20261114-rnn-english2016.py。

## 從哪裡讀起

- sources/notes/20261121-spring2017-rnn-legacy-full-reading.md：原課與論文頁碼路線。
- sources/pdf/ml2017-rnn.pdf：89 頁官方投影片。
- sources/pptx/ml2017-rnn-pptx.pptx：官方投影片與講者備註。
- sources/papers/：Notebook／閱讀路線所引用的原典 PDF。
- assets/labs/rnn-spring2017/results.json：完整輸入、中間值與答案。
- assets/labs/rnn-spring2017/notebook-results.json：本次 Notebook 保存的摘要數值。
- assets/labs/rnn-spring2017/figures/：clipping、attention 正規化、CTC 對齊 posterior 三圖。

原課 MP4 連結保留在閱讀路線。來源閱讀範圍和數值的獨立核算紀錄一併附於 sources/notes。
