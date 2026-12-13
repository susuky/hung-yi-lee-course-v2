# Transformer 跟做包

開啟 experiments/transformer-2019-follow-along.ipynb，依序執行各格。
Notebook 內已包含完整模型與資料產生程式。

使用純 Python：
python -m pip install torch numpy matplotlib
python experiments/transformer_2019.py --steps 1200

任務：8 種符號組成四字序列，輸出反序後四字與 EOS。
資料：4096 個序列拆為3072/512/512，序列互不重複。
兩組：有固定sin/cos位置編碼、無位置編碼。
結果與圖在 experiments/results/transformer-2019 和 assets/experiments/transformer-2019。
來源：https://www.youtube.com/watch?v=ugWDIIOHtPA
論文：https://arxiv.org/abs/1706.03762
