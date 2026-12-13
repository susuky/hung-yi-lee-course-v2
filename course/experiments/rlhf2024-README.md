# RLHF 2024 跟做包

先開 rlhf2024_follow_along.ipynb，從第一格依序執行。
Notebook 共 16 格，其中 8 格程式，包含六組小實驗。

## Python 腳本
安裝 NumPy 與 Matplotlib：
    python -m pip install numpy matplotlib
在解壓後的資料夾執行：
    python rlhf2024_follow_along.py

程式會把四張圖與 results.json 寫到目前工作目錄的 rlhf2024_output。
隨包附上的 outputs 是作者已執行的結果，可以先對照數字與圖。

## 六組實驗
1. 配對分數差、sigmoid 與損失。
2. 獨立抽樣的 best-of-N 合格機率。
3. 兩回答策略的一次期望回饋梯度更新。
4. 三回答世界中的回饋模型投機與 KL 懲罰。
5. DPO 的四個 log probability。
6. Llama 2 安全／有幫助分數的條件選擇。

這些小模型的機率與分數為教學設定。完整來源圖、推導與使用條件見課程講義。

## 可以改的參數
- good_probability：0.2 改成 0.05，觀察抽樣次數。
- learning_rate：1 改成 2，觀察 B 的機率。
- model_scores：第三項 2 改成 0.5，觀察讀者效用。
- DPO 的 chosen/rejected：交換偏好方向。
- Llama 2 的 Rs：試 0.149、0.150、0.151。

## 原課與研究
原課：https://www.youtube.com/watch?v=v12IKvF6Cj8
InstructGPT：https://arxiv.org/abs/2203.02155v1
DPO：https://arxiv.org/abs/2305.18290v1
Llama 2：https://arxiv.org/abs/2307.09288v2
