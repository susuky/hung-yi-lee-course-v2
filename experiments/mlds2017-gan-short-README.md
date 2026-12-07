# 2017 GAN 跟做：動漫轉換與生成模型評估

開啟 mlds2017-gan-short-follow-along.ipynb，從上到下執行。每組都包含完整函式、參數、結果與圖。

命令列：
python -m pip install torch numpy matplotlib scikit-learn
python mlds2017_gan_short_experiments.py

七組實算：
1. 固定兩維 code→四維圖像特徵的 G，訓練 V，然後固定 G/C 適應屬性反轉的輸入域。
2. 表情/標籤對調仍能降低 loss 的數值反例；寬中間層的重建捷徑；原碼 V 梯度清除順序。
3. 64 維高斯的 1% 好模型＋99% 壞模型混合。
4. 1/16/64 維、20–5,000 個樣本的 KDE，以獨立 validation 選頻寬。
5. 五組明確類別分布的 Inception Score、條件熵與邊際熵。
6. 內建 8×8 手寫數字補邊成16×16後的平移/最近鄰例子。
7. 三類比例下的 missing mode 與 D(real|x)。

輸出在 mlds2017-gan-short-results：results.json 與六張 PNG。
原課：
https://www.youtube.com/watch?v=A5p1_ehUSVI
https://www.youtube.com/watch?v=VNqOspvEKEI
https://speech.ee.ntu.edu.tw/~hylee/mlds/2017-spring.php
